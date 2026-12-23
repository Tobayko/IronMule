"""No GPU needed. Real frozen ELF fixtures, synthetic model outputs, unchanged search decisions."""

from __future__ import annotations

import json
import subprocess
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_profile_front import _search
from test_profile_prefix_watch import _cases, archive, split, study  # noqa: F401

from ironmule import ttft_policy
from ironmule._experience_store import encode
from lab.portable_gpu import cuda_dream
from lab.portable_gpu import generation_build as images
from lab.portable_gpu import strategy_probe as probe
from lab.portable_gpu import strategy_search as search


@pytest.mark.parametrize("modern", [True, False])
def test_probe_local_prefixes_reproduce_every_id_without_mutable_aliases(modern):
    class Vocab:
        def __init__(self, delta):
            self.delta = delta
            self.calls = 0

        def encode(self, text, add_special_tokens):
            assert add_special_tokens is False
            self.calls += 1
            return [n + self.delta for n in text.encode()]

    for delta in (0, 100):
        tokenizer = Vocab(delta)
        rows = list(probe._batches(tokenizer, modern))
        assert tokenizer.calls == 32
        assert len(rows) == 10
        assert len({id(t) for wave in rows for t in wave}) == sum(map(len, rows))
        schedule = (*probe.SCHEDULE[:4], (16 if modern else 8, True))
        for index, (width, mixed) in enumerate(schedule):
            for repeat in range(2):
                expected = probe._prompts(
                    Vocab(delta), width, mixed, repeat, modern=modern
                )
                assert rows[2 * index + repeat] == expected
        first = next(iter(probe._batches(tokenizer, modern)))
        assert first == rows[0] and tokenizer.calls == 34
        batches = probe._batches(tokenizer, modern)
        next(batches)[0].clear()
        next(batches)
        assert next(batches) == rows[2]
    with pytest.raises(ValueError, match="too few"):
        next(probe._batches(SimpleNamespace(encode=lambda *a, **kw: [1]), modern))


def _plan(rows):
    return dict(ttft_policy.DEFAULT, stripe=8, burst=1, packed=1, rows=rows)


def _library(folder, name, code):
    subprocess.run(
        [
            "cc",
            "-x",
            "c",
            "-",
            "-shared",
            "-fPIC",
            "-Wl,-soname," + name + ".1",
            "-o",
            str(folder / name),
        ],
        text=True,
        input=code,
        check=True,
    )


@pytest.fixture
def frozen(tmp_path):
    build = tmp_path / "build"
    out = build / "bin"
    out.mkdir(parents=True)
    state = tmp_path / "state"
    _library(out, "libllama.so", "int reference(void){return 1;}")
    images_by_role = {}
    for role in ("control", "screen", 1, 2, 4, "bad"):
        code = "int present(void){return 0;}"
        if role == "screen":
            for symbol in ["width_stripe", "striped_calls", "mmvq_policy"]:
                code += f"int ironmule_{symbol}(void){{return 0;}}"
            code += 'const char *marker="ironmule.columns.v1=\\"screen\\"";'
        elif role != "control":
            plan = _plan(1 if role == "bad" else role)
            code += (
                "const char *ironmule_strategy_json(void){return "
                + json.dumps(encode(plan).decode())
                + ";}"
            )
            if role in (1, 4):
                code += "int ironmule_scalar_mmvq_calls(void){return 1;}"
        _library(out, "libggml-cuda.so", code)
        binary = cuda_dream._binary(build)
        dest = images.freeze(state, build, binary)
        images_by_role[role] = (dest, binary)
    return state, images_by_role


def test_one_native_pass_for_each_mixed_image_rechecks_the_exact_role(
    frozen, monkeypatch
):
    state, roles = frozen
    run = subprocess.check_output
    calls = []

    def record(args, **kw):
        assert args == [
            "readelf",
            "-d",
            "--dyn-syms",
            "--wide",
            "--",
            "libggml-cuda.so",
            "libllama.so",
        ]
        assert kw["timeout"] == 15
        calls.append(kw["cwd"])
        return run(args, **kw)

    monkeypatch.setattr(subprocess, "check_output", record)
    for expected in ("control", "screen", 1, 2, 4):
        plan = (
            None
            if expected == "control"
            else "screen"
            if expected == "screen"
            else _plan(expected)
        )
        for actual, (dest, binary) in roles.items():
            assert dest == images._destination(state, binary)
            if actual == expected:
                assert images._verified(dest, binary, mixed_plan=plan) == dest / "bin"
            else:
                with pytest.raises(ValueError, match="strategy"):
                    images._verified(dest, binary, mixed_plan=plan)
    assert len(calls) == 30


def test_direct_probe_cannot_load_another_roles_valid_image(
    frozen, tmp_path, monkeypatch
):
    state, roles = frozen
    args = SimpleNamespace(
        state=state, model=tmp_path, build=tmp_path, bindings=tmp_path, timeout=2
    )
    monkeypatch.setenv("IRONMULE_PROFILE_SHORT", ttft_policy.SHORT_WAVE)
    for label, role, plan, other in [
        ("screen-0", "control", dict(ttft_policy.DEFAULT), "screen"),
        ("screen-4", "candidate", _plan(1), 1),
        ("confirmation", "candidate", _plan(4), 1),
        ("confirmation", "candidate", _plan(1), "bad"),
        ("confirmation", "candidate", _plan(2), "screen"),
    ]:
        with pytest.raises(ValueError, match="strategy"):
            search._probe(
                args,
                tmp_path,
                plan,
                label,
                frozen=roles[other][1],
                profile_role=role,
                paired_prefix=ttft_policy.PREFIX,
                mixed_decode=True,
            )
        assert not (tmp_path / (label + ".stderr.log")).exists()


def test_missing_or_truncated_symbol_table_cannot_validate_a_control(
    frozen, monkeypatch
):
    _, images_by_role = frozen
    dest, binary = images_by_role["control"]
    listing = subprocess.check_output(
        ["readelf", "-d", "--dyn-syms", "--wide", "--", *sorted(binary)],
        text=True,
        cwd=dest / "bin",
        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
    )
    for bad in (
        listing.replace(".dynsym", ".absent", 1),
        listing.replace("  1:", "  2:", 1),
        listing[: listing.rfind("\n", 0, -1)],
        listing + listing,
    ):
        assert bad != listing
        monkeypatch.setattr(
            subprocess, "check_output", lambda *a, content=bad, **kw: content
        )
        with pytest.raises(ValueError):
            images._verified(dest, binary, mixed_plan=None)


@pytest.mark.parametrize("fault", [None, "failure", "mismatch", "repeat"])
def test_failed_required_plan_stops_before_next_process(
    split, tmp_path, monkeypatch, fault  # noqa: F811
):
    data = _search(split[0], 4)
    h = SimpleNamespace(
        champion=data["champion"],
        trials=[],
        watch=data["watch_history"],
        state=SimpleNamespace(active=data["watch_history"][0]["active"]),
    )
    args = SimpleNamespace(
        bindings=tmp_path, build=tmp_path, jobs=1, state=tmp_path, ttft=True
    )
    builds = []
    monkeypatch.setattr(search, "build", lambda *a, **opts: builds.append(opts))
    monkeypatch.setattr(cuda_dream, "_binary", lambda *_: {"screen": True})
    monkeypatch.setattr(images, "freeze", lambda *_: None)
    samples = data["screen"]["rows"]
    calls = []

    def next_probe(args, folder, plan, label, **opts):
        assert (
            opts["mixed_decode"] is True and opts["paired_prefix"] == ttft_policy.PREFIX
        )
        i = len(calls)
        assert plan == samples[i]["plan"]
        expected_role = "control" if plan == data["screen"]["baseline"] else "candidate"
        assert opts["profile_role"] == expected_role
        calls.append(label)
        sample = deepcopy(samples[i]["sample"])
        if fault == "failure" and plan["rows"] == 1:
            raise RuntimeError("required image")
        if (fault == "mismatch" and plan["rows"] == 4) or (
            fault == "repeat" and plan["rows"] == 4 and i >= 8
        ):
            sample["digest"] = "d" * 64 if sample["digest"] != "d" * 64 else "e" * 64
        return sample

    monkeypatch.setattr(search, "_probe", next_probe)
    if fault:
        with pytest.raises(RuntimeError, match="invalid required probe"):
            search.search(args, tmp_path, h)
        bad = next(
            i
            for i, row in enumerate(samples)
            if row["plan"]["rows"] == (1 if fault == "failure" else 4)
            and (fault != "repeat" or i >= 8)
        )
        saved = json.loads((tmp_path / "screen.json").read_bytes())["rows"]
        assert (
            len(calls) == len(saved) == bad + 1
            and saved[-1]["plan"] == samples[bad]["plan"]
        )
    else:
        screen = search.search(args, tmp_path, h)
        assert calls == [f"screen-{i}" for i in range(10)]
        assert screen == data["screen"] and ttft_policy.winner(screen) == _plan(4)
        other = dict(data["scope"], strategy=_plan(1))
        with pytest.raises(ValueError, match="selected strategy"):
            search.confirm(args, tmp_path, _plan(1), screen, scope=other)
    assert builds == [{"plan": "screen", "profile": True}]
