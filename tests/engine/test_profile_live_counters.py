"""Synthetic ABI and two-order HTTP traces. These tests contain no GPU timings."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_before_send import _cases, study  # noqa: F401
from test_paired_watch import archive  # noqa: F401
from test_profile_live_probe import _answers, _image
from test_profile_prefix_watch import split  # noqa: F401
from test_short_wave_watch import _candidate

from ironmule import ggml_binary, layout_policy, ttft_policy
from ironmule._experience_store import encode, sha
from ironmule_product.ggml_bridge import _profile_mmq_counter
from lab.portable_gpu import (
    paired_watch,
    profile_live_binding,
    profile_live_pair,
    profile_live_panel,
    profile_live_probe,
    profile_live_review,
    profile_watch,
)

REVIEW = {
    "version": "live-y-recheck-v1",
    "ticket": "c" * 64,
    "study": "d" * 64,
    "tip": "e" * 64,
}


def test_mapped_counter_authenticates_the_actual_shape_api(tmp_path, monkeypatch):
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("requires a local C compiler")
    path = tmp_path / "libggml-cuda.so"
    subprocess.run(
        [compiler, "-x", "c", "-", "-shared", "-fPIC", "-o", str(path)],
        check=True,
        timeout=30,
        text=True,
        input=f"""
        #include <stdint.h>
        uint64_t count[111], total;
        int changed;
        uint64_t ironmule_profile_mmq_calls(void) {{ return total; }}
        uint64_t ironmule_profile_pair_calls(void) {{ return 39; }}
        const char *ironmule_profile_mmq_sha256(void) {{ return "{profile_live_binding.HEADER}"; }}
        const char *ironmule_profile_mmq_panel(void) {{ return changed ? "" : "{profile_live_review.PIN}"; }}
        uint64_t ironmule_profile_mmq_rows(int n) {{ return n > 0 && n < 111 ? count[n] : UINT64_MAX; }}
    """,
    )
    lib = ctypes.CDLL(str(path))
    total = ctypes.c_uint64.in_dll(lib, "total")
    rows = (ctypes.c_uint64 * 111).in_dll(lib, "count")
    changed = ctypes.c_int.in_dll(lib, "changed")
    enabled = []
    engine = SimpleNamespace(
        L=SimpleNamespace(_lib=lib),
        gpu_layers=1,
        _argmax_only=object(),
        profile_regroups=0,
        profile_short_steps=0,
        profile_prefix_steps=0,
        enable_profile_regroup=lambda: enabled.append("regroup"),
        enable_profile_short=lambda: enabled.append("short"),
        enable_profile_prefix=lambda: enabled.append("prefix"),
    )
    plan = {"ordered": 0, "burst": 1, "gather": 0, "triple": 0, "tile": 0}
    monkeypatch.setattr(
        ggml_binary, "_mapped_images", lambda *_, **kw: [(kw["only"], str(path), None)]
    )
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    monkeypatch.setenv("IRONMULE_PROFILE_MMQ", "7" * 64)
    monkeypatch.setenv("IRONMULE_PROFILE_PAIR", "8" * 64)
    monkeypatch.setenv("IRONMULE_PROFILE_SHORT", profile_watch.SHORT_WAVE)
    monkeypatch.setenv("IRONMULE_PROFILE_PREFIX", profile_watch.PREFIX)
    monkeypatch.delenv("IRONMULE_PROFILE_LIVE", raising=False)
    for strategy in (None, plan):
        with pytest.raises(ValueError):
            _profile_mmq_counter(engine, strategy)
    for invalid in ("0" * 64, "8" * 64, "invalid"):
        monkeypatch.setenv("IRONMULE_PROFILE_LIVE", invalid)
        with pytest.raises(ValueError):
            _profile_mmq_counter(engine, plan)
    monkeypatch.setenv("IRONMULE_PROFILE_LIVE", REVIEW["ticket"])
    with monkeypatch.context() as patch:
        patch.delenv("IRONMULE_PROFILE_PREFIX")
        with pytest.raises(ValueError):
            _profile_mmq_counter(engine, plan)
    assert not enabled
    read = _profile_mmq_counter(engine, plan)
    assert enabled == ["short", "regroup", "prefix"]
    rows[52] = total.value = 39
    first = read()
    rows[29] = 39
    with pytest.raises(ValueError, match="inconsistent"):
        read()
    total.value = 78
    engine.profile_prefix_steps = engine.profile_short_steps = 1
    last = read()
    assert first["profile_mmq_rows"]["29"] == 0
    assert last["profile_mmq_rows"]["29"] == last["profile_mmq_rows"]["52"] == 39
    assert set(last["profile_mmq_rows"]) == set(map(str, profile_live_panel.ROWS))
    assert last["profile_mmq_marker"] == profile_live_review.PIN
    assert last["profile_mmq_ticket"] == REVIEW["ticket"]
    assert last["profile_mmq_calls"] == 78 and last["profile_pair_calls"] == 39
    changed.value = 1
    with pytest.raises(ValueError, match="inconsistent"):
        read()
    changed.value = 0
    rows[29], rows[52] = 0, 78
    with pytest.raises(ValueError, match="inconsistent"):
        read()


@pytest.fixture
def live(split):  # noqa: F811
    data, _ = split
    for identity in (data["scope"], data["champion"]):
        identity["hardware"]["arch"] = "x86_64"
        runtime = identity["runtime"]
        runtime["profile_mmq"].update(
            version="j8-j16-live-y-v1",
            header=profile_live_binding.HEADER,
            build=profile_live_panel.BUILD,
        )
        runtime["profile_pair"]["build"] = profile_live_pair.BUILD
        runtime["profile_live"] = REVIEW.copy()
    for order in range(2):
        candidate = _candidate(data, order)
        mixed, tail = [wave["worker"] for wave in candidate["result"]["quality_waves"]]
        for state in [
            candidate["before"],
            *(wave["worker"] for wave in candidate["result"]["copy_waves"]),
            mixed,
            tail,
        ]:
            counts = dict.fromkeys(map(str, profile_live_panel.ROWS), 0)
            counts["31"] = candidate["before"]["prefill"]["profile_mmq_calls"]
            if state is mixed or state is tail:
                counts["62"] = counts["110"] = 78
                counts["27"] = 39 * order
            if state is tail:
                counts["52"] = counts["29"] = 39
            state["prefill"].update(
                profile_mmq_rows=counts,
                profile_mmq_ticket=REVIEW["ticket"],
                profile_mmq_marker=profile_live_review.PIN,
                profile_mmq_sha256=profile_live_binding.HEADER,
            )
        candidate["after"] = deepcopy(tail)
    return data


def test_replay_checks_prefix_in_each_order(live):
    assert profile_watch.assigned(live["scope"])
    assert not profile_watch.assigned(live["champion"])
    assert profile_watch.verify(live) == [[156, 78], [195, 78]]


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize(
    "damage",
    [
        "serial",
        "duplicate",
        "missing",
        "extra",
        "decrease",
        "sum",
        "bool",
        "marker",
        "ticket",
        "A",
        "AA",
        "wrong_size",
        "partial",
        "early",
        "final",
    ],
)
def test_correct_totals_do_not_qualify_wrong_shapes(live, order, damage):
    candidate = _candidate(live, order)
    first, tail = [wave["worker"] for wave in candidate["result"]["quality_waves"]]
    state = tail["prefill"]
    counts = state["profile_mmq_rows"]
    if damage == "serial":
        counts["26"], counts["55"], counts["52"], counts["29"] = 39, 39, 0, 0
    elif damage == "duplicate":
        counts["52"], counts["29"] = 78, 0
    elif damage == "missing":
        del counts["30"]
    elif damage == "extra":
        counts["60.0"] = 0
    elif damage == "decrease":
        counts["31"] -= 39
        counts["52"] += 39
    elif damage == "sum":
        counts["52"] += 1
    elif damage == "bool":
        counts["30"] = False
    elif damage == "marker":
        state["profile_mmq_marker"] = state["profile_mmq_panel"]
    elif damage == "ticket":
        state["profile_mmq_ticket"] = REVIEW["study"]
    elif damage in ("A", "AA"):
        arm = next(a for a in live["rounds"][order]["arms"] if a["name"] == damage)
        arm["result"]["copy_waves"][0]["worker"]["prefill"]["profile_mmq_rows"] = counts
    elif damage == "early":
        pf = candidate["result"]["copy_waves"][0]["worker"]["prefill"][
            "profile_mmq_rows"
        ]
        pf["52"] += 39
        pf["31"] -= 39
    elif damage in ("wrong_size", "partial"):
        # Single row 29 cannot be generated by this first wave. Keep the
        # prefix deltas correct and leave both aggregate totals untouched.
        delta = 39 if damage == "wrong_size" else 1
        for pf in (first["prefill"]["profile_mmq_rows"], counts):
            pf["62"] -= delta
            pf["29"] += delta
    if damage != "final":
        candidate["after"] = deepcopy(tail)
    else:
        candidate["after"]["prefill"]["profile_mmq_ticket"] = REVIEW["tip"]
    with pytest.raises(ValueError):
        profile_watch.inspect(live)


@pytest.mark.parametrize(
    "damage",
    [
        "ticket",
        "scope",
        "legacy",
        "extra",
        "panel",
        "build",
        "prior",
        "flags",
        "host",
        "parent",
    ],
)
def test_live_review_identity_is_mandatory_even_on_g1(live, damage):
    runtime = live["scope"]["runtime"]
    if damage == "ticket":
        runtime["profile_live"]["ticket"] = runtime["profile_pair"]["panel"]
    elif damage == "scope":
        runtime.pop("profile_live")
    elif damage == "legacy":
        runtime["profile_mmq"]["version"] = profile_watch.PREFIX_VERSION
    elif damage == "extra":
        runtime["profile_live"]["authority"] = True
    elif damage == "panel":
        runtime["profile_pair"]["panel"] = profile_watch.PREVIOUS_LIVE[1]
    elif damage == "build":
        runtime["profile_pair"]["build"] = profile_watch.PAIR_BUILD
    elif damage == "prior":
        runtime["profile_mmq"]["panel"] = profile_watch.PREVIOUS_LIVE[0]
    elif damage == "flags":
        runtime.pop("paired_prefix")
    elif damage == "host":
        runtime["profile_live"]["study"] = runtime["profile_mmq"]["device"]
    else:
        live["champion"]["runtime"]["profile_live"]["tip"] = "1" * 64
    with pytest.raises(ValueError):
        profile_watch.inspect(live)


def _preflight(champion, binary, stage, plan):
    runtime = champion["runtime"]
    receipt = {
        "version": profile_live_probe.VERSION,
        "stage": stage,
        "champion": sha(encode(champion)),
        "plan": plan,
        "binary": binary,
        "g2": False,
        "serving_authorized": False,
    }
    for role, frozen, strategy in (
        ("control", champion["binary"], ttft_policy.DEFAULT),
        ("candidate", binary, plan),
    ):
        receipt[role] = {
            **_answers(role, frozen["libggml-cuda.so"]),
            "native": layout_policy.native(frozen),
            "hardware": sha(encode(champion["hardware"])),
            "ticket": runtime["profile_live"]["ticket"],
            "panels": [runtime[k]["panel"] for k in ("profile_mmq", "profile_pair")],
            "plan": strategy,
        }
    return receipt


@pytest.fixture
def complete(live):
    champion = live["champion"]
    history = live["watch_history"]
    screen = ttft_policy.start(
        champion,
        [],
        protocol=ttft_policy.POOLED,
        active=history[0]["active"],
        history=history,
    )
    screen["live_preflight"] = _preflight(
        champion,
        _image("screen"),
        "screen",
        dict(ttft_policy.DEFAULT, burst=1, stripe=8),
    )
    for row in live["screen"]["rows"]:
        assert ttft_policy.next_plan(screen) == row["plan"]
        screen["rows"].append(row)
    assert ttft_policy.next_plan(screen) is None
    live["screen"] = screen
    scope = live["scope"]
    live["live_preflight"] = _preflight(
        champion, scope["binary"], "specialist", scope["strategy"]
    )
    return live


def test_full_live_screen_specialist_and_both_orders_pass_only_on_complete_fixture(
    complete,
):
    verdict = paired_watch.judge(complete)
    assert verdict["status"] == "passed", verdict
    assert [row["prefix_dispatch"] for row in verdict["rounds"]] == [1, 1]
    # The same receipts cannot rescue a real service regression.
    tail = _candidate(complete, 1)["result"]["quality_waves"][-1]
    tail["requests"][0]["ttft_ms"] = 36
    verdict = paired_watch.judge(complete)
    assert verdict["status"] == "veto" and any(
        "maximum TTFT" in r for r in verdict["reasons"]
    )


@pytest.mark.parametrize(
    "damage",
    [
        "screen",
        "specialist",
        "before",
        "after",
        "relabel",
        "answer",
        "early",
        "ticket",
        "native",
        "marker",
        "rows",
        "clock",
        "AA",
        "parent",
        "arch",
    ],
)
def test_full_live_watcher_rejects_spliced_preflight_or_http_evidence(complete, damage):
    screen = complete["screen"]["live_preflight"]
    receipt = complete["live_preflight"]
    actor = receipt["candidate"]
    if damage == "screen":
        complete["screen"].pop("live_preflight")
    elif damage == "specialist":
        complete.pop("live_preflight")
    elif damage == "before":
        screen["candidate"]["snapshots"][1]["rows"]["52"] = 0
    elif damage == "after":
        actor["snapshots"][2]["rows"].update({"52": 78, "29": 0})
    elif damage == "relabel":
        complete["live_preflight"] = deepcopy(screen)
        complete["live_preflight"]["stage"] = "specialist"
    elif damage == "answer":
        for role in ("control", "candidate"):
            receipt[role]["answers"][1] = sha(b"changed")
    elif damage == "early":
        screen["control"]["hardware"] = sha(b"earlier")
    elif damage == "ticket":
        actor["ticket"] = REVIEW["study"]
    elif damage == "native":
        actor["native"]["backend/CUDA"] = screen["binary"]["libggml-cuda.so"]
    elif damage == "marker":
        actor["snapshots"][1]["panel"] = actor["panels"][0]
    elif damage == "clock":
        screen["candidate"]["elapsed_ms"] = 0.01
    elif damage == "rows":
        arm = _candidate(complete, 1)
        for state in (arm["result"]["quality_waves"][-1]["worker"], arm["after"]):
            state["prefill"]["profile_mmq_rows"].update({"52": 78, "29": 0})
    elif damage == "AA":
        complete["rounds"][0]["arms"].pop()
    elif damage == "arch":
        complete["scope"]["hardware"]["arch"] = "unknown"
    else:
        complete["champion"]["runtime"]["profile_live"]["study"] = sha(b"earlier-study")
    verdict = paired_watch.judge(complete)
    assert verdict["status"] == "invalid", verdict


def test_full_live_serial_submission_is_a_veto_even_with_valid_preflights(complete):
    # A worker can take the permitted fallback after a correct preflight.
    arm = _candidate(complete, 0)
    tail = arm["result"]["quality_waves"][-1]["worker"]
    pf = tail["prefill"]
    pf["profile_mmq_rows"].update({"52": 0, "29": 0, "26": 39, "55": 39})
    pf["profile_pair_prefix"] = 0
    arm["after"] = deepcopy(tail)
    verdict = paired_watch.judge(complete)
    assert verdict["status"] == "veto" and any(
        "inactive paired prefix" in r for r in verdict["reasons"]
    )


def test_service_passes_only_the_candidate_ticket_without_supervisor_environment(
    complete, monkeypatch, tmp_path
):
    from contextlib import contextmanager

    from lab.portable_gpu import generation_build, trial_worker

    keys = (
        "IRONMULE_PROFILE_LIVE",
        "IRONMULE_PROFILE_LIVE_STUDY",
        "IRONMULE_PROFILE_LIVE_TIP",
        "IRONMULE_LIVE_PREFLIGHT",
    )
    for key in keys:
        monkeypatch.setenv(key, "stale")

    @contextmanager
    def launch(*args, candidate, overrides, **kwargs):
        env = trial_worker._environment(candidate)
        env.update(overrides)
        yield {key: env[key] for key in keys if env.get(key) is not None}

    monkeypatch.setattr(trial_worker, "worker", launch)
    monkeypatch.setattr(generation_build, "_verified", lambda *_: tmp_path)
    for scope in (complete["champion"], complete["scope"]):
        for candidate in (False, True):
            active = candidate and "strategy" in scope
            expected = {"native": layout_policy.native(scope["binary"])}
            if active:
                expected["strategy"] = scope["strategy"]
            monkeypatch.setattr(
                trial_worker, "snapshot", lambda _, state=expected: state
            )
            with generation_build.worker(
                tmp_path, scope, tmp_path, tmp_path, candidate=candidate, timeout=1
            ) as values:
                assert values == ({keys[0]: REVIEW["ticket"]} if active else {})


def test_success_and_veto_preserve_each_observed_control_for_learning(complete):
    for status in ("passed", "veto"):
        if status == "veto":
            tail = _candidate(complete, 1)["result"]["quality_waves"][-1]
            tail["requests"][0]["ttft_ms"] = 36
        verdict = paired_watch.judge(complete)
        assert verdict["status"] == status
        observed = verdict["observation"]["feedback"]["live_capacity"]
        assert observed["plan"] == complete["scope"]["strategy"]
        for rating, order in zip(observed["orders"], verdict["rounds"], strict=True):
            assert rating["order"] == order["order"]
            assert rating["rates"] == [
                [order["quality"][arm][metric] for arm in ("A", "B", "AA")]
                for metric in ("output_tps", "per_user_tps", "requests_per_s")
            ] + [
                [
                    order["performance"][width]["output_tps"][arm]
                    for arm in ("A", "candidate", "AA")
                ]
                for width in ("2", "4")
            ]
