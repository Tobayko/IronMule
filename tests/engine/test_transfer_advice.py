"""Cross-device advice. Real journals and independent grading with synthetic GPU and HTTP data."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_generation_history import _comparison
from test_layout_codegen import original  # noqa: F401
from test_paired_watch import archive  # noqa: F401

from ironmule import (
    arrival_policy,
    dream,
    layout_codegen,
    layout_policy,
    reduction_policy,
    ttft_feedback,
    ttft_policy,
)
from ironmule._experience_store import encode
from ironmule.experience import Memory
from lab.portable_gpu import (
    champion_store,
    generations,
    layout_lab,
    paired_watch,
    reduction_session,
    strategy_search,
    transfer_advice,
)
from lab.portable_gpu import generation_history as journal

FIRST = [128, 16]
SECOND = [512, 64]
STOCK = dict.fromkeys(paired_watch.NATIVE.values(), "a"*64)


def _base(template, device="a", gpu="first", build="old"):
    scope = {k: copy.deepcopy(v) for k, v in template["scope"].items()
             if k not in ("shape", "binary", "generated_sha256")}
    scope["hardware"].update(gpu=gpu, cc="8.6", device_sha256=device*64, driver="fixture", vram_mib=46000)
    scope["runtime"].update(group_equal_prompts=True, prefill_pair_limit=2, build=build)
    return scope


def _grid():
    return [{"threads": t, "parts": p, "rows": width, "us": float(width*t)}
            for t, p in reduction_policy.ARMS for width in reduction_policy.WIDTHS]


def _change_tokens(data):
    request = data["rounds"][1]["arms"][0]["result"]["copy_waves"][0]["requests"][0]
    request["prompt_tokens"] += 1
    request["total_tokens"] += 1


def _trial(memory, base, template, shape, *, passed=True, layout=None, drift=False):
    h = journal.load(memory, base)
    key = memory.append(journal.CALIBRATION, base, {"timings": _grid(), "binary": STOCK, "at_ns": h.state.revision})
    binary = {**STOCK, "libggml-cuda.so": ("c" if h.champion else "b") * 64}
    data, source, canary = _comparison(template, base, h, shape, binary, 100, 85 if passed else 110, STOCK)
    header = None
    if layout:
        from test_layout_generation import _isolated, _screen, _telemetry

        args, headers, patch = layout
        check = _isolated(memory, base, h, patch)
        screen, confirmation = _screen(args, h, patch, binary)
        proposal, model = journal.propose(memory, base, h, key, _grid(), screen=screen)
        plan = model["strategy"]
        data["scope"]["strategy"] = plan
        data.update(screen=screen, confirmation=confirmation, layout_test=check)
        _telemetry(canary, plan)
        for period in data["rounds"]:
            arm = next(a for a in period["arms"] if a["name"] == "B")
            for phase in ("before", "after"):
                _telemetry(arm[phase], plan)
        header = layout_codegen.generate(headers[0]["src/ggml-cuda/mmq.cuh"], tuple(plan["layout"]["bits"]))
    else:
        proposal = memory.append(journal.PROPOSAL, base, {"parent": h.state.active, "shape": shape, "calibration": key},
                                 dependencies=[key])
    if drift:
        _change_tokens(data)
    verdict = reduction_session.watch(data)
    if drift:
        assert any("answer digests" in reason for reason in verdict["reasons"])
    assert verdict["status"] == ("passed" if passed else "veto")
    return journal.decide(memory, base, h, proposal, data, source, journal.ORACLE, verdict,
                          canary if passed else None, .5, layout_header=header)


def test_transfer_code_and_new_protocols_have_a_distinct_runtime_binding(archive, monkeypatch):  # noqa: F811
    monkeypatch.setattr(generations.cuda_dream, "_scope", lambda _: _base(archive))
    runtime = generations.binding(None)["runtime"]
    assert runtime["arrival_policy"] == arrival_policy.DRAIN != arrival_policy.QUEUED
    assert runtime["panel_feedback"] == ttft_feedback.PANELS
    assert runtime["continuation"] == ttft_policy.CONTINUATION
    digest = generations.file_sha256
    monkeypatch.setattr(generations, "file_sha256",
                        lambda path: "0" * 64 if path.endswith("/transfer_advice.py") else digest(path))
    assert generations.binding(None)["runtime"]["generation_code"] != runtime["generation_code"]


@pytest.mark.parametrize("imported", [False, True])
def test_runtime_change_prefers_same_device_and_respects_its_rollback(
        tmp_path, archive, monkeypatch, imported):  # noqa: F811
    source = Memory(tmp_path / "source")
    a = _base(archive)
    b = _base(archive, "b", "second")
    target = _base(archive, build="new")
    prior = _trial(source, a, archive, FIRST)
    other = _trial(source, b, archive, SECOND)
    memory = source
    if imported:
        memory = Memory(tmp_path / "live")
        assert memory.import_file(source.export(tmp_path / "earlier.zip"))
    advice = journal._prior_winner(memory, target)
    assert advice["decision"] == prior.active and advice["shape"] == FIRST
    assert advice["device_match"] == "same_device"
    assert journal.load(memory, target).state == champion_store.State()
    # The source can be revoked while the independent watcher runs. Make
    # that race deterministic, both locally and via a later archive merge.
    history = journal.load(source, a)
    replay = journal._replay_records

    def change_during_replay(memory, scope, state, rows):
        result = replay(memory, scope, state, rows)
        if scope == a:
            journal.withdraw(source, a, history, "operator")
            if imported:
                assert memory.import_file(source.export(tmp_path / "later.zip"))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(journal, "_replay_records", change_during_replay)
        advice = journal._prior_winner(memory, target)
    assert advice["decision"] == other.active and advice["device_match"] == "other_device"
    assert journal._prior_winner(memory, dict(target, workloads=["different"])) is None
    assert journal._prior_winner(memory, dict(target, gguf_sha256="0"*64)) is None
    assert journal._prior_winner(memory, _base(archive, "b", "contradictory")) is None


@pytest.mark.skipif(dream._lib() is None, reason="Rust Dream planner required")
def test_import_order_does_not_override_fresh_local_calibration(tmp_path, archive):  # noqa: F811
    products = []
    for device, shape in (("a", FIRST), ("b", SECOND)):
        source = Memory(tmp_path / device)
        _trial(source, _base(archive, device), archive, shape)
        products.append(source.export(tmp_path / f"{device}.zip"))
    base = _base(archive, "c", build="new")
    decisions = []
    for n, order in enumerate((products, products[::-1])):
        memory = Memory(tmp_path / f"target-{n}")
        for path in order:
            assert memory.import_file(path)
        h = journal.load(memory, base)
        assert not h.trials and not h.watch and not h.champion
        key = memory.append(journal.CALIBRATION, base, {"timings": _grid(), "binary": STOCK})
        proposal, model = journal.propose(memory, base, h, key, _grid())
        assert model["predictions"]["128x16"] < model["predictions"]["512x64"]
        assert model["shape"] == FIRST and model["advice"]["device_match"] == "same_gpu"
        assert model["advice"]["imported"] and model["training_rows"] == 90
        assert model["parent"] is None and model["watcher"]["counts"]["history"] == 0
        row, = [r for r in memory.entries() if r["id"] == proposal]
        assert row["dependencies"] == [key] and journal.load(memory, base) == h
        decisions.append(model["advice"]["decision"])
    assert decisions[0] == decisions[1]


def test_uncommitted_local_append_cannot_win_and_ambiguous_import_is_skipped(tmp_path, archive):  # noqa: F811
    memory = Memory(tmp_path / "source")
    base = _base(archive)
    target = _base(archive, "b")
    state = _trial(memory, base, archive, FIRST)
    winner, = memory.entries(kind=champion_store.DECISION)
    memory.append(champion_store.DECISION, base,
                  dict(winner["payload"], at_ns=winner["payload"]["at_ns"] + 1),
                  artifacts={name: memory.read_artifact(state.active, name) for name in winner["artifacts"]},
                  dependencies=winner["dependencies"])
    assert journal._prior_winner(memory, target)["decision"] == state.active
    foreign = Memory(tmp_path / "target")
    assert foreign.import_file(memory.export(tmp_path / "ambiguous.zip"))
    assert journal._prior_winner(foreign, target) is None
    assert journal.load(foreign, target).state == champion_store.State()


def test_consistently_rehashed_but_unreproducible_import_cannot_give_advice(tmp_path, archive):  # noqa: F811
    source = Memory(tmp_path / "source")
    base = _base(archive)
    _trial(source, base, archive, FIRST)
    for change in ("device", "calibration", "verdict", "previous"):
        # Rebuild the dependency closure, including all content digests. A
        # transport checksum alone cannot detect any of these substitutions.
        modified = Memory(tmp_path / change)
        other = _base(archive, "b") if change == "device" else base
        remap = {}
        for row in source.entries():
            payload = row["payload"]
            artifacts = {k: source.read_artifact(row["id"], k) for k in row["artifacts"]}
            if change == "calibration" and row["kind"] == journal.CALIBRATION:
                payload["timings"].pop()
            if row["kind"] == journal.PROPOSAL:
                payload["calibration"] = remap[payload["calibration"]]
            if row["kind"] == champion_store.DECISION:
                payload["proposal"] = remap[payload["proposal"]]
                if change == "previous":
                    payload["previous"] = ""
                if change == "verdict":
                    trial = json.loads(artifacts["trial.json"])
                    _change_tokens(trial)
                    artifacts["trial.json"] = encode(trial)
            remap[row["id"]] = modified.append(
                row["kind"], other, payload, dependencies=[remap[k] for k in row["dependencies"]],
                artifacts=artifacts)
        target = Memory(tmp_path / ("target-" + change))
        assert target.import_file(modified.export(tmp_path / f"{change}.zip"))
        assert journal._prior_winner(target, _base(archive, "b", build="new")) is None, change


@pytest.mark.skipif(dream._lib() is None, reason="Rust Dream planner required")
def test_layout_veto_can_suggest_only_routes_after_a_new_local_pass(
        tmp_path, archive, original, monkeypatch):  # noqa: F811
    from test_layout_generation import routes

    source = Memory(tmp_path / "source")
    a = _base(archive)
    prior = _trial(source, a, archive, FIRST)
    stage = tmp_path / "screen"
    args = SimpleNamespace(bindings=stage, build=stage, jobs=1, state=stage, layout_routes=routes())
    with monkeypatch.context() as patch:
        veto = _trial(source, a, archive, FIRST, passed=False, layout=(args, original, patch))
    assert veto.active == prior.active and veto.event != prior.active

    # Import the raw labels and measurements. They cannot select an image.
    memory = Memory(tmp_path / "target")
    assert memory.import_file(source.export(tmp_path / "source.zip"))
    b = _base(archive, "b", "second", "new")
    b["runtime"]["ttft_feedback"] = ttft_feedback.VERSION
    args = SimpleNamespace(evolve=None, bindings=Path(os.environ["IRONMULE_TEST_MODERN_LLAMA_SOURCE"]).parents[1],
                           build=tmp_path / "build", state=tmp_path, layout_traces=None)
    h = journal.load(memory, b)
    assert h.state == champion_store.State() and generations._routes(args, h, memory, b) is None
    state = _trial(memory, b, archive, FIRST)
    h = journal.load(memory, b)
    assert state.generation == state.revision == 1 and state.active != prior.active and len(h.watch) == 1
    assert generations._routes(SimpleNamespace(evolve=False), h, memory, b) is None
    other = dict(b, hardware={**b["hardware"], "cc": "8.9"})
    assert generations._routes(args, h, memory, other) is None
    explicit = routes()
    explicit["holdout"].reverse()
    path = tmp_path / "explicit.json"
    path.write_bytes(encode(explicit))
    assert generations._routes(SimpleNamespace(layout_traces=path), h, memory, b) == explicit
    before = memory.verify()
    with monkeypatch.context() as patch:
        patch.setattr(transfer_advice, "_MAX_EVENTS", 1)
        patch.setattr(journal, "_replay_records", lambda *a: pytest.fail("unbounded source replay"))
        assert generations._routes(args, h, memory, b) is None
    selected = generations._routes(args, h, memory, b)
    assert selected == routes()
    assert layout_policy.select(selected, state.active)["parent"] == state.active
    assert journal.load(memory, b) == h and memory.verify() == before

    # The next real controller step must run a fresh device check. An
    # imported numerical receipt cannot reach the first service build.
    monkeypatch.setattr(generations, "_current", lambda *args: None)
    monkeypatch.setattr(strategy_search, "build", lambda *a, **kw: pytest.fail("unverified service build"))

    def reject(*args, **kwargs):
        raise ValueError("fresh device check required")

    monkeypatch.setattr(layout_lab, "_experiment", reject)
    with pytest.raises(ValueError, match="fresh device check required"):
        generations.step(args, memory, b, h, tmp_path, checked_routes=selected)
    assert journal.load(memory, b) == h and memory.verify() == before
    _trial(memory, b, archive, SECOND, passed=False)
    assert generations._routes(args, h, memory, b) is None
    assert generations._routes(args, journal.load(memory, b), memory, b) is None


@pytest.mark.parametrize("drift", [False, True])
@pytest.mark.skipif(dream._lib() is None, reason="Rust Dream planner required")
def test_layout_advice_excludes_withdrawn_winners_and_token_mismatch(
        tmp_path, archive, original, monkeypatch, drift):  # noqa: F811
    from test_layout_generation import routes

    memory = Memory(tmp_path / "live")
    a = _base(archive)
    b = _base(archive, build="new")
    b["runtime"]["ttft_feedback"] = ttft_feedback.VERSION
    _trial(memory, a, archive, FIRST)
    stage = tmp_path / "screen"
    args = SimpleNamespace(bindings=stage, build=stage, jobs=1, state=stage, layout_routes=routes())
    with monkeypatch.context() as patch:
        tip = _trial(memory, a, archive, FIRST, passed=not drift, layout=(args, original, patch), drift=drift)
    _trial(memory, b, archive, SECOND)
    local = journal.load(memory, b)
    options = SimpleNamespace(evolve=True)
    if not drift:
        assert tip.generation == 2
        assert generations._routes(options, local, memory, b) == routes()
        journal.withdraw(memory, a, journal.load(memory, a), "canary")
    else:
        assert tip.generation == 1 and tip.event != tip.active
    assert generations._routes(options, local, memory, b) is None
    assert journal.load(memory, b) == local
