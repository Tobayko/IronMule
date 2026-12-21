"""Reproduce the two native batches in the offline scheduler and bind them to a frozen probe."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_late_pair_engine import late_pair, streams  # noqa: F401
from test_odd_build import odd_plan  # noqa: F401
from test_packet_policy import _scope

from ironmule import arrival_policy, ggml_engine, mixed_policy, ttft_policy, wave_policy
from ironmule_product import ggml_bridge
from lab.portable_gpu import generation_build, strategy_probe, strategy_search


@pytest.fixture
def bound(odd_plan):  # noqa: F811
    plan = {key: value for key, value in odd_plan.items() if key != "odd_triple"}
    scope, _ = _scope()
    scope.update(strategy=plan, binary={"libggml-cuda.so": "a" * 64})
    runtime = scope["runtime"]
    advice = {"source": "8" * 64, "current": runtime["packet_advice"]["source"], "studies": 2, "orders": 2}
    runtime.update(late_pair_dispatch=wave_policy.LATE_PAIR, late_pair_advice=advice)
    return scope


def test_incomplete_control_keeps_the_mixed_probe_and_forbids_the_extra_poll(bound):
    plan = bound["strategy"]
    runtime = bound["runtime"]
    advice = runtime.pop("late_pair_advice")
    del runtime["late_pair_dispatch"]
    rows = [[[False, False], [True, False], [False, False]],
            [[False, False], [False, True], [None, False]]]
    runtime["late_pair_abstention"] = {"source": advice["source"], "current": advice["current"],
                                        "observations": rows}
    assert arrival_policy.packet_dispatch(bound, plan)
    assert not arrival_policy.late_pair_dispatch(bound, plan)
    for edit in ({"late_pair_advice": advice}, {"late_pair_dispatch": wave_policy.LATE_PAIR}):
        with pytest.raises(ValueError):
            wave_policy.stagger_enabled({"runtime": {**runtime, **edit}}, plan)
    for replacement in (False, 0, 1, "unknown"):
        rows[1][2][0] = replacement
        with pytest.raises(ValueError):
            wave_policy.stagger_enabled(bound, plan)


def test_frozen_catch_requires_both_hashes_and_a_no_wait_successor(bound):
    plan = bound["strategy"]
    assert arrival_policy.late_pair_dispatch(bound, plan)
    for candidate in (None, dict(plan, burst=0), dict(plan, ordered=1),
                      dict(plan, gather=2, gather_map=[2] + [0] * 7)):
        assert not arrival_policy.late_pair_dispatch(bound, candidate)
    for change in ({"current": "f" * 64}, {"source": "9" * 64}, {"source": "invalid"}, {"studies": 2.0},
                   {"orders": True}, {"orders": 13}, {"activate": True}):
        broken = deepcopy(bound)
        broken["runtime"]["late_pair_advice"].update(change)
        with pytest.raises(ValueError):
            arrival_policy.late_pair_dispatch(broken, plan)


@pytest.mark.parametrize("fault", [None, "output", "stop", "inactive", "fallback", "no-calls", "one-call"])
def test_complete_native_schedule_and_matching_output_required(late_pair, monkeypatch, fault):  # noqa: F811
    engine, _ = late_pair
    tokens = iter([100, 200, 300, 400])
    tok = SimpleNamespace(encode=lambda *_a, **_kw: [next(tokens)] * 160)
    original = engine.run
    if fault == "inactive":
        engine._moe_late_pair = False

    def run(jobs, **kwargs):
        served = original(jobs, **kwargs)
        if kwargs.get("admit"):
            if fault == "output":
                served[-1].tokens[-1] += 1
            if fault == "stop":
                served[-1].reason = "eos"
            if fault == "fallback":
                engine.full_fallback_rows += 1
        return served

    monkeypatch.setattr(engine, "run", run)

    def check():
        delta = {"no-calls": 0, "one-call": 1}.get(fault, 78)
        counts = iter([100, 178, 178, 178 + delta])
        return strategy_probe._late_holdout(engine, ggml_engine.Job, tok, lambda: next(counts))

    if fault:
        with pytest.raises((ValueError, RuntimeError)):
            check()
        return
    proof = check()
    assert proof["pairs"] == [2, 2] and proof["rows"] == [596, 596] and proof["full"] == proof["delayed"]
    assert engine._free == list(range(16))
    for change in ({"caught": True}, {"checks": 1.0}, {"full": "bad"}, {"rows": [596, 298]},
                   {"pairs": [2, 2.]}, {"elapsed": 0}, {"layout_calls": [78., 78]}, {"layout_calls": [77, 78]},
                   {"layout_calls": [78, 77]}, {"layout_calls": [2**62, 2**62]}):
        with pytest.raises(ValueError):
            ttft_policy.check_late_pair({"late_pair": dict(proof, **change)}, required=True)
    with pytest.raises(ValueError):
        ttft_policy.check_late_pair({"late_pair": proof}, required=False)


def test_native_assignment_cannot_be_substituted_by_environment(bound, monkeypatch):
    plan = bound["strategy"]
    image = SimpleNamespace(ironmule_strategy_json=lambda: json.dumps(plan).encode())
    monkeypatch.setattr(ggml_bridge, "_cuda_image", lambda _: (image, True))
    for flag in ("graph", "packed", "ordered", "burst", "triple", "gather"):
        key = "GGML_CUDA_GRAPH_OPT" if flag == "graph" else "IRONMULE_MOE_" + flag.upper()
        monkeypatch.setenv(key, str(plan[flag]))
    monkeypatch.setenv("IRONMULE_MOE_LATE_PAIR", wave_policy.LATE_PAIR)
    engine = SimpleNamespace(_moe_late_pair=True)
    assert ggml_bridge._native_strategy(engine) == plan
    with pytest.raises(ValueError):
        ggml_bridge._native_strategy(SimpleNamespace())
    plan.update(gather=2, gather_map=[2] + [0] * 7)
    monkeypatch.setenv("IRONMULE_MOE_GATHER", "2")
    with pytest.raises(ValueError):
        ggml_bridge._native_strategy(engine)


def test_holdout_only_on_matching_frozen_confirmation(bound, monkeypatch, tmp_path):
    args = SimpleNamespace(bindings=tmp_path, build=tmp_path, state=tmp_path, timeout=1, model=tmp_path)
    monkeypatch.setattr(generation_build, "_destination", lambda *_: tmp_path)
    monkeypatch.setattr(generation_build, "_verified", lambda *_: tmp_path)
    monkeypatch.setenv("IRONMULE_MOE_LATE_PAIR", "foreign")
    seen = []

    def launch(*args, env, **kwargs):
        seen.append(env.get("IRONMULE_MOE_LATE_PAIR"))
        raise InterruptedError

    monkeypatch.setattr(strategy_search.subprocess, "Popen", launch)
    options = {"frozen": bound["binary"], "mixed": mixed_policy.VERSION, "stagger": 7, "lead_protocol": mixed_policy.SPLIT}
    for label, change in (("screen-0", {}), ("confirmation", {"stagger": 6}), ("confirmation", {"frozen": {}})):
        with pytest.raises(ValueError):
            strategy_search._probe(args, tmp_path, bound["strategy"], label, scope=bound, **{**options, **change})
    for label, scope in (("screen-0", None), ("confirmation", bound)):
        with pytest.raises(InterruptedError):
            strategy_search._probe(args, tmp_path, bound["strategy"], label, scope=scope, **options)
    assert seen == [None, wave_policy.LATE_PAIR]
