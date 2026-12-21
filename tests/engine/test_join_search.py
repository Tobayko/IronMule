"""Simulated nominations and marker checks only. Real speed and output parity need a new local trial."""
import ctypes
import subprocess
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from test_dual_policy import _start
from test_load_search import _measurement, _scope
from test_moe_codegen import tree  # noqa: F401
from test_stagger_retry import ADVICE, FAILURES
from test_wave_policy import BINARY

from ironmule import evolution, ggml_binary, moe_codegen, wave_policy
from ironmule._experience_store import encode
from ironmule_product.ggml_bridge import _native_strategy
from lab.portable_gpu import generations, mmvq_check, trial_worker

OBSERVED = {"source": "b"*64, "split": 7, "delayed": 4, "full": 2}


def _screen(fault=None):
    champion, history = _scope()
    champion["runtime"].update(load_advice=deepcopy(ADVICE), stagger_dispatch=wave_policy.STAGGER_RETRY,
                               stagger_prefix=7, stagger_feedback=deepcopy(FAILURES),
                               join_dispatch=wave_policy.JOIN, join_advice=deepcopy(OBSERVED))
    screen = _start(champion, history)
    seen = Counter()
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 30 and "cohort" not in plan
        key = encode(plan)
        binary = champion["binary"] if plan == screen["baseline"] else BINARY
        sample = _measurement(plan, binary, None, seen[key])
        panel = sample["mixed"]
        trial = {"digest": "3" * 64, "split": 7, "first_ms": [90.] * 16, "elapsed": 220.,
                 "pairs": 5, "short_calls": 429 if "layout" in plan else 0}
        if "bins" in plan:
            trial.update(moves=1)
        if "join" in plan:
            assert "bins" not in plan
            panel.update(join_steps=[0, 1], first_ms=[[40.]*16, [40.]*16], elapsed=[150., 155.])
            trial.update(joined=1, first_ms=[30.]*16, elapsed=120.)
            sample["decode"][:8] = [6.] * 8
            if fault == "burst" and not plan["burst"]:
                trial.update(first_ms=[20.]*16, elapsed=100.)
            if seen[key]:
                if fault == "split":
                    panel["split_digests"][1] = "5"*64
                if fault == "output":
                    trial["digest"] = "9"*64
                if fault == "throughput":
                    sample["decode"][:8] = [11.]*8
                if fault == "slow":
                    trial.update(first_ms=[300.]*16, elapsed=500.)
                if fault == "inactive":
                    trial["joined"] = 0
                if fault == "fixed":
                    panel["join_steps"][1] = 0
        panel["stagger"] = trial
        screen["rows"].append({"plan": plan, "sample": sample})
        seen[key] += 1
    assert set(seen.values()) == {2}
    winner = evolution.winner(screen)
    evolution.validate_screen(screen, winner, champion, history=history)
    return champion, history, screen, winner


def test_join_nomination_needs_control_orders_and_no_burst():
    champion, history, screen, win = _screen("burst")
    assert win["join"] == 1 and win["burst"] == 0
    assert mmvq_check.required({**champion, "strategy": win})
    for packed in (0, 1):
        for burst in (0, 1):
            assert sum(p.get("join") == 1 and p["burst"] == burst and p["packed"] == packed
                       for p in (r["plan"] for r in screen["rows"])) == 2
    for field in ("stagger_feedback", "join_advice"):
        changed = deepcopy(screen)
        changed["wave"].pop(field)
        with pytest.raises(ValueError):
            evolution.validate_screen(changed, win, champion, history=history)
    screen["rows"].pop(-1)
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, win, champion, history=history)


@pytest.mark.parametrize("fault", ["split", "output", "throughput", "slow", "inactive", "fixed"])
def test_failed_second_repeat_cannot_win(fault):
    assert "join" not in _screen(fault)[-1]


def test_coordinated_edits_and_unbound_evidence_are_rejected():
    champion, history, screen, win = _screen()
    assert win["join"] == 1
    for bad in ({"joined": True}, {"joined": 2}, {"deferred": 1}, {"pairs": 6}, {"moves": 0}):
        changed = deepcopy(screen)
        for row in changed["rows"]:
            if row["plan"] == win:
                row["sample"]["mixed"]["stagger"].update(bad)
        with pytest.raises(ValueError):
            evolution.validate_screen(changed, win, champion, history=history)
    for field in ("join_dispatch", "join_advice", "stagger_feedback", "stagger_dispatch", "stagger_prefix"):
        changed = deepcopy(champion)
        changed["runtime"].pop(field)
        with pytest.raises(ValueError):
            wave_policy.stagger_enabled(changed, win)
    for extra in ({"join": True}, {"join": 0}, {"join": 2}, {"bins": 1}, {"cohort": 7},
                  {"short": 4}, {"lead": 3}, {"triple": 1}):
        with pytest.raises(ValueError):
            evolution.validate(dict(win, **extra))


def test_runtime_inputs_bound_to_independent_aggregate(monkeypatch):
    monkeypatch.delenv("IRONMULE_BURST_COUNTERPROBE", raising=False)
    monkeypatch.setenv("IRONMULE_LOAD_ADVICE", encode(ADVICE).decode())
    monkeypatch.setenv("IRONMULE_STAGGER_PREFIX", "7")
    monkeypatch.setenv("IRONMULE_STAGGER_FEEDBACK", encode(FAILURES).decode())
    monkeypatch.setenv("IRONMULE_JOIN_ADVICE", encode(OBSERVED).decode())
    with patch.object(generations.cuda_dream, "_scope", side_effect=lambda _: {"runtime": {"group_equal_prompts": True}}):
        runtime = generations.binding(None)["runtime"]
        assert runtime["join_advice"] == OBSERVED and runtime["join_dispatch"] == wave_policy.JOIN
        for bad in ({"source": ADVICE["source"]}, {"full": 1}, {"full": True}, {"split": 6},
                    {"delayed": 4.}, {"source": "z"*64}, {"promote": True}, {"delayed": 6}):
            monkeypatch.setenv("IRONMULE_JOIN_ADVICE", encode({**OBSERVED, **bad}).decode())
            with pytest.raises(ValueError):
                generations.binding(None)
        monkeypatch.setenv("IRONMULE_JOIN_ADVICE", encode(OBSERVED).decode())
        monkeypatch.delenv("IRONMULE_STAGGER_FEEDBACK")
        with pytest.raises(ValueError):
            generations.binding(None)


def test_native_join_marker_survives_recovery_and_requires_matching_worker(tree, tmp_path, monkeypatch):  # noqa: F811
    plan = _screen()[-1]
    assert plan["join"] == 1
    mmq = tree / moe_codegen.TARGET / "mmq.cu"
    stock = mmq.read_bytes()
    moe_codegen.patch(tree, plan)
    marker = mmq.read_bytes()
    assert b'"join":1' in marker and moe_codegen._known_mmq(stock, marker)
    assert not moe_codegen._known_mmq(stock, marker.replace(b'"join":1', b'"join":0'))
    assert moe_codegen.patch(tree, None) == moe_codegen.PINS
    library = tmp_path / "libggml-cuda.so"
    subprocess.run(["c++", "-x", "c++", "-", "-shared", "-fPIC", "-o", library],
                   input=moe_codegen._mmq(b"", plan), check=True, timeout=30)
    engine = SimpleNamespace(L=SimpleNamespace(_lib=ctypes.CDLL(str(library))), gpu_layers=1)
    monkeypatch.setattr(ggml_binary, "_mapped_images", lambda *_, **kw: [(kw["only"], str(library), None)])
    for field, env in trial_worker.STRATEGY_ENV.items():
        if field in plan:
            monkeypatch.setenv(env, str(plan[field]))
        else:
            monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("IRONMULE_MOE_JOIN", "1")
    with pytest.raises(ValueError, match="worker first decode mode"):
        _native_strategy(engine)
    engine._moe_join = True
    assert _native_strategy(engine) == plan
    monkeypatch.delenv("IRONMULE_MOE_JOIN")
    with pytest.raises(ValueError, match="flags differ"):
        _native_strategy(engine)


def test_memory_rejects_unassigned_counters_and_skips_idle_mixed_trials():
    from ironmule import load_memory

    panel = {"join_enabled": True, "streamed": 9, "short_mmq_calls_by_wave": [429, 78], "lead_uses_by_wave": [0, 0]}
    candidate = {"quality": panel}
    for load in ("2", "4", "8", "16", "aggregate"):
        candidate[load] = {}
    order = {"arrivals": {"B": candidate}}
    for key, value in {"join_steps": 1, "join_early": 7, "join_late": 9, "join_capacity_bound": 1}.items():
        panel[key] = value
        panel[key + "_by_wave"] = [value, 0]
        for load in ("2", "4", "8", "16", "aggregate"):
            candidate[load][key] = 0
    check = load_memory._check_joins
    check(candidate, True)
    assert load_memory._mixed_active(order, 0)
    with pytest.raises(ValueError):
        check(candidate, False)
    for field, value in (("join_steps", True), ("join_early", 8), ("join_late", 10), ("join_capacity_bound", 0)):
        bad = deepcopy(candidate)
        bad["quality"][field] = value
        bad["quality"][field + "_by_wave"][0] = value
        with pytest.raises(ValueError):
            check(bad, True)
    for key in ("join_steps", "join_early", "join_late"):
        panel[key] = panel[key + "_by_wave"][0] = 0
    check(candidate, True)
    assert not load_memory._mixed_active(order, 0)
