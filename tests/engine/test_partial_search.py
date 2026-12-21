"""Historical fixtures exercise the adaptive search and memory, without device qualification."""
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import pytest
from test_dual_policy import _start
from test_load_search import _measurement, _scope
from test_stagger_retry import ADVICE, FAILURES
from test_wave_policy import BINARY

from ironmule import arrival_policy, evolution, load_memory, wave_policy
from ironmule._experience_store import encode
from lab.portable_gpu import generations

HISTORY = {"source": "b"*64, "split": 7, "threshold": 6, "mismatches": 12}


def _run(fault=None):
    champion, history = _scope()
    champion["runtime"].update(load_advice=deepcopy(ADVICE), stagger_dispatch=wave_policy.STAGGER_RETRY,
                               stagger_prefix=7, stagger_feedback=deepcopy(FAILURES),
                               partial_dispatch=arrival_policy.PARTIAL, partial_advice=deepcopy(HISTORY))
    screen = _start(champion, history)
    seen = Counter()
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 30 and not {"cohort", "join", "partial"}.intersection(plan)
        key = encode(plan)
        binary = champion["binary"] if plan == screen["baseline"] else BINARY
        sample = _measurement(plan, binary, None, seen[key])
        panel = sample["mixed"]
        trial = {"digest": "3" * 64, "split": 7, "first_ms": [90.] * 16, "elapsed": 220.,
                 "pairs": 5, "short_calls": 429 if "layout" in plan else 0}
        if "bins" in plan:
            trial.update(moves=1)
        if plan.get("stripe_map") == [0, 16, 32]:
            sample["decode"][:8] = [5.]*8
            panel.update(first_ms=[[40.]*16, [40.]*16], elapsed=[150., 155.])
            trial.update(first_ms=[30.]*16, elapsed=120.)
            if seen[key]:
                if fault == "split":
                    panel["split_digests"][1] = "5"*64
                if fault == "output":
                    trial["digest"] = "9"*64
                if fault == "throughput":
                    sample["decode"][2:8] = [13.]*6
                if fault == "slow":
                    trial.update(first_ms=[300.]*16, elapsed=500.)
                if fault == "tie":
                    sample["decode"][:2] = [7., 7.]
                if fault == "two":
                    sample["decode"][:2] = [5., 10.]
        panel["stagger"] = trial
        screen["rows"].append({"plan": plan, "sample": sample})
        seen[key] += 1
    assert set(seen.values()) == {2}
    winner = evolution.winner(screen)
    evolution.validate_screen(screen, winner, champion, history=history)
    return champion, history, screen, winner


def test_native_two_only_probes_the_weak_width_and_repeats_each_no_burst_control():
    parent, history, screen, winner = _run()
    assert winner["stripe_map"] == [0, 16, 32]
    assert screen["wave"]["partial_advice"] == HISTORY
    for packed in (0, 1):
        maps = [p for p in (r["plan"] for r in screen["rows"]) if p["packed"] == packed and "layout" in p]
        assert sum(p["burst"] == 0 for p in maps) == 2
        for mapping in ([8, 16, 32], [0, 16, 32]):
            assert sum(p["stripe_map"] == mapping and p["burst"] and "bins" not in p for p in maps) == 2
    for key in ("partial_advice", "stagger_feedback", "stagger"):
        broken = deepcopy(screen)
        broken["wave"].pop(key)
        with pytest.raises(ValueError):
            evolution.validate_screen(broken, winner, parent, history=history)


@pytest.mark.parametrize("fault", ["split", "output", "throughput", "slow", "tie", "two"])
def test_failed_second_repetition_cannot_displace_the_wider_map(fault):
    assert _run(fault)[-1]["stripe_map"] != [0, 16, 32]


def test_assignment_excludes_mismatching_placements_and_untouched_controls():
    parent, _, _, winner = _run()
    threshold = arrival_policy.partial_threshold
    assert threshold(parent, None) == 0
    assert threshold(parent, {**winner, "burst": 0}) == 0
    assert threshold(parent, {**winner, "burst": 1}) == 0  # paid waiting
    winner.update(gather=0, gather_map=[0]*8, burst=1)
    assert threshold(parent, winner) == 6
    for conflicting in ({"cohort": 7}, {"join": 1}, {"burst": True}):
        with pytest.raises(ValueError):
            threshold(parent, {**winner, **conflicting})
    for key in ("partial_dispatch", "partial_advice", "stagger_dispatch", "stagger_feedback"):
        stale = deepcopy(parent)
        stale["runtime"].pop(key)
        with pytest.raises(ValueError):
            threshold(stale, winner)


def test_partial_runtime_is_distinct_from_the_failed_join(monkeypatch):
    for key in ("BURST_COUNTERPROBE", "JOIN_ADVICE"):
        monkeypatch.delenv("IRONMULE_" + key, raising=False)
    monkeypatch.setenv("IRONMULE_LOAD_ADVICE", encode(ADVICE).decode())
    monkeypatch.setenv("IRONMULE_STAGGER_PREFIX", "7")
    monkeypatch.setenv("IRONMULE_STAGGER_FEEDBACK", encode(FAILURES).decode())
    monkeypatch.setenv("IRONMULE_PARTIAL_ADVICE", encode(HISTORY).decode())
    with patch.object(generations.cuda_dream, "_scope", side_effect=lambda _: {"runtime": {"group_equal_prompts": True}}):
        runtime = generations.binding(None)["runtime"]
        assert runtime["partial_dispatch"] == arrival_policy.PARTIAL and runtime["partial_advice"] == HISTORY
        assert "join_dispatch" not in runtime and "join_advice" not in runtime
        for bad in ({"source": ADVICE["source"]}, {"mismatches": 8}, {"split": 6}, {"threshold": 3},
                    {"threshold": 8}, {"threshold": 6.}, {"activate": True}):
            monkeypatch.setenv("IRONMULE_PARTIAL_ADVICE", encode({**HISTORY, **bad}).decode())
            with pytest.raises(ValueError):
                generations.binding(None)
        monkeypatch.setenv("IRONMULE_PARTIAL_ADVICE", encode(HISTORY).decode())
        monkeypatch.setenv("IRONMULE_JOIN_ADVICE", encode(HISTORY).decode())
        with pytest.raises(ValueError):
            generations.binding(None)


def test_memory_reconciles_real_held_events_with_their_order():
    row = {"depth": 2, "scan_us": 11, "first_us": 3, "joined": 0, "drained": 0, "streamed": 14, "limit_ms": 0,
           "partial": {"width": 7, "matched": 5, "gaps_us": [3, 5, 6, 8, 10], "max_tokens": 32}}
    candidate = {load: {"partial_count": 0, "partial_held": 0} for load in ("2", "4", "8", "16", "aggregate")}
    candidate["quality"] = {"partial_enabled": True, "partial_held": 5, "partial_count": 1, "streamed": 14,
                            "partial_events_by_wave": [[row], []]}
    check = load_memory._check_partial
    check(candidate, 6)
    for wrong in ({"matched": 4}, {"width": 8}, {"matched": 5.}, {"gaps_us": [3, 7, 6, 8, 10]}):
        bad = deepcopy(candidate)
        bad["quality"]["partial_events_by_wave"][0][0]["partial"].update(wrong)
        with pytest.raises(ValueError):
            check(bad, 6)
    with pytest.raises(ValueError):
        check(candidate, 0)
    candidate["2"]["partial_held"] = 1
    with pytest.raises(ValueError):
        check(candidate, 6)
