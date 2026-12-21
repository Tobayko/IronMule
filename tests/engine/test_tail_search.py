"""Simulated repetitions exercise selection and replay, never hardware qualification."""
import math
from collections import Counter
from copy import deepcopy

import pytest
from test_dual_policy import _start
from test_load_search import _measurement, _scope
from test_partial_search import HISTORY
from test_stagger_retry import ADVICE, FAILURES
from test_wave_policy import BINARY

from ironmule import arrival_policy, evolution, tail_policy, wave_policy
from ironmule._experience_store import encode

TAIL = {"source": "c" * 64, "mixed_orders": 2, "four_orders": 1, "split": 7}


def _search(fault=None):
    champion, history = _scope()
    champion["runtime"].update(load_advice=deepcopy(ADVICE), stagger_dispatch=wave_policy.STAGGER_RETRY,
                               stagger_prefix=7, stagger_feedback=deepcopy(FAILURES),
                               partial_dispatch=arrival_policy.PARTIAL, partial_advice=deepcopy(HISTORY),
                               tail_dispatch=wave_policy.TAIL, tail_advice=deepcopy(TAIL))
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
        if plan.get("stripe_map") == [8, 0, 32]:
            sample["decode"][:8] = [5.]*8
            panel.update(first_ms=[[40.]*16, [40.]*16], elapsed=[150., 155.])
            trial.update(first_ms=[30.]*16, elapsed=120.)
            for i in (2, 3):
                sample["first_ms"][i][-2] = 120.
                sample["prefill"][i] = 100.
                sample["first_ms"][i][-1] = sample["p95"][i] = 125.
            if seen[key]:
                if fault == "split":
                    panel["split_digests"][1] = "5"*64
                if fault == "output":
                    trial["digest"] = "9"*64
                if fault == "throughput":
                    sample["decode"][2:8] = [13.]*6
                if fault == "slow":
                    trial.update(first_ms=[300.]*16, elapsed=500.)
                if fault in ("tie", "regress"):
                    sample["first_ms"][3][-1] = sample["p95"][3] = 160. if fault == "tie" else 161.
        panel["stagger"] = trial
        screen["rows"].append({"plan": plan, "sample": sample})
        seen[key] += 1
    assert set(seen.values()) == {2}
    winner = evolution.winner(screen)
    evolution.validate_screen(screen, winner, champion, history=history)
    return champion, history, screen, winner


def test_native_four_requires_matched_other_columns_and_repeats():
    parent, history, screen, winner = _search()
    assert winner["stripe_map"] == [8, 0, 32]
    assert screen["wave"]["tail_advice"] == TAIL
    for packed in (0, 1):
        maps = [p for p in (r["plan"] for r in screen["rows"]) if p["packed"] == packed and "layout" in p]
        assert sum(p["burst"] == 0 for p in maps) == 2
        for mapping in ([8, 16, 32], [8, 0, 32]):
            assert sum(p["stripe_map"] == mapping and p["burst"] and "bins" not in p for p in maps) == 2
    for key in ("tail_advice", "partial_advice", "stagger_feedback", "stagger"):
        broken = deepcopy(screen)
        broken["wave"].pop(key)
        with pytest.raises(ValueError):
            evolution.validate_screen(broken, winner, parent, history=history)
    screen["wave"]["tail_advice"]["four_orders"] = 2
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, winner, parent, history=history)


@pytest.mark.parametrize("fault", ["split", "output", "throughput", "slow", "tie", "regress"])
def test_failed_second_repetition_cannot_displace_the_wider_map(fault):
    assert _search(fault)[-1]["stripe_map"] != [8, 0, 32]


def _timings():
    return {"p95": [10.]*10, "mixed": {"first_ms": [[10.]*16, [10.]*16],
                                      "stagger": {"first_ms": [10.]*16, "split": 7}}}


@pytest.mark.parametrize("i", range(7))
def test_a_single_slow_last_token_on_either_repetition_cannot_be_averaged_away(i):
    controls = [_timings(), _timings()]
    slow, fast = _timings(), _timings()
    if i < 4:
        slow["p95"][(2, 3, 8, 9)[i]] = 11.
    elif i < 6:
        slow["mixed"]["first_ms"][i-4][-1] = 11.
    else:
        slow["mixed"]["stagger"]["first_ms"][-1] = 11.
    screen = {"wave": {"tail_advice": TAIL}}
    for trials in ([slow, fast], [fast, slow]):
        expected = math.log(1.1) * (0.5 if i < 2 else 1)
        assert tail_policy.penalty(screen, trials, controls) == pytest.approx(expected)
        assert tail_policy.penalty({}, trials, controls) == 0
        assert tail_policy.penalty(screen, controls, trials) == 0


def test_missing_or_unmatched_wave_never_counts_as_a_measurement():
    screen = {"wave": {"tail_advice": TAIL}}
    controls = [_timings(), _timings()]
    for group in (controls[:1], controls + [_timings()]):
        with pytest.raises(ValueError):
            tail_policy.penalty(screen, group, controls)
    for fault in ("remove", "split"):
        trials = deepcopy(controls)
        if fault == "split":
            trials[1]["mixed"]["stagger"]["split"] = 8
        else:
            trials[0]["mixed"]["first_ms"].pop()
        with pytest.raises(ValueError):
            tail_policy.penalty(screen, trials, controls)
