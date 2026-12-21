"""Synthetic direct search and replay. No timing here qualifies a serving strategy."""
from collections import Counter
from copy import deepcopy

import pytest
from test_dual_policy import _start
from test_load_search import _measurement, _scope
from test_partial_search import HISTORY
from test_stagger_retry import ADVICE, FAILURES
from test_tail_search import TAIL
from test_wave_policy import BINARY

from ironmule import (
    arrival_policy,
    evolution,
    layout_policy,
    mixed_policy,
    ttft_policy,
    wave_policy,
)
from ironmule._experience_store import encode


def _profile():
    champion, history = _scope()
    champion["runtime"].update(load_advice=deepcopy(ADVICE), stagger_dispatch=wave_policy.STAGGER_RETRY,
                               stagger_prefix=7, stagger_feedback=deepcopy(FAILURES),
                               partial_dispatch=arrival_policy.PARTIAL, partial_advice=deepcopy(HISTORY),
                               tail_dispatch=wave_policy.TAIL, tail_advice=deepcopy(TAIL),
                               early_dispatch=wave_policy.EARLY, odd_dispatch=wave_policy.ODD)
    return champion, history


def _search(fault=None):
    champion, history = _profile()
    screen = _start(champion, history)
    seen = Counter()
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 30
        key = encode(plan)
        binary = champion["binary"] if plan == screen["baseline"] else BINARY
        sample = _measurement(plan, binary, None, seen[key])
        panel = sample["mixed"]
        trial = {"digest": "3" * 64, "split": 7, "first_ms": [90.] * 16, "elapsed": 220.,
                 "pairs": 5, "short_calls": 429 if "layout" in plan else 0}
        if "bins" in plan:
            trial["moves"] = 1
        if "odd_triple" in plan:
            sample["pairs"] = 40
            sample["execution"]["short_calls"][-2:] = [312, 320]
            sample["execution"]["calls"][-2:] = [0, 0]
            sample["decode"][:8] = [6.] * 8
            panel.update(odd_triples=[0, 1], triples=2, short_calls=[429, 400],
                         first_ms=[[20.] * 16, [25.] * 16], elapsed=[100., 110.])
            trial.update(odd_triples=1, pairs=4, short_calls=351, first_ms=[10.] * 16, elapsed=80.)
            if not plan["burst"]:
                trial.update(first_ms=[8.] * 16, elapsed=75.)
            if seen[key]:
                if fault == "split":
                    panel["split_digests"][1] = "5" * 64
                if fault == "output":
                    trial["digest"] = "9" * 64
                if fault == "greedy":
                    panel["greedy"] = False
                if fault == "throughput":
                    sample["decode"][:8] = [9.] * 8
                if fault == "tail":
                    trial["first_ms"][-1] = trial["elapsed"] = 950.
        panel["stagger"] = trial
        screen["rows"].append({"plan": plan, "sample": sample})
        seen[key] += 1
    assert set(seen.values()) == {2}
    winner = evolution.winner(screen)
    evolution.validate_screen(screen, winner, champion, history=history)
    return champion, history, screen, winner


@pytest.fixture(scope="module")
def experiment():
    return _search()


def test_odd_only_replaces_the_optional_map_and_repeats_each_packing_mode(experiment):
    parent, _, screen, win = experiment
    assert win["odd_triple"] == 1 and win["burst"] == 0 and wave_policy.odd_enabled(parent, win)
    assert screen["wave"]["odd"] == "odd-triple-v1" and screen["wave"]["tail_advice"] == TAIL
    rows = screen["rows"]
    assert len(rows) == 30 and rows[0]["plan"] == rows[13]["plan"] == screen["baseline"]
    for packed in (0, 1):
        plans = [p for p in (r["plan"] for r in rows) if p["packed"] == packed and "layout" in p]
        assert all(p["stripe_map"] != [8, 0, 32] for p in plans)
        assert sum("bins" in p for p in plans) == 2
        assert sum(not p["burst"] for p in plans) == 2
        odd = [p for p in plans if "odd_triple" in p]
        assert sorted(p["burst"] for p in odd) == [0, 0, 1, 1]
        for plan in odd:
            anchor = {k: v for k, v in plan.items() if k != "odd_triple"}
            assert plans.count(dict(anchor, burst=1)) == 2
            assert ttft_policy._key(plan) != ttft_policy._key(anchor)


@pytest.mark.parametrize("fault", ["split", "output", "greedy", "throughput", "tail"])
def test_wrong_or_slow_second_repetition_cannot_nominate_odd_dispatch(fault):
    assert "odd_triple" not in _search(fault)[-1]


def test_earlier_profile_never_enables_odd_and_changed_receipts_do_not_replay(experiment):
    parent, history, screen, winner = experiment
    old = deepcopy(parent)
    old["runtime"].pop("odd_dispatch")
    assert "odd" not in _start(old, history)["wave"]
    with pytest.raises(ValueError):
        wave_policy.odd_enabled(old, winner)
    for name in ("early_dispatch", "tail_advice", "partial_dispatch", "stagger_feedback"):
        broken = deepcopy(parent)
        broken["runtime"].pop(name)
        with pytest.raises(ValueError):
            _start(broken, history)
    for change in ({"odd_dispatch": True}, {"stagger_prefix": 8}, {"odd_advice": {}}):
        broken = deepcopy(parent)
        broken["runtime"].update(change)
        with pytest.raises(ValueError):
            _start(broken, history)
    for kind in ("missing", "plan", "receipt", "split", "policy"):
        altered = deepcopy(screen)
        row = next(r for r in altered["rows"] if "odd_triple" in r["plan"])
        if kind == "missing":
            altered["rows"].pop()
        if kind == "plan":
            row["plan"].pop("odd_triple")
        if kind == "receipt":
            row["sample"]["mixed"]["odd_triples"] = [0, True]
        if kind == "split":
            row["sample"]["mixed"]["stagger"]["split"] = 8
        if kind == "policy":
            altered["wave"].pop("odd")
        with pytest.raises(ValueError):
            evolution.validate_screen(altered, winner, parent, history=history)


def test_counter_and_layout_evidence_is_exact_and_bound_to_the_assigned_plan(experiment):
    _, _, screen, plan = experiment
    original = next(row["sample"] for row in screen["rows"] if row["plan"] == plan)
    mixed_policy.check(original, cap="odd")
    for cap in (2, 3, 4, True, 2., "odd_triple"):
        with pytest.raises(ValueError):
            mixed_policy.check(original, cap=cap)
    for change in ({"odd_triple": True}, {"odd_triple": 0}, {"odd_triple": 1.}, {"typo": 1},
                   {"short": 3}, {"lead": 1}, {"bins": 1}, {"join": 1}, {"cohort": 7}, {"triple": 1}):
        with pytest.raises(ValueError):
            ttft_policy.check_dispatch(original, {**plan, **change})
    anchor = {k: v for k, v in plan.items() if k != "odd_triple"}
    with pytest.raises(ValueError):
        ttft_policy.check_dispatch(original, anchor)
    with pytest.raises(ValueError):
        ttft_policy.check_dispatch(screen["rows"][0]["sample"], plan)
    for path, replacement in (
        (("pairs",), 42), (("triples",), 2), (("mixed", "triples"), 0), (("mixed", "quads"), 1),
        (("mixed", "odd_triples"), [1, 0]), (("mixed", "odd_triples"), [0, 0]),
        (("mixed", "odd_triples"), [False, 1]), (("mixed", "extra"), 1),
        (("mixed", "stagger", "odd_triples"), 0), (("mixed", "stagger", "odd_triples"), True),
        (("mixed", "stagger", "extra"), 1), (("mixed", "stagger", "pairs"), 5),
        (("mixed", "stagger", "short_calls"), 350), (("mixed", "stagger", "short_calls"), 361),
        (("mixed", "short_calls", 0), 428), (("mixed", "short_calls", 1), 401),
        (("execution", "short_calls", 8), 311), (("execution", "short_calls", 9), 321),
        (("execution", "short_calls", 7), 1), (("execution", "calls", 6), 311),
    ):
        changed = deepcopy(original)
        section = changed
        for key in path[:-1]:
            section = section[key]
        section[path[-1]] = replacement
        with pytest.raises(ValueError):
            layout_policy.execution(changed, plan, BINARY)
