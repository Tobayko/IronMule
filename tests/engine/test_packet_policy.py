"""Private search and replay. Timings in this file are synthetic and never grant a promotion."""
from collections import Counter
from copy import deepcopy

import pytest
from test_dual_policy import _start
from test_load_search import _measurement
from test_odd_policy import _profile, _search
from test_tail_binding import TAIL, binding  # noqa: F401
from test_wave_policy import BINARY

from ironmule import arrival_policy, evolution, mixed_policy, tail_policy, wave_policy
from ironmule._experience_store import encode

ADVICE = {"source": "9"*64, "failed": 12, "attempts": 3, "pairs": 2, "packets": 1, "split": 7}


def _scope():
    parent, history = _profile()
    del parent["runtime"]["odd_dispatch"]
    parent["runtime"].update(packet_dispatch=wave_policy.PACKET, packet_advice=deepcopy(ADVICE))
    return parent, history


def test_new_measurement_identity_is_explicit_and_cohort_exclusive(binding, monkeypatch):  # noqa: F811
    monkeypatch.setenv("IRONMULE_TAIL_ADVICE", encode(TAIL).decode())
    monkeypatch.setenv("IRONMULE_PACKET_ADVICE", encode(ADVICE).decode())
    with pytest.raises(ValueError):
        binding(None)
    monkeypatch.setenv("IRONMULE_EARLY_DISPATCH", wave_policy.EARLY)
    with pytest.raises(ValueError, match="pinned study"):
        binding(None)
    base, _ = _scope()
    plan = {"layout": {"dual": True, "short_bits": [0, 1, 3]}, "burst": 1, "stripe": 0,
            "stripe_map": [8, 16, 32], "gather": 0, "gather_map": [0] * 8, "triple": 0}
    assert arrival_policy.packet_dispatch(base, plan)
    for inactive in (None, dict(plan, burst=0), dict(plan, gather=2, gather_map=[2]+[0]*7)):
        assert not arrival_policy.packet_dispatch(base, inactive)
    for key in ("odd_triple", "cohort", "join", "lead", "short", "triple"):
        with pytest.raises(ValueError):
            arrival_policy.packet_dispatch(base, dict(plan, **{key: 1}))
    monkeypatch.setenv("IRONMULE_ODD_DISPATCH", wave_policy.ODD)
    with pytest.raises(ValueError):
        binding(None)
    monkeypatch.delenv("IRONMULE_ODD_DISPATCH")
    for value in ("{}", "null", encode(ADVICE).decode().ljust(513),
                  '{"failed":12,' + encode(ADVICE).decode()[1:]):
        monkeypatch.setenv("IRONMULE_PACKET_ADVICE", value)
        with pytest.raises(ValueError):
            binding(None)
    for key in ("packet_dispatch", "packet_advice", "early_dispatch", "tail_advice",
                "partial_dispatch", "stagger_feedback", "load_advice", "load_dispatch", "parity_dispatch"):
        broken = deepcopy(base)
        del broken["runtime"][key]
        with pytest.raises(ValueError):
            arrival_policy.packet_dispatch(broken, plan)


@pytest.mark.parametrize("bad", [
    {"source": 1}, {"source": "bad"}, {"split": 6}, {"split": 7.}, {"pairs": 1}, {"pairs": 7},
    {"packets": True}, {"packets": 7}, {"packets": 0}, {"failed": 8}, {"failed": 12.},
    {"attempts": 2}, {"activate": True},
])
def test_malformed_suggestions_do_not_start_search(bad):
    scope, history = _scope()
    scope["runtime"]["packet_advice"].update(bad)
    with pytest.raises(ValueError):
        _start(scope, history)


def test_reused_receipts_and_unrecognized_versions_cannot_supply_history():
    parent, history = _scope()
    for key in ("tail_advice", "stagger_feedback", "partial_advice"):
        broken = deepcopy(parent)
        broken["runtime"]["packet_advice"]["source"] = broken["runtime"][key]["source"]
        with pytest.raises(ValueError):
            _start(broken, history)
    for update in ({"odd_dispatch": wave_policy.ODD}, {"packet_dispatch": "other"},
                   {"odd_diagnosis": wave_policy.ODD_DIAGNOSIS}):
        broken = deepcopy(parent)
        broken["runtime"].update(update)
        with pytest.raises(ValueError):
            _start(broken, history)


def _cost(two=10., four=150.):
    return {"decode": [two, two], "p95": [75., 75., four, four]}


@pytest.mark.parametrize("column", [0, 1])
def test_choose_only_one_column_and_never_let_an_average_hide_a_regression(column):
    plan = {"stripe_map": [8, 16, 32]}
    refs = [_cost(), _cost()]
    base = [_cost(), _cost(11., 150.) if not column else _cost(10., 165.)]
    mapping = tail_policy.countermap(plan, base, refs, [])
    assert mapping == ([0, 16, 32] if not column else [8, 0, 32])
    assert plan["stripe_map"] == [8, 16, 32]
    assert tail_policy.countermap(plan, base, refs, [mapping])[1-column] == 0
    assert tail_policy.countermap(plan, base, refs, [[0, 16, 32], [8, 0, 32]]) is None
    assert tail_policy.protects_narrow(plan["stripe_map"], mapping, refs, base)
    for failed in (base, [_cost(5., 100.), _cost(12., 120.)], [_cost(5., 120.), _cost(7., 166.)]):
        assert not tail_policy.protects_narrow(plan["stripe_map"], mapping, failed, base)
    assert not tail_policy.protects_narrow(plan["stripe_map"], [0, 0, 32], refs, base)


def test_search_reclaims_the_odd_probes_without_removing_controls_or_no_burst_repeats():
    scope, history = _scope()
    screen = _start(scope, history)
    seen = Counter()
    while (plan := evolution.next_plan(screen)) is not None:
        assert len(screen["rows"]) < 30 and "odd_triple" not in plan
        key = encode(plan)
        binary = scope["binary"] if plan == screen["baseline"] else BINARY
        sample = _measurement(plan, binary, None, seen[key])
        extra = {"digest": "3"*64, "split": 7, "first_ms": [90.]*16, "elapsed": 220.,
                 "pairs": 5, "short_calls": 429 if "layout" in plan else 0}
        if "bins" in plan:
            extra.update(moves=1)
        sample["mixed"]["stagger"] = extra
        screen["rows"].append({"plan": plan, "sample": sample})
        seen[key] += 1
    assert set(seen.values()) == {2} and len(seen) == 15
    win = evolution.winner(screen)
    evolution.validate_screen(screen, win, scope, history=history)
    assert seen[encode(screen["baseline"])] == 2
    for packed in (0, 1):
        plans = [p for p in (r["plan"] for r in screen["rows"]) if p["packed"] == packed and "layout" in p]
        assert sum(not p["burst"] for p in plans) == 2
        assert sum(p["burst"] and 0 in p["stripe_map"] for p in plans) == 2
    screen["wave"]["packet_advice"] = dict(ADVICE, packets=2)
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, win, scope, history=history)


def test_only_diagnosed_odd_screens_may_carry_failure_details():
    parent, history, screen, winner = _search("greedy")
    parent["runtime"]["odd_diagnosis"] = wave_policy.ODD_DIAGNOSIS
    screen = dict(_start(parent, history), rows=screen["rows"])
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, winner, parent, history=history)
    diagnosis = {"reason": "tokens", "length": 55, "width": 3}
    for row in screen["rows"]:
        panel = row["sample"]["mixed"]
        if "odd_triple" in row["plan"]:
            panel["diagnosis"] = None if panel["greedy"] else diagnosis
    evolution.validate_screen(screen, winner, parent, history=history)
    assert "odd_triple" not in winner
    failed = next(row["sample"] for row in screen["rows"] if not row["sample"]["mixed"]["greedy"])
    for bad in (None, dict(diagnosis, reason="untrusted"), dict(diagnosis, tokens=[1]),
                dict(diagnosis, length=55.), dict(diagnosis, width=True), dict(diagnosis, width=8)):
        failed["mixed"]["diagnosis"] = bad
        with pytest.raises(ValueError):
            mixed_policy.check(failed, "odd")
