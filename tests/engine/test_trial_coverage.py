"""Policy invariants. Data below are invented solely to test control flow."""

import pytest

from ironmule._experience_store import sha
from ironmule.trial_coverage import Coverage, _result
from ironmule.trial_history import Conditions, History
from ironmule.trial_policy import Trial


def h(s):
    return sha(str(s).encode())


def task(i):
    return Conditions(h(("sample", i)), h(("width", i // 2)), (1.0, 0.0), 100)


def row(i):
    # One group has a spectacular improvement. A smaller saving repeats
    # everywhere. A third arm has a positive median but a failed control.
    return (
        Trial(0.9 if i < 2 else -0.02, 0.8 if i < 2 else -0.1, i < 2, 60),
        Trial(0.14, 0.08, True, 40),
        Trial(0.93, -0.01, False, 30),
    )


def open_policy(*, n=6, budget=100, attempts=1, query=10, hardware=None):
    data = History(h("cpu"), h("source"), tuple((task(i), row(i)) for i in range(n)))
    return Coverage(
        data,
        task(query),
        hardware=hardware or h("cpu"),
        design=h("source"),
        allowance_ns=budget,
        attempts=attempts,
    )


def test_one_favorable_group_cannot_control_the_only_paid_choice():
    policy = open_policy()
    arm, info = policy.choose(remaining_ns=100, attempts_left=1)
    assert arm == 2 and info["score"] == pytest.approx(0.14)
    assert info["groups"] == 3 and info["first_gain"] == pytest.approx(0.14)
    assert info["plan"] == [2]
    with pytest.raises(ValueError):
        policy.choose(remaining_ns=100, attempts_left=1)
    with pytest.raises(ValueError):
        policy.feedback(1, row(0)[0])
    policy.feedback(2, row(0)[1])
    assert policy.stop_reason == "budget"
    for extra in ({"query": 1}, {"hardware": h("another")}, {"n": 2}, {"attempts": 4}):
        with pytest.raises(ValueError):
            open_policy(**extra)


def test_paid_responses_are_required_and_unaffordable_trials_cannot_win():
    x = open_policy(attempts=3, budget=140)
    decision, info = x.choose(remaining_ns=140, attempts_left=3)
    assert sorted(info["plan"]) == [1, 2, 3]
    assert info["score"] > 0 and info["score"] < info["mean_portfolio_gain"]
    x.feedback(decision, None)
    assert x.stop_reason == "timeout"
    with pytest.raises(ValueError):
        x.choose(remaining_ns=140, attempts_left=2)
    y = open_policy(attempts=2, budget=39)
    assert y.choose(remaining_ns=39, attempts_left=2) is None
    assert y.stop_reason == "no_supported_improvement"
    values = tuple((item, item.elapsed) for item in row(0))
    assert _result(values, (1, 2), 59, 0) == (0, None, 59)
    assert _result(values, (2, 1), 59, 0) == (0.14, 40, 59)
    assert _result(values, (2, 1), 100, 0.9) == (0, None, 100)


def test_numerical_rejection_replans_only_within_this_task():
    x = open_policy(budget=140, attempts=3)
    before = x._data.dump()
    seen = set()
    cost = 140
    for attempts in (3, 2, 1):
        choice = x.choose(remaining_ns=cost, attempts_left=attempts)
        if choice is None:
            break
        a, info = choice
        assert seen.isdisjoint(info["plan"]) and a not in seen
        label = Trial(0.12, -0.1, False, 35)
        x.feedback(a, label)
        cost -= label.elapsed
        seen.add(a)
    assert x._data.dump() == before and seen == {1, 2}
    assert x.stop_reason == "no_supported_improvement"
