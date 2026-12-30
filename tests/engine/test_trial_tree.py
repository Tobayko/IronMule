"""Synthetic decision contracts. No deployment decision or performance labels."""

import pytest

from ironmule._experience_store import sha
from ironmule.trial_history import Conditions, History
from ironmule.trial_policy import Trial
from ironmule.trial_tree import Planner

GPU = sha(b"processor")
CODE = sha(b"experiment")


def item(i, cap=100):
    return Conditions(
        sha(f"sample{i}".encode()), sha(f"group{i}".encode()), (1.0, 0.2), cap
    )


A = Trial(-0.15, -0.21, False, 50)
B = Trial(0.06, -0.09, False, 50)
C = Trial(0.05, 0.01, True, 50)
WIN = Trial(0.6, 0.4, True, 50)


def bank(labels=(A, B, C)):
    rows = []
    for i, probe in enumerate(labels):
        for j in range(2):
            rows.append(
                (item(i * 2 + j), (*(WIN if a == i else A for a in range(3)), probe))
            )
    return History(GPU, CODE, tuple(rows))


def open_plan(history, **overrides):
    args = {
        "task": item(20),
        "hardware": GPU,
        "design": CODE,
        "attempts": 2,
        "allowance_ns": 100,
    }
    return Planner(history, **(args | overrides))


@pytest.mark.parametrize(("information", "second"), [(A, 1), (B, 2), (C, 3)])
def test_paid_rejection_can_narrow_the_next_choice_without_rewarding_the_failure(
    information, second
):
    h = bank()
    greedy = open_plan(h, lookahead=False)
    assert greedy.choose(remaining_ns=100, attempts_left=2)[0] in (1, 2, 3)
    p = open_plan(h)
    arm, forecast = p.choose(remaining_ns=100, attempts_left=2)
    assert arm == 4 and forecast["expected_gain"] == pytest.approx(0.05 / 3)
    assert forecast["score"] == pytest.approx(0.6)
    p.feedback(arm, information)
    got, details = p.choose(remaining_ns=50, attempts_left=1)
    assert got == second and details["horizon"] == 1
    assert details["score"] == details["expected_gain"]
    p.feedback(got, WIN)
    with pytest.raises(ValueError):
        p.choose(remaining_ns=1, attempts_left=1)


def test_missing_credit_missing_ack_and_replenishment_never_expose_new_actions():
    h = bank()
    p = open_plan(h)
    p.choose(remaining_ns=100, attempts_left=2)
    with pytest.raises(ValueError):
        p.choose(remaining_ns=100, attempts_left=2)
    with pytest.raises(ValueError):
        p.feedback(1, A)
    with pytest.raises(ValueError):
        p.feedback(4, Trial(0.5, 0.4, True, 101))
    p.feedback(4, A)
    with pytest.raises(ValueError):
        p.choose(remaining_ns=51, attempts_left=1)
    with pytest.raises(ValueError):
        p.choose(remaining_ns=50, attempts_left=2)
    action, _ = p.choose(remaining_ns=50, attempts_left=1)
    p.feedback(action, None)
    assert p.stop_reason == "timeout"
    with pytest.raises(ValueError):
        p.feedback(action, WIN)
    with pytest.raises(ValueError):
        p.choose(remaining_ns=0, attempts_left=0)


def test_stop_before_unaffordable_or_unsupported_search_and_reject_replayed_task():
    h = bank()
    for changed in (
        {"task": item(2)},
        {"hardware": CODE},
        {"design": GPU},
        {"attempts": 4},
        {"attempts": True},
        {"allowance_ns": 0},
        {"lookahead": 0},
    ):
        with pytest.raises(ValueError):
            open_plan(h, **changed)
    bad = History(GPU, CODE, tuple((item(i), (A, B)) for i in range(5)))
    for history, cap in ((bad, 100), (h, 49)):
        p = open_plan(history)
        assert p.choose(remaining_ns=cap, attempts_left=2) is None
        assert p.stop_reason == "no_supported_improvement"
        with pytest.raises(ValueError):
            p.choose(remaining_ns=cap, attempts_left=2)


def test_fractional_remote_costs_round_up_and_cannot_create_a_partial_trial():
    p = open_plan(bank(), task=item(99, 101))
    assert p.choose(remaining_ns=50, attempts_left=1) is None
    p = open_plan(bank(), task=item(99, 101))
    assert p.choose(remaining_ns=51, attempts_left=1)[0] in (1, 2, 3)
