"""Closed policy probes, never timings or evidence of hardware transfer."""

from dataclasses import replace
from fractions import Fraction

import pytest

from ironmule import trial_transfer as trials


def _cases(side, first):
    return tuple(
        trials.Case(
            f"s{side}arm{i}",
            format(8 * side + i, "064x"),
            (i // 4, i % 4),
            (1, side, int(i % 2 == 0), int(i < 4), int(i % 4 == 0)),
            (100, 200),
            (90, 160) if i == first else (102 + i, 211),
            i == first,
            10 + i,
        )
        for i in range(8)
    )


def test_exact_random_search_is_charged_as_one_three_attempt_search():
    scores = trials.compare(_cases(0, 0), _cases(1, 7))
    assert scores["distinct_experiments"] == 3 and scores["budget_ns"] == 50
    for fold in scores["folds"]:
        baseline = fold["scores"]["random"]
        assert baseline["traces"] == 336 and baseline["hit_fraction"] == 3 / 8
        assert baseline["attempts"] == 1 + 7 / 8 + 6 / 8
        assert fold["scores"]["fixed"]["attempts"] == 1
        for row in fold["scores"].values():
            assert 0 < row["charged_ns"] <= scores["budget_ns"]
            assert row["attempts"] <= 3
    # In the withheld second layout, index 7 is the only success.
    # Initial draw and each subsequent draw after misses.
    marginal = Fraction(sum(range(10, 18)), 8)
    # Any later draw conditional on no earlier success: P(hit now)
    # times its charge, plus remaining failures at their mean cost.
    assert scores["folds"][0]["scores"]["random"]["charged_ns"] == float(
        marginal + Fraction(17 + 6 * 13, 8) + Fraction(17 + 5 * 13, 8)
    )


def test_forecast_does_not_read_held_out_outcomes_or_order_by_known_cost():
    bank = _cases(0, 5)
    menu = _cases(1, 1)
    first = trials.compare(bank, menu)["folds"][0]
    # Move the best outcome and even change the benchmark-wide cap.
    # Only the scoring step may see these charges.
    alternative = tuple(
        replace(x, worker_ns=menu[7 - i].worker_ns * 10**6)
        for i, x in enumerate(_cases(1, 7))
    )
    second = trials.compare(bank, alternative)["folds"][0]
    for n in ("0", "4", "8"):
        a = first["forecasts"][n]
        b = second["forecasts"][n]
        assert a["model"] == b["model"]
        assert [x["forecast"] for x in a["items"]] == [
            x["forecast"] for x in b["items"]
        ]
    for strategy in ("fixed", "cold", "grid", "local", "partial", "full"):
        assert (
            first["scores"][strategy]["only_order"][0]
            == second["scores"][strategy]["only_order"][0]
        )


def test_empty_hit_set_never_converts_to_a_fast_hit_or_released_policy():
    value = trials.compare(_cases(0, -1), _cases(1, -1))
    assert not value["within_compiler_advantage"] and not value["policy_promoted"]
    assert value["time_to_service_gain"] is None and value["new_hardware"] is None
    for fold in value["folds"]:
        for row in fold["scores"].values():
            assert (
                row["worker_ns_per_hit"] is None
                and row["first_hit_ns_given_hit"] is None
            )
            assert (
                not row["hit_fraction"]
                and row["attempts"] == row["unsuccessful_attempts"]
            )


def test_disjoint_program_bodies_equal_order_and_legitimate_positive_targets():
    a, b = _cases(0, 0), _cases(1, 0)
    for altered in (
        b[:7],
        b[::-1],
        (replace(b[0], program=a[4].program), *b[1:]),
        (replace(b[0], arm=a[1].arm), *b[1:]),
    ):
        with pytest.raises(ValueError):
            trials.compare(a, altered)
    for bad in (
        {"observed": (99, 200)},
        {"observed": (100, 195)},
        {"worker_ns": True},
        {"features": (1, float("nan"))},
        {"clear": 1},
    ):
        with pytest.raises(ValueError):
            replace(b[0], **bad)
