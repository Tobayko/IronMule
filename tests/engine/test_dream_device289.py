"""Falsify accidental holdout reuse, budget leakage and success-only scoring."""

from copy import deepcopy
from fractions import Fraction

import pytest

from lab.portable_gpu import dream_device289 as fit
from lab.portable_gpu import dream_device289_review as evaluate


def inputs():
    panels = []
    for i, n in enumerate(fit.d.LENGTHS):
        # Eight experts all handling every token, width 8 plus tail.
        widths = [0] * 8
        widths[-1] = 8 * (n // 8)
        if n % 8:
            widths[n % 8 - 1] = 8
        panels.append(
            {"n": n, "panel": i, "tiles": sum(widths), "widths": widths, "busy": 8}
        )
    records = {k: [(110, 100, 100)] * 11 for k in fit.keys(fit.TRAIN + fit.TEST)}
    return {"panels": panels}, records


def test_forecast_does_not_read_reserve_and_rejects_retrained_plan():
    spec, records = inputs()
    train = {k: v for k, v in records.items() if k[0] in fit.TRAIN}
    x = fit.freeze(spec, train)
    assert x["fit"][0]["policy"][0]["blind"] == list(fit.COLD[:2])
    with pytest.raises(ValueError):
        fit.freeze(spec, dict(train | {(8, "packed", "ABA"): [(10, 20, 20)] * 11}))
    with pytest.raises(ValueError):
        fit.fit(fit.geometry(spec), train, 4)
    other = deepcopy(records)
    for k in fit.keys(fit.TEST):
        other[k] = [(50, 100, 100)] * 11
    a = evaluate.score(x, spec, records)
    b = evaluate.score(x, spec, other)
    assert a["plan"] == b["plan"] and a["summary"] != b["summary"]
    assert a["summary"]["time"]["dream"]["conditional_first_ns"] is None
    assert b["summary"]["time"]["dream"]["found"] == "8"
    x["fit"][-1]["policy"][0]["blind"].reverse()
    with pytest.raises(ValueError, match="retrained"):
        evaluate.score(x, spec, records)


def test_late_arm_cannot_be_substituted_and_last_ns_is_inclusive():
    def case(cost, passed):
        return {"passed": passed, "cost": cost, "median_loss": -10, "loss": -5}

    group = {k: case(3, True) for k in fit.NAMES}
    group["expanded"] = case(fit.LIMIT - 2, False)
    plan = ["expanded", "packed"]
    timed = evaluate.trial(group, plan, fit.LIMIT)
    assert timed["attempts"] == 2 and timed["finished"] == 1
    assert timed["spent_ns"] == fit.LIMIT and timed["unfinished"] == "packed"
    assert not timed["found"] and timed["regret_ppm"] == 10
    group["expanded"]["cost"] -= 1
    exact = evaluate.trial(group, plan, fit.LIMIT)
    assert exact["first_ns"] == fit.LIMIT and exact["first_probe"] == 2
    group["expanded"]["cost"] = fit.LIMIT + 1
    blocked = evaluate.trial(group, plan, fit.LIMIT)
    assert not blocked["queried"] and blocked["first_arm_loss_ppm"] is None
    assert evaluate.trial(group, plan, None)["first_probe"] == 2


def test_continuous_rejections_change_the_plan_without_any_success():
    spec, records = inputs()
    train = {k: v for k, v in records.items() if k[0] in fit.TRAIN}
    x = fit.freeze(spec, train)
    assert not any(fit.measured(r)["passed"] for r in train.values())
    for k in train:
        if k[1] == "packed":
            train[k] = [(200, 100, 100)] * 11
    y = fit.freeze(spec, train)
    assert not any(fit.measured(r)["passed"] for r in train.values())
    assert x["fit"][0] == y["fit"][0]
    assert x["fit"][-1]["constant"] == "packed" and y["fit"][-1]["constant"] != "packed"
    assert all("packed" not in p["blind"] for p in y["fit"][-1]["policy"])
    assert not y["use_for_dispatch"]


def test_exact_uniform_probability_and_original_tail_veto():
    spec, records = inputs()
    train = {k: v for k, v in records.items() if k[0] in fit.TRAIN}
    x = fit.freeze(spec, train)
    for i in fit.TEST:
        for order in fit.d.ORDERS:
            records[i, "expanded", order] = [(50, 100, 100)] * 11
            records[i, "packed", order] = [(40, 100, 100)] * 11
        records[i, "packed", "BAA"][-1] = (101, 100, 200)
    grade = evaluate.score(x, spec, records)
    assert all(not case["outcomes"]["packed"]["passed"] for case in grade["cases"])
    for key in ("count", "time"):
        result = grade["summary"][key]
        assert Fraction(result["random"]["found"]) == 8 * Fraction(2, 5)
        assert Fraction(result["random"]["conditional_first_probe"]) == Fraction(3, 2)
        assert result["grid"]["found"] == "8" and result["fixed"]["found"] == "0"
    assert not grade["billing_comparison"] and not grade["qualified"]
