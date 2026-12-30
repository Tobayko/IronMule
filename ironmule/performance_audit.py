"""Score signed predictions on both time orders and plan matched counterchecks.

A repeated HTTP regression is evidence for a symptom. Neither a large forecast
residual nor disagreement between orders establishes a cause or a limit.
"""

from __future__ import annotations

from collections import Counter
from statistics import fmean

from . import performance_learning as pl
from ._experience_store import encode, sha


def _check(rule):
    if not rule:
        raise ValueError("unverified forecast or outcome")


def _both(vec, mask):
    return [
        max(0.0, -max(vec[i], vec[i + pl.ORDER])) for i in range(pl.ORDER) if mask[i]
    ]


def _severity(vec, mask):
    costs = _both(vec, mask)
    keys = [i for i in range(pl.ORDER) if mask[i]]
    loss = max(costs)
    # Retain exact ties. An all-zero prediction abstains.
    return (
        dict(zip(keys, costs, strict=True)),
        loss,
        (
            [k for k, x in zip(keys, costs, strict=True) if x == loss]
            if loss > 0
            else []
        ),
    )


def score(projected, effect):
    """Compare the predicted worst repeated loss to the worst observed loss.

    Averaging over all tied choices avoids giving an uninformative model
    perfect localization credit. Abstention loses the whole avoidable margin.
    """
    _check(type(effect) is pl.Effect and type(projected) in (list, tuple))
    pred = tuple(projected)
    pl._vec(pred, pl.COUNT, 1)
    y = effect.gains
    keys = effect.tested
    _, _, chosen = _severity(pred, keys)
    costs, loss, worst = _severity(y, keys)
    loads = {k // pl.WIDTH for k in worst}
    indices = [
        i
        for i in range(pl.COUNT)
        if i % pl.ORDER // pl.WIDTH < 4 and i % pl.WIDTH in (0, 3, 4)
    ]
    _check(len(indices) == 24)
    return {
        "mae": pl._mae(pred, y),
        "direct_axes_mae": fmean(abs(pred[i] - y[i]) for i in indices),
        "positive_bias": fmean(pl._diff(pred, y)),
        "tested_mae": fmean(
            abs(a - b) for a, b, m in zip(pred, y, keys, strict=True) if m
        ),
        "repeated_loss": loss,
        "predicted": chosen,
        "actual": worst,
        "regret": loss - (fmean(costs[k] for k in chosen) if chosen else 0.0),
        "match": None
        if not worst
        else fmean(k in worst for k in chosen)
        if chosen
        else 0.0,
        "load_match": None
        if not worst
        else fmean(k // pl.WIDTH in loads for k in chosen)
        if chosen
        else 0.0,
        "abstained": not chosen,
    }


def diagnose(forecast, effect, axes):
    _check(
        type(effect) is pl.Effect
        and type(forecast) is dict
        and forecast["model"] == pl.VERSION
        and forecast["source"] == effect.signal.source
        and forecast["features"] == sha(encode(effect.signal.wire()))
        and forecast["permission"] is False
        and type(axes) is tuple
        and len(axes) == len(set(axes)) == pl.COUNT
    )
    projected = forecast["projected"]
    results = score(projected, effect)
    residual = pl._diff(effect.gains, projected)
    keys = effect.tested
    groups = Counter()
    for i in range(pl.ORDER):
        j = i + pl.ORDER
        a, b = effect.gains[i], effect.gains[j]
        if not keys[i]:
            groups["ungated"] += 1
        if a * b < 0:
            groups["order_reversal"] += 1
        if max(a, b) < 0:
            groups["repeated_loss"] += 1
        if min(a, b) > 0:
            groups["repeated_gain"] += 1
        if all(abs(residual[k]) <= effect.spread[k] for k in (i, j)):
            groups["inside_control_span"] += 1
    # A conditional experiment proposal for a human or bounded planner, never
    # authorization to repeat an unfavorable measurement.
    worst = results["actual"]
    extreme = max(range(len(residual)), key=lambda i: abs(residual[i]))
    if groups["order_reversal"] and not worst:
        check = "attribute_queue_and_clock_drift"
    elif worst and all(
        abs(effect.gains[i]) <= effect.spread[i]
        and abs(effect.gains[i + pl.ORDER]) <= effect.spread[i + pl.ORDER]
        for i in worst
    ):
        check = "obtain_independent_variability_control"
    elif worst:
        check = "remove_one_change_match_load_and_parent"
    elif effect.passed:
        check = "isolate_beneficial_change_on_holdout"
    else:
        check = "inspect_gate_and_execution_evidence"
    chance = forecast["pass_probability"]
    _check(type(chance) in (int, float) and 0 <= chance <= 1)
    return {
        "forecast": sha(encode(forecast)),
        "trial": effect.trial,
        "residual": list(residual),
        "gain": results,
        "brier": (chance - int(effect.passed)) ** 2,
        "direction": dict(groups),
        "largest_error": {
            "axis": axes[extreme],
            "delta": residual[extreme],
            "control_span": effect.spread[extreme],
        },
        "positive_axes": [axes[k] for k, v in enumerate(effect.gains) if v > 0],
        "negative_axes": [axes[k] for k, v in enumerate(effect.gains) if v < 0],
        "evidence": "observation",
        "cause": None,
        "next_check": check,
        "permission": False,
    }
