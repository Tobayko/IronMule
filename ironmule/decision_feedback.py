"""Audit selection mistakes on held-out, fully observed bounded rewards."""

from math import isfinite
from statistics import fmean


def _check(condition):
    if not condition:
        raise ValueError("unmatched decision feedback")


def _row(values):
    _check(type(values) in (tuple, list) and len(values) >= 2)
    _check(all(type(x) in (int, float) and 0 <= x <= 1 and isfinite(x) for x in values))
    return max(range(len(values)), key=values.__getitem__)


def inspect(observed, predicted, baseline):
    """Explain a choice against the measured winner and one frozen alternative.

    Report the exact pairwise forecast errors. Lower mean error over all actions
    does not imply a better ordering of the top two. Ties use the first action.
    """
    winner, chosen, reference = map(_row, (observed, predicted, baseline))
    _check(len(predicted) == len(observed) == len(baseline))
    regret = observed[winner] - observed[chosen]
    margin = predicted[chosen] - predicted[winner]
    bias = predicted[chosen] - observed[chosen]
    missed = observed[winner] - predicted[winner]
    _check(abs((margin + regret) - (bias + missed)) < 1e-12)
    return {
        "selected": chosen,
        "reference": reference,
        "winner": winner,
        "regret": regret,
        "forecast_margin": margin,
        "chosen_bias": bias,
        "winner_underestimate": missed,
        "decision_gain": observed[chosen] - observed[reference],
        "forecast_gain": fmean(
            abs(r - y) - abs(p - y)
            for y, p, r in zip(observed, predicted, baseline, strict=True)
        ),
        "failure": None if regret == 0 else "tie_break" if margin == 0 else "misranked",
    }


def audit(cases):
    """Treat correlated observations as a group when comparing policies.

    Cases supply (group, unique observation key, rewards, forecasts, reference).
    This diagnosis cannot choose a replacement on the held data.
    """
    groups = {}
    rows = []
    seen = set()
    for group, key, values, predicted, reference in cases:
        _check(
            type(group) is str
            and group
            and type(key) is str
            and key
            and key not in seen
        )
        seen.add(key)
        row = inspect(values, predicted, reference)
        groups.setdefault(group, []).append(row)
        rows.append({"group": group, "key": key, **row})
    _check(len(groups) >= 2)

    def gain(field):
        return fmean(fmean(row[field] for row in g) for g in groups.values())

    prediction = gain("forecast_gain")
    decision = gain("decision_gain")
    divergence = prediction > 0 and decision < 0
    return {
        "rows": rows,
        "groups": len(groups),
        "prediction_gain": prediction,
        "decision_gain": decision,
        "opposite_effects": divergence,
        "rank_change": False,
        "adopt": False,
        "next": "compare_training_regret_to_forecast_loss"
        if divergence
        else "require_fresh_validation",
    }
