"""Position checks inside a four-call run of the identical control operation."""

from fractions import Fraction as F
from itertools import pairwise
from math import prod
from statistics import median

from . import dream_drift217 as drift
from .dream_match import need


def weights(t):
    """The third divided difference, scaled to unit positive and negative mass."""
    need(
        len(t) == 4
        and all(type(v) is int for v in t)
        and all(x < y for x, y in pairwise(t)),
        "invalid coordinates",
    )
    values = [F(1, prod(x - y for y in t if x != y)) for x in t]
    total = sum(x for x in values if x > 0)
    w = [x / total for x in values]
    need(
        all(sum(x * t[i] ** j for i, x in enumerate(w)) == 0 for j in (0, 1, 2))
        and w[0] < 0 < w[1]
        and w[2] < 0 < w[3],
        "unbalanced weights",
    )
    return w


def sign(interval):
    lo, hi = interval
    return 1 if lo > 0 else -1 if hi < 0 else 0


def contrast(xs, w):
    need(
        len(xs) == len(w) == 4 and all(len(x) == 2 and 0 <= x[0] <= x[1] for x in xs),
        "contrast bounds",
    )
    return [
        sum(c * x[side if c >= 0 else 1 - side] for c, x in zip(w, xs, strict=True))
        for side in (0, 1)
    ]


def pattern(xs, starts):
    ordinal = contrast(xs, weights([0, 1, 2, 3]))
    timed = contrast(xs, weights(starts))
    direction = [sign([b[0] - a[1], b[1] - a[0]]) for a, b in pairwise(xs)]
    same = sign(ordinal)
    alternates = bool(same and sign(timed) == same and direction == [same, -same, same])
    return {
        "signs": direction,
        "ordinal": list(map(str, ordinal)),
        "elapsed": list(map(str, timed)),
        "alternation": same if alternates else 0,
    }


def control(block):
    rows = block["rows"]
    idx = 0 if block["order"] == 0 else 2
    group = rows[idx : idx + 2] + rows[4:]
    need(
        len(rows) == 6 and len(group) == 4 and all(t["mode"] == "A" for t in group),
        "missing control",
    )
    x = [t["outer"] for t in group]
    movement = [b - a for a, b in pairwise(x)]
    result = {k: block[k] for k in ("case", "slot", "n", "arm", "order")}
    result.update(
        outer=x,
        steps=movement,
        first_to_last_score_ns=x[3] - x[1],
        score_drift=str(F(2 * (x[3] - x[1]), x[3] + x[1])),
        warm_changes=[str(F(2 * (x[i + 1] - x[i]), x[i] + x[i + 1])) for i in (0, 2)],
    )
    if block["order"] == 1:
        starts = [t["begin"] for t in group]
        wave = pattern([(v, v) for v in x], starts)
        lanes = [
            pattern([t["cpu"][j] for t in group], [t["windows"][j][0] for t in group])
            for j in (0, 1)
        ]
        signs = [v["alternation"] for v in [wave, *lanes]]
        result.update(
            outer_pattern=wave,
            lane_patterns=lanes,
            consistent=signs[0] if len(set(signs)) == 1 else 0,
        )
    return result


def detail(rows):
    need(len(rows) > 0, "no controls")
    continuous = [r for r in rows if r["order"]]
    separated = [r for r in rows if not r["order"]]
    need(len(separated) == len(continuous), "unpaired orders")

    def describe(q):
        shifts = [abs(F(t["score_drift"])) for t in q]
        warm = [F(v) for t in q for v in t["warm_changes"]]
        return {
            "count": len(q),
            "median_abs_drift": float(median(shifts)),
            "median_abs_adjacent": float(median(map(abs, warm))),
            "later_slower": sum(x > 0 for x in warm),
            "median_adjacent": float(median(warm)),
        }

    return {
        "serial": describe(continuous),
        "intervening": describe(separated),
        "outer_plus": sum(r["outer_pattern"]["alternation"] == 1 for r in continuous),
        "outer_minus": sum(r["outer_pattern"]["alternation"] == -1 for r in continuous),
        "both_plus": sum(r["consistent"] == 1 for r in continuous),
        "both_minus": sum(r["consistent"] == -1 for r in continuous),
    }


def diagnose(groups):
    need(set(groups) == set(drift.STAGES), "missing stage")
    controls = {s: [control(b) for b in rows] for s, rows in groups.items()}
    primary = [r for k in drift.study.PHASES for r in controls[k]]
    held = controls["right"] + controls["blind"]
    return {
        "probes": controls,
        "summary": detail(primary),
        "phase": {s: detail(rows) for s, rows in controls.items()},
        "held_shape": {
            str(n): detail([t for t in held if t["n"] == n]) for n in (110, 52, 298)
        },
        "by_slot_context": {
            a + str(slot): detail(
                [r for r in held if r["arm"] == a and r["slot"] == slot]
            )
            for a in ("B", "P")
            for slot in (0, 1)
        },
        "correction_ns": 0,
        "causal": False,
    }
