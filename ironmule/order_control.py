"""Finite counterexperiment for an ordering ambiguity. Offline diagnostics only."""

from math import isfinite
from statistics import median


def _need(ok):
    if not ok:
        raise ValueError("unmatched order experiment")


def moments(seq):
    """Difference of raw position moments, arm B minus arm A."""
    _need(type(seq) is str and set(seq) == {"A", "B"})
    return [
        sum((1 if x == "B" else -1) * i**degree for i, x in enumerate(seq))
        for degree in range(3)
    ]


def design():
    """Equalize positions through degree two. A second panel probes placebo drift."""
    seq = "ABBABAAB"
    _need(moments(seq) == [0, 0, 0])
    return {
        "labels": seq,
        "panels": ["A" * 8, seq],
        "max_probes": 16,
        "placebo": True,
        "one_factor_only": True,
        "adopt": False,
        "launch_authorized": False,
    }


def check(placebo, paired):
    """Use all 16 observations once. Never infer a live pass from this contrast.

    Each entry gives the first-token and completion clock for the same
    matched wave. Identity and dispatch must be checked by the caller.
    """
    plan = design()
    for table in (placebo, paired):
        _need(type(table) in (tuple, list) and len(table) == 8)
        for v in table:
            _need(
                type(v) in (tuple, list)
                and len(v) == 2
                and all(
                    type(x) in (float, int) and isfinite(x) and 0 < x < 120000
                    for x in v
                )
                and v[0] <= v[1]
            )

    def gaps(values, k):
        return [
            (values[i][k] - values[i + 1][k]) * (1 if plan["labels"][i] == "B" else -1)
            for i in range(0, 8, 2)
        ]

    def audit(k):
        null = gaps(placebo, k)
        effect = gaps(paired, k)
        control = [
            v[k]
            for label, v in zip(plan["labels"], paired, strict=True)
            if label == "A"
        ]
        trial = [
            v[k]
            for label, v in zip(plan["labels"], paired, strict=True)
            if label == "B"
        ]
        bound = max(map(abs, null))
        return {
            "placebo_span": bound,
            "paired_median": median(effect),
            "paired_deltas": effect,
            "separated": max(trial) < min(control) and max(effect) < -bound,
        }

    checks = [audit(0), audit(1)]
    return {
        "clocks": checks,
        "unresolved": not all(c["separated"] for c in checks),
        "causal_proof": False,
        "adopt": False,
        "launch_authorized": False,
    }


def inspect(blocks, w, k):
    """Inspect known relative order, never subtract a fitted trend from evidence."""
    _need(type(w) is int and 0 <= w < 13 and type(k) is int and k in (0, 1))
    records = []
    for b in blocks:
        _need(
            sorted(b["order"]) == list(range(6))
            and all(type(v) is int for v in b["order"])
        )
        # The control occupies positions 0 and 13, each action i occupies p and 13-p.
        before = b["open"][w][k]
        after = b["close"][w][k]
        deltas = [b["reverse"][a][w][k] - b["first"][a][w][k] for a in b["order"]]
        records.append(
            {
                "close_minus_open": after - before,
                "median_revisit_minus_first": median(deltas),
                "same_sign": sum((after - before) * v > 0 for v in deltas),
            }
        )
    layouts = []
    for i in range(1, 7):
        a, b = i, 13 - i
        layouts.append([a + b - 13, a * a + b * b - 13 * 13])
    # Equal weight on either side removes a common linear drift only in a mean.
    # This property does not hold for extrema, and the quadratic moments differ.
    return {
        "ordered_pairs": records,
        "mirror_moment_differences": layouts,
        "identified": False,
        "next_design": design(),
        "override": False,
    }
