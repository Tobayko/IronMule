"""Blind offline search forecasts for one sealed device study.

This module accepts no hidden labels in fit or plan. No account access or
inference dispatch. All models remain in shadow, even if a probe succeeds.
"""

import itertools
from fractions import Fraction as Q
from statistics import median

from . import dream_device284 as d
from . import dream_device286 as verify

PROTOCOL = "94151f53a1f5d15ccf90d8d40bfb0fbfef659ec9db7d21a452446eab53fe2ffd"
TRAIN = (0, 4, 1, 5, 2, 6, 3, 7)
SIZES = (0, 2, 4, 8)
TEST = tuple(range(8, 16))
NAMES = d.ARMS[1:]
COLD = tuple(sorted(NAMES, key=lambda k: (d.REGS[k], d.SMEM[k], k)))
RIDGE = 2
LIMIT = 500_000_000
need = d.need


def features(panel):
    """Fixed units before observing timings, no fitted test normalization."""
    n = verify.integer(panel["n"])
    busy = verify.integer(panel["busy"])
    tiles = verify.integer(panel["tiles"])
    widths = panel["widths"]
    need(
        type(widths) is list
        and len(widths) == 8
        and sum(verify.integer(x) for x in widths) == tiles
        and 2 <= n <= 256
        and 8 <= busy <= min(256, tiles, 8 * n)
        and n <= tiles <= 256 + n
        and sum((i + 1) * v for i, v in enumerate(widths)) == 8 * n,
        "inconsistent geometry",
    )
    return (
        Q(n, 128),
        Q(tiles, 256),
        Q(busy, 256),
        Q(n, tiles),
        Q(widths[-1], tiles),
        Q(widths[0], tiles),
        Q(tiles - busy, tiles),
    )


def mean(values):
    return sum(values, Q()) / len(values)


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), Q())


def centered(row, basis):
    return tuple(x - y for x, y in zip(row, basis, strict=True))


def solve(a, b):
    """Small positive-definite ridge system, exact deterministic arithmetic."""
    n = len(b)
    rows = [list(r) + [y] for r, y in zip(a, b, strict=True)]
    for i in range(n):
        diag = rows[i][i]
        need(type(diag) is Q and diag > 0, "not positive definite")
        rows[i] = [x / diag for x in rows[i]]
        for j in range(n):
            if j != i:
                rows[j] = [
                    x - rows[j][i] * y for x, y in zip(rows[j], rows[i], strict=True)
                ]
    return tuple(r[-1] for r in rows)


def regression(inputs, targets, queries):
    basis = tuple(map(mean, zip(*inputs, strict=True)))
    z = [centered(x, basis) for x in inputs]
    cols = tuple(zip(*z, strict=True))
    gram = [
        [dot(x, y) + RIDGE * (a == b) for b, y in enumerate(cols)]
        for a, x in enumerate(cols)
    ]
    intercept = mean(targets)
    v = tuple(y - intercept for y in targets)
    coef = solve(gram, tuple(dot(x, v) for x in cols))
    predictions = [intercept + dot(coef, centered(q, basis)) for q in queries]
    return predictions, intercept, coef


def loss(a, b):
    need(type(a) is type(b) is int and min(a, b) > 0, "invalid time")
    return round(Q((a - b) * 1_000_000, b))


def measured(records):
    """Worst signed regret in ppm. The actual veto uses exact unrounded relations."""
    need(
        len(records) == d.ROUNDS and all(len(r) == 3 for r in records), "missing triple"
    )
    b, a, aa = zip(*records, strict=True)
    reports = [verify.comparison(b, c) for c in (a, aa)]
    losses = [
        loss(x, y)
        for row in reports
        for x, y in zip(row["candidate_ns"], row["control_ns"], strict=True)
    ]
    return {
        "loss": max(losses),
        "median_loss": max(losses[::3]),
        "passed": all(row["pass"] for row in reports),
        "cost_ns": sum(sum(row) for row in records),
    }


def keys(items):
    return set(itertools.product(items, NAMES, d.ORDERS))


def fit(panels, training, size):
    need(
        type(size) is int
        and size in SIZES
        and len(panels) == 16
        and set(training) == keys(TRAIN[:size]),
        "training leak or missing cell",
    )
    seen = TRAIN[:size]
    need(
        all(
            type(p["i"]) is int and p["i"] == i and p["n"] == d.LENGTHS[i]
            for i, p in enumerate(panels)
        ),
        "wrong feature alignment",
    )
    rows = [features(p) for p in panels]
    inputs = [rows[i] for i in seen]
    forecasts = {i: {a: {} for a in NAMES} for i in TEST}
    estimates = []
    static = {}
    if size:
        for a in NAMES:
            static[a] = round(
                mean(
                    [
                        max(
                            measured(training[i, a, order])["loss"]
                            for order in d.ORDERS
                        )
                        for i in seen
                    ]
                )
            )
            for order in d.ORDERS:
                y = [measured(training[i, a, order])["loss"] for i in seen]
                predictions, bias, weights = regression(
                    inputs, y, [rows[i] for i in TEST]
                )
                residual = []
                for j, target in enumerate(y):
                    subset = inputs[:j] + inputs[j + 1 :]
                    result, _, _ = regression(subset, y[:j] + y[j + 1 :], [inputs[j]])
                    residual.append(abs(target - result[0]))
                uncertainty = round(median(residual))
                estimates.append(
                    {
                        "arm": a,
                        "order": order,
                        "bias_ppm": round(bias),
                        "weights_ppm": list(map(round, weights)),
                        "loo_absolute_ppm": list(map(round, residual)),
                        "uncertainty_ppm": uncertainty,
                    }
                )
                for i, forecast in zip(TEST, predictions, strict=True):
                    forecasts[i][a][order] = [round(forecast), uncertainty]
    else:
        forecasts = {}
    policy = []
    for i in TEST:

        def score(a, i=i):
            if size == 0:
                return (0, COLD.index(a))
            upper = max(Q(y) + Q(error, 2) for y, error in forecasts[i][a].values())
            return upper, COLD.index(a)

        order = tuple(sorted(NAMES, key=score))
        policy.append(
            {"i": i, "blind": list(order[:2]), "prediction": forecasts.get(i, {})}
        )
    fixed = min(COLD, key=static.get) if size else None
    return {
        "training": list(seen),
        "size": size,
        "weights": estimates,
        "constant_loss_ppm": static,
        "constant": fixed,
        "policy": policy,
    }


def geometry(spec):
    return [
        {"i": p["panel"], **{k: p[k] for k in ("n", "busy", "tiles", "widths")}}
        for p in spec["panels"]
    ]


def freeze(spec, training):
    need(set(training) == keys(TRAIN), "incomplete or contaminated training panel")
    panels = geometry(spec)
    return {
        "schema": "ironmule.sm86-shadow/1",
        "protocol": PROTOCOL,
        "regression_penalty": RIDGE,
        "features": d.digest(d.encode(panels)),
        "training": d.digest(d.encode([[*k, training[k]] for k in sorted(training)])),
        "fit": [
            fit(panels, {k: v for k, v in training.items() if k[0] in TRAIN[:n]}, n)
            for n in SIZES
        ],
        "count": 2,
        "budget_ns": LIMIT,
        "cold": list(COLD[:2]),
        "grid": list(NAMES[:2]),
        "coordinate": ["separate", "permuted", "packed"],
        "ordered_pairs": [list(p) for p in itertools.permutations(NAMES, 2)],
        "qualified": False,
        "service": False,
        "use_for_dispatch": False,
    }
