"""Dream's CPU experiments on the six matched, mirrored 35B direct probes.

The search can see only opened coordinates. Lower costs are better on every
axis. Nothing here can shorten a qualification run or authorize serving.
"""

from __future__ import annotations

import itertools
from statistics import fmean

import numpy as np

from ironmule._experience_store import encode, sha

from . import repeat_learning as mirror

ACTIONS, METRICS = mirror.ACTIONS, mirror.METRICS
VERSION = "dream-mirrored-v1"
EXPERTS = ("repeat", "history", "additive", "no_change")
DENY = {"serving_authorized": False, "g2": False, "causal_proof": False}
ALL = tuple(range(len(ACTIONS)))
# Suppress floating point cancellation in diagnostic log contrasts only.
EPS = 1e-12
# 0 is the fixed 8/unpacked reference within the design, never the HTTP champion.
EDGES = tuple(
    (a, b)
    for a, b in itertools.combinations(ALL, 2)
    if sum(x != y for x, y in zip(ACTIONS[a], ACTIONS[b], strict=True)) == 1
)


def require(ok, message):
    if not ok:
        raise ValueError(f"invalid Dream experiment ({message})")


def _logs(matrix):
    raw = mirror._relative(matrix)
    return raw - raw[0]


def _prior(training):
    # Equal weight per physical device, regardless of how many trials it contributed.
    result = np.zeros((2, len(ACTIONS), len(METRICS)))
    if training:
        result = np.mean(
            [
                np.mean([[_logs(x), _logs(y)] for x, y in host], axis=0)
                for host in training
            ],
            axis=0,
        )
    return result


def _experts(prior, observed):
    first, reverse = prior
    # Transfer the training offset, allow a local residual on this card.
    # This never imputes a missing cell using another unseen measurement.
    return np.stack(
        (observed, reverse, reverse + observed - first, np.zeros_like(first))
    )


def fit(training):
    """Update expert weights only from predictions made before each later host."""
    if training:
        mirror._prepare(training, set())
    totals = np.zeros((len(EXPERTS), len(METRICS)))
    losses = []
    for i, host in enumerate(training):
        if not i:
            continue
        prior = _prior(training[:i])
        # Ignore the reference's always-zero error.
        error = np.mean(
            [
                np.abs(_experts(prior, _logs(first))[:, 1:] - _logs(second)[1:]).mean(
                    axis=1
                )
                for first, second in host
            ],
            axis=0,
        )
        # Normalize within each metric so that slow kernels cannot dominate the fit.
        totals += error / np.maximum(error.mean(axis=0), 1e-8)
        losses.append(error.tolist())
    # Two equal-error pseudo-devices regularize small samples. No grid search.
    weights = 1 / (2 + totals)
    weights /= weights.sum(axis=0)
    if not training:
        weights.fill(0)
        weights[0] = 1
    return dict(
        version=VERSION,
        hosts=len(training),
        prior=_prior(training).tolist(),
        weights=weights.tolist(),
        rolling_errors=losses,
        training_sha256=sha(encode(training)),
        **DENY,
    )


def _values(observed):
    require(
        type(observed) is dict
        and 0 in observed
        and all(
            type(k) is int
            and k in ALL
            and type(row) is list
            and len(row) == len(METRICS)
            and all(type(x) in (float, int) and 0 < x < 1e6 for x in row)
            for k, row in observed.items()
        ),
        "observations",
    )
    return {i: np.log(row) - np.log(observed[0]) for i, row in observed.items()}


def _risk(matrix):
    return (matrix - matrix.min(axis=0)).max(axis=1)


def _choice(rows):
    order = sorted(rows)
    return order[int(np.argmin(_risk(np.stack([rows[i] for i in order]))))]


def _predict(model, opened):
    prior = np.asarray(model["prior"])
    weights = np.asarray(model["weights"])
    require(
        model["version"] == VERSION
        and prior.shape == (2, 6, 8)
        and weights.shape == (4, 8)
        and np.isfinite(prior).all()
        and np.isfinite(weights).all()
        and (weights >= 0).all()
        and np.allclose(weights.sum(axis=0), 1, rtol=0, atol=1e-12),
        "fit",
    )
    first = prior[0].copy()
    for i, row in opened.items():
        first[i] = row
    return (_experts(prior, first) * weights[:, None, :]).sum(axis=0)


def next_test(model, opened):
    """Spend the first four openings on a matched two-by-two intervention.

    First change packing alone. Use its worst observed cost to pick the
    alternative stripe. Close the missing corner even after a disappointing
    prediction. At most two stripes can be tried after the anchor.
    """
    if not opened:
        return 0
    values = _values(opened)
    if 1 not in opened:
        return 1
    # Do not speculate about a joint change when one matched contrast is missing.
    for i in (2, 4):
        if (i in opened) != (i + 1 in opened):
            return i + 1 if i in opened else i
    remaining = [i for i in (2, 4) if i not in opened]
    if not remaining:
        return None
    target = int(values[1].argmax())
    pred = _predict(model, values)
    # A stripe that might reverse the hardest observed trade-off gets tested first.
    return min(remaining, key=lambda i: (max(pred[i, target], pred[i + 1, target]), i))


def forecast(model, opened):
    values = _values(opened)
    predictions = _predict(model, values)
    subset = {i: predictions[i] for i in sorted(opened)}
    return dict(
        model=sha(encode(model)),
        first=sha(encode([[i, opened[i]] for i in sorted(opened)])),
        actions=sorted(opened),
        expected=[row.tolist() for row in subset.values()],
        choice=_choice(subset),
        **DENY,
    )


def _edge(a, b, x, y, pred):
    factor = "packed" if ACTIONS[a][0] == ACTIONS[b][0] else "stripe"
    before, after = x[b] - x[a], y[b] - y[a]
    predicted = pred[b] - pred[a]
    # A matched direction is a local observation, not an independence test.
    labels = [
        "lower" if max(p, q) < -EPS else "higher" if min(p, q) > EPS else "inconclusive"
        for p, q in zip(before, after, strict=True)
    ]
    return {
        "factor": factor,
        "control": a,
        "treatment": b,
        "forward": before.tolist(),
        "reverse": after.tolist(),
        "predicted": predicted.tolist(),
        "directions": labels,
        "wrong_sign": int(
            np.sum(
                (predicted * after < 0) & (abs(predicted) > EPS) & (abs(after) > EPS)
            )
        ),
    }


def check(model, opened, prediction, reverse):
    """Score only the previously opened arms. Reject incomplete or stale forecasts."""
    require(
        encode(prediction) == encode(forecast(model, opened))
        and set(reverse) == set(opened),
        "changed forecast or incomplete repeat",
    )
    x, y = _values(opened), _values(reverse)
    require(
        len(x) >= 2 and any(opened[i] != reverse[i] for i in opened),
        "missing independent repeat",
    )
    subset = prediction["actions"]
    pred = dict(zip(subset, np.asarray(prediction["expected"]), strict=True))
    errors = np.stack([pred[i] - y[i] for i in subset if i])
    edges = [_edge(a, b, x, y, pred) for a, b in EDGES if a in x and b in x]
    interactions = []
    for a, b in itertools.combinations((0, 2, 4), 2):
        if {a, a + 1, b, b + 1} <= set(x):
            first, repeat = [(v[b + 1] - v[b]) - (v[a + 1] - v[a]) for v in (x, y)]
            interactions.append(
                {
                    "corners": [a, a + 1, b, b + 1],
                    "forward": first.tolist(),
                    "reverse": repeat.tolist(),
                    "consistent_sign": (
                        (first * repeat > 0) & (abs(first) > EPS) & (abs(repeat) > EPS)
                    ).tolist(),
                }
            )
    chosen = prediction["choice"]
    losses = [METRICS[j] for j in range(len(METRICS)) if y[chosen][j] > 0]
    missed = int(np.argmax(np.max(np.abs(errors), axis=0)))
    # A negative result can redirect the next diagnostic but cannot be optimized away.
    return dict(
        absolute_log_error=float(np.mean(np.abs(errors))),
        errors=errors.tolist(),
        largest_error_metric=METRICS[missed],
        worse_than_anchor=losses,
        choice=chosen,
        reverse_choice=_choice(y),
        edges=edges,
        interactions=interactions,
        **DENY,
    )


def _uniform(first, k):
    return (
        (0, *combo) for combo in itertools.combinations(range(1, len(first)), k - 1)
    )


def _open(first, order):
    return {i: first[i] for i in order}


def _coordinate(first, k):
    # Coordinate descent over stripe, then packing. Complete the remaining
    # coordinates in fixed order only when the caller provides extra slots.
    order = [0, 2, 4][:k]
    if k > 3:
        order.append(_choice(_values(_open(first, order))) + 1)
    return (order + [i for i in ALL if i not in order])[:k]


def searches(model, first, k):
    """Commit selections without access to the second sweep or its statistics."""
    require(len(first) == len(ALL), "incomplete design")
    require(type(k) is int and 2 <= k <= len(ALL), "budget")
    opened = {}
    while len(opened) < k:
        index = next_test(model, opened)
        require(index in ALL and index not in opened, "search stalled")
        opened[index] = first[index]
    # Historical mean is deliberately given exactly the same four training hosts.
    prior = np.asarray(model["prior"])[1]
    historical = [0, *sorted(range(1, len(first)), key=lambda i: (max(prior[i]), i))][
        :k
    ]
    grid = ALL[:k]

    def plan(order, trained=False):
        points = _open(first, order)
        pred = forecast(model, points)
        if not trained:
            values = _values(points)
            pred["choice"] = _choice(values)
            pred["expected"] = [values[i].tolist() for i in sorted(points)]
            pred["model"] = "repeat-first"
        return {"order": list(order), "forecast": pred}

    return {
        "dream": [plan(opened, True)],
        "grid": [plan(grid)],
        "coordinate": [plan(_coordinate(first, k))],
        "historical": [plan(historical)],
        "random": [plan(o) for o in _uniform(first, k)],
        "no_meta": [plan(opened)],
        "no_targeting": [plan(grid, True)],
        "random_with_meta": [plan(o, True) for o in _uniform(first, k)],
    }


def score(selection, reverse):
    """The full reverse sweep is used for common offline scoring only."""
    y = _logs(reverse)
    risk = _risk(y)

    def single(proposal):
        p = proposal["forecast"]
        indices = p["actions"]
        pred = np.asarray(p["expected"])
        choice = p["choice"]
        return {
            "absolute_log_error": float(np.abs(pred[1:] - y[indices[1:]]).mean()),
            "excess_log_cost": float(risk[choice] - min(risk)),
            "best": int(risk[choice] == min(risk)),
            "worse_than_anchor": int(max(y[choice]) > 0),
        }

    return {
        name: _mean([single(p) for p in variants])
        for name, variants in selection.items()
    }


def _mean(values):
    return {k: fmean(v[k] for v in values) for k in values[0]}


def summarize(scores):
    by_host = [
        {k: _mean([block[k] for block in host]) for k in host[0]} for host in scores
    ]
    overall = {k: _mean([host[k] for host in by_host]) for k in by_host[0]}
    primary = "excess_log_cost"
    blockers = [
        name
        for name in overall
        if name != "dream"
        and (
            overall["dream"][primary] >= overall[name][primary]
            or any(h["dream"][primary] > h[name][primary] for h in by_host)
        )
    ]
    return dict(hosts=by_host, overall=overall, blockers=blockers, **DENY)
