"""One offline ranking audit. All records of the target length are held out together.

An observation costs a fixed slot and includes all six calls of one arm. Slots
are accounting units for the replay, never a measurement of time to G2.
"""

from fractions import Fraction as F
from itertools import permutations
from statistics import mean

from ironmule._experience_store import encode, sha

from . import dream_factor115_check as gate
from .dream_match import need

SOURCE = "03382e13a02f80d3c89d470cb63f24c4e24fbebbfe1f4f18b46f6e10d4fb09e8"
ARMS = tuple(sorted(gate.ARMS))
SLOT = 30_000_000_000
METHODS = ("ridge", "fixed", "random", "grid", "local", "no_prior")


def observations(summary):
    out = []
    rows = summary["contrasts"]
    need(len(rows) == 2 * len(gate.CASES), "missing contrast")
    for i, case in enumerate(gate.CASES):
        pair = rows[2 * i : 2 * i + 2]
        need(
            all(c["case"] == case and c["direction"] == j for j, c in enumerate(pair)),
            "order",
        )
        scores = {}
        costs = {}
        for arm in ARMS:
            samples = [c["arms"][arm]["ns"] for c in pair]
            margins = []
            for sample in samples:
                for k in gate.CLOCKS:
                    a, b, aa = sample[k]
                    need(all(type(v) is int and v > 0 for v in (a, b, aa)), "bad clock")
                    margins.append(1 - F(b, min(a, aa)))
            scores[arm] = min(margins)
            costs[arm] = sum(sum(r["wall"]) for r in samples)
            need(costs[arm] <= SLOT, "slot exceeded")
        out.append((case[2], scores, costs))
    return out


def kernel(x, y):
    return F(100, 100 + (x - y) ** 2)


def predict(training, target):
    """Solve (K + I) W = Y with all arms as simultaneous right hand sides."""
    need(training and all(x != target for x, _ in training), "length leakage")
    mat = [
        [kernel(x, y) + int(i == j) for j, (y, _) in enumerate(training)]
        + [scores[a] for a in ARMS]
        for i, (x, scores) in enumerate(training)
    ]
    n = len(mat)
    for i in range(n):
        diag = mat[i][i]
        need(diag > 0, "invalid kernel")
        pivot = [val / diag for val in mat[i]]
        mat[i] = pivot
        for j in range(n):
            if j != i:
                mat[j] = [
                    old - mat[j][i] * b for old, b in zip(mat[j], pivot, strict=True)
                ]
    return {
        arm: sum(
            kernel(target, x) * row[n + k]
            for (x, _), row in zip(training, mat, strict=True)
        )
        for k, arm in enumerate(ARMS)
    }


def policies(training, target):
    ridge = predict(training, target)
    fixed = {a: mean(s[a] for _, s in training) for a in ARMS}

    def ranked(values):
        return tuple(sorted(ARMS, key=lambda a: (-values[a], a)))

    # With 00 reserved for controls, 11 is the only one-bit neighbour of 10.
    return {
        "ridge": [ranked(ridge)],
        "fixed": [ranked(fixed)],
        "random": list(permutations(ARMS)),
        "grid": [ARMS],
        "local": [("10", "11")],
        "no_prior": [("11", "01")],
    }, {"ridge": ridge, "fixed": fixed}


def attempt(order, scores, costs, budget):
    need(budget in (1, 2) and len(set(order[:budget])) == budget, "bad budget")
    selected = order[:budget]
    best = max(scores[a] for a in selected)
    first = next((i + 1 for i, a in enumerate(selected) if scores[a] > 0), None)
    return {
        "observations": budget,
        "reserved_s": budget * SLOT // 10**9,
        "historical_ns": sum(costs[a] for a in selected),
        "strict": int(best > 0),
        "regret": max(scores.values()) - best,
        "first_slot": first,
        "first_s": None if first is None else first * SLOT // 10**9,
    }


def macro(records, metric):
    return mean(
        mean(r[metric] for r in records if r["length"] == v)
        for v in sorted({r["length"] for r in records})
    )


def report(summary):
    rows = observations(summary)
    folds = []
    paths = []
    for i, (length, scores, costs) in enumerate(rows):
        training = [(x, y) for x, y, _ in rows if x != length]
        orders, predictions = policies(training, length)
        error = {
            m: mean((scores[k] - v[k]) ** 2 for k in ARMS)
            for m, v in predictions.items()
        }
        folds.append(
            {
                "length": length,
                "train_lengths": [t for t, _ in training],
                "case": gate.CASES[i],
                "actual": scores,
                "estimated": predictions,
                "orders": orders,
                **error,
            }
        )
        for method in METHODS:
            for path in orders[method]:
                for n in (1, 2):
                    paths.append(
                        {
                            "method": method,
                            "case": gate.CASES[i],
                            "length": length,
                            "path": path[:n],
                            **attempt(path, scores, costs, n),
                        }
                    )
    results = {}
    for n in (1, 2):
        metrics = {}
        for method in METHODS:
            subset = [
                p for p in paths if p["observations"] == n and p["method"] == method
            ]
            need(
                len(subset) == len(rows) * (6 if method == "random" else 1),
                "uneven search",
            )
            rate = macro(subset, "strict")
            first = macro(
                [{**p, "reached": p["first_s"] or 0} for p in subset], "reached"
            )
            metrics[method] = {
                "hit_rate": rate,
                "mean_regret": macro(subset, "regret"),
                "mean_historical_ns": macro(subset, "historical_ns"),
                "conditional_first_s": first / rate if rate else None,
                "reserved_s": n * SLOT // 10**9,
            }
        results[str(n)] = metrics
    return {
        "folds": folds,
        "paths": paths,
        "summary": results,
        "mse": {m: macro(folds, m) for m in ("ridge", "fixed")},
        "different_hardware": None,
        "qualified_gains": None,
        "g2_cost": None,
        "cpu_replay": True,
        "adopt": False,
        "rank_change": False,
    }


def format_result(value):
    if isinstance(value, F):
        return float(value)
    if isinstance(value, dict):
        return {k: format_result(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [format_result(v) for v in value]
    return value


def replay(timed, stock):
    need(sha(encode(timed) + b"\n") == SOURCE, "unregistered timing panel")
    return format_result(report(gate.assess(timed, stock["identity"], stock)))
