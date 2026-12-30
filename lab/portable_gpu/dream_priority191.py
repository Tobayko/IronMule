"""Four diagnostic observations per marker. No inference search or qualification."""

from collections import Counter
from fractions import Fraction
from math import comb

from ironmule._experience_store import encode, sha

from .dream_match import need

BUDGET = 4
N = 39
METHODS = ("adaptive", "fixed", "grid", "pattern", "flat", "random")
FIT = {
    (f"44021-{label}", i)
    for label, indices in (("2+14", (5, 6)), ("7+9", (1, 6)), ("mixed16", (4, 5)))
    for i in indices
}


def fractions(values):
    need(values and all(type(x) is int and x > 0 for x in values), "invalid durations")
    total = sum(values)
    return tuple(Fraction(x, total) for x in values)


def fit(rows):
    by_key = {(r["label"], r["index"]): r for r in rows}
    need(
        len(by_key) == len(rows) and FIT <= by_key.keys(),
        "duplicate or missing training marker",
    )
    examples = []
    for key in sorted(FIT):
        r = by_key[key]
        times = [triple[2] for triple in r["roles"]["q4"]]
        need(r["width"] == 110 and len(times) == N, "foreign fit")
        examples.append(fractions(times))
    return tuple(examples)


def forecast(model, observed):
    """Update mixture weights using revealed values only. No target total."""
    need(model and all(len(row) == N for row in model), "invalid model")
    weights = []
    actual = fractions(list(observed.values())) if observed else ()
    for row in model:
        scale = sum(row[i] for i in observed)
        loss = sum(
            (row[i] / scale - y) ** 2 for i, y in zip(observed, actual, strict=True)
        )
        weights.append(1 / (1 + 100 * Fraction(loss)))
    total = sum(weights)
    return tuple(
        sum(w * x for w, x in zip(weights, col, strict=True)) / total
        for col in zip(*model, strict=True)
    )


def select(prediction, seen):
    return max(
        (i for i in range(N) if i not in seen), key=lambda i: (prediction[i], -i)
    )


def probes(method, model, lookup):
    need(method in METHODS[:-1], "unknown policy")
    seen = {}
    step = 8
    best = 0
    if method == "flat":
        model = (fractions([1] * N),)
    fixed = forecast(model, {}) if method == "fixed" else None
    for _ in range(BUDGET):
        if method == "grid":
            point = len(seen) * 10
        elif method == "pattern":
            point = 0
            if seen:
                while step:
                    choices = [
                        i
                        for i in (best + step, best - step)
                        if 0 <= i < N and i not in seen
                    ]
                    if choices:
                        point = choices[0]
                        break
                    step //= 2
                if step == 0:
                    point = next(i for i in range(N) if i not in seen)
        else:
            point = select(fixed or forecast(model, seen), seen)
        need(0 <= point < N and point not in seen, "repeated query")
        value = lookup(point)
        need(type(value) is int and value > 0, "invalid observation")
        if seen and method == "pattern":
            if value > seen[best]:
                best = point
            else:
                step = max(1, step // 2)
        seen[point] = value
    return list(seen)


def random_expected(times, budget):
    """Exact simple random sample, including ties at the maximum."""
    n = len(times)
    need(type(budget) is int and 0 < budget <= n, "impossible budget")
    ordered = sorted(times)
    ties = times.count(ordered[-1])
    first = [Fraction(comb(n - ties, budget), comb(n, budget))]
    for j in range(budget):
        first.append(Fraction(comb(n - ties, j) * ties, comb(n, j) * (n - j)))
    expected = Fraction(
        sum(x * comb(i, budget - 1) for i, x in enumerate(ordered)), comb(n, budget)
    )
    need(sum(first) == 1, "invalid probabilities")
    return Fraction(sum(times) * budget, n), expected, first


def score(times, order):
    if order is None:
        return random_expected(times, BUDGET)
    need(
        len(order) == len(set(order)) == BUDGET
        and all(type(i) is int and 0 <= i < N for i in order),
        "different budget",
    )
    selected = [times[i] for i in order]
    best = max(selected)
    found = selected.index(best) + 1 if best == max(times) else 0
    return sum(selected), best, [int(i == found) for i in range(5)]


def compare(model, vectors):
    totals = {method: Counter() for method in METHODS}
    orders = []
    optimum = 0
    need(len(vectors) > 0, "no evaluation data")
    for record in vectors:
        times = record["times"]
        need(
            len(times) == N and all(type(t) is int and t > 0 for t in times),
            "invalid vector",
        )
        target = sum(sorted(times, reverse=True)[:BUDGET])
        optimum += target
        order = {}
        for method in METHODS:
            points = (
                None if method == "random" else probes(method, model, times.__getitem__)
            )
            captured, best, first = score(times, points)
            row = totals[method]
            row["lost_ns"] += target - captured
            row["covered_ns"] += captured
            row["best_ns"] += best
            for i, v in enumerate(first):
                row[f"first_{i}"] += v
            if points is not None:
                order[method] = points
        orders.append(
            {"label": record["label"], "index": record["index"], "order": order}
        )
    supported = all(
        totals["adaptive"]["lost_ns"] < totals[k]["lost_ns"] for k in METHODS[1:]
    )
    for row in totals.values():
        need(
            row["covered_ns"] + row["lost_ns"] == optimum
            and row["lost_ns"] >= 0
            and sum(row[f"first_{i}"] for i in range(5)) == len(vectors),
            "incorrect cost",
        )
    # Keep exact random expectations. first_0 counts misses, not zero-cost hits.
    return {
        "count": len(vectors),
        "budget": BUDGET,
        "optimum_ns": optimum,
        "methods": {
            k: {metric: [x.numerator, x.denominator] for metric, x in row.items()}
            for k, row in totals.items()
        },
        "strict_advantage": supported,
        "orders": orders,
    }


def audit(rows):
    model = fit(rows)
    groups = {"q4_110": [], "q4_else": [], "q5": []}
    for r in rows:
        key = (r["label"], r["index"])
        for role in ("q4", "q5"):
            if role == "q4" and key in FIT:
                continue
            tag = "q5" if role == "q5" else "q4_110" if r["width"] == 110 else "q4_else"
            groups[tag].append(
                {
                    "label": key[0],
                    "index": key[1],
                    "times": [v[2] for v in r["roles"][role]],
                }
            )
    need([len(g) for g in groups.values()] == [6, 64, 76], "evaluation coverage")
    baseline = forecast(model, {})
    priorities = sorted(range(N), key=lambda i: (-baseline[i], i))[:BUDGET]
    need(priorities == [0, 2, 1, 3], "training forecast drift")
    result = {k: compare(model, v) for k, v in groups.items()}
    return {
        "experiments": result,
        "train": sorted([list(x) for x in FIT]),
        "model": sha(
            encode([[[x.numerator, x.denominator] for x in v] for v in model])
        ),
        "training_constant": priorities,
        "strict_advantage": all(v["strict_advantage"] for v in result.values()),
        "budget_kind": "equal_count_of_archived_diagnostic_observations",
        "device_budget": None,
        "performance_labels": 0,
        "activation": False,
    }
