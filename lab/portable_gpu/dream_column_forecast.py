"""A small hardware cost model and equal-budget replay for one CPU experiment.

The fitter accepts only the 52/110 panel block. The held-out shapes and
one-step conditional coordinate policy are known before their clocks.
No saved weights or scores grant serving authority.
"""

from __future__ import annotations

import itertools
from fractions import Fraction as F
from statistics import mean

from . import dream_column_review as audit

need, d, race = audit.need, audit.d, audit.race
PRIOR = (F(3, 4), F(3, 2), F(1, 25))
LANES = (F(1, 2), F(2), F(0))
METHODS = (
    "learned",
    "no_history",
    "lanes",
    "fixed",
    "native_first",
    "grid",
    "coordinate",
    "random",
)
CAP_NS = 300 * 10**9


def pack(x):
    return [x.numerator, x.denominator]


def feature(shape, k):
    n4, n8, halves, whole = shape["counts"][k]
    base = shape["counts"][0][1]
    need(type(base) is int and base > 0 and not halves % 2, "invalid baseline")
    return F(n8, base), (
        F(n4, base),
        F(halves // 2 + whole, base),
        F(halves // 2, base),
    )


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def predict(shape, k, coefficients):
    constant, x = feature(shape, k)
    return constant + dot(x, coefficients)


def fit(training):
    """Solve the 3x3 regularized normal equations exactly. No holdout tuning."""
    need([p["panel"] for p in training] == list(race.TRAIN), "mixed history")
    ridge = F(1, 20)
    rows = [[ridge * (i == j) for j in range(3)] + [ridge * PRIOR[i]] for i in range(3)]
    gain = [0] * 4
    for p in training:
        count = sum(t["distinct"] for t in p["trials"])
        need(count > 0, "no treatment")
        for t in p["trials"]:
            k = t["arm"]
            alias = p["aliases"][k]
            if alias:
                gain[k - 1] += p["trials"][alias - 1]["gain"]
            if not t["distinct"]:
                continue
            constant, x = feature(p, k)
            response = F(*t["ratio"]) - constant
            for i, j in itertools.product(range(3), range(4)):
                rows[i][j] += x[i] * (x[j] if j < 3 else response) / count
    for i in range(3):
        pivot = rows[i][i]
        need(pivot > 0, "invalid ridge system")
        rows[i] = [x / pivot for x in rows[i]]
        for k, r in enumerate(rows):
            if k != i:
                rows[k] = [x - r[i] * y for x, y in zip(r, rows[i], strict=True)]
    coefs = tuple(
        min(hi, max(lo, rows[i][3]))
        for i, (lo, hi) in enumerate(((F(1, 8), F(4)), (F(1, 8), F(4)), (F(0), F(1))))
    )
    return coefs, tuple(gain)


def unique(shape, order):
    """A raw policy with the same actions consumes no additional probe."""
    mapped = (shape["aliases"][k] for k in order)
    return list(dict.fromkeys(k for k in mapped if k))


def propose(i, shape, model):
    coefs, gain = model
    arms = unique(shape, range(1, 5))
    need(arms == [1] or arms == [1, 2, 3, 4], "unexpected alias family")
    forecasts = {}
    order = {}
    for name, c in zip(METHODS[:3], (coefs, PRIOR, LANES), strict=True):
        scores = {k: predict(shape, k, c) for k in arms}
        order[name] = sorted(arms, key=scores.__getitem__)
        forecasts[name] = [pack(scores[k]) for k in arms]
    order["fixed"] = unique(shape, sorted(range(1, 5), key=lambda k: -gain[k - 1]))
    order["native_first"] = unique(shape, (3, 4, 1, 2))
    order["grid"] = arms
    order["coordinate"] = {
        "on_pass": unique(shape, (1, 3, 2, 4)),
        "on_fail": unique(shape, (1, 2, 3, 4)),
    }
    order["random"] = [list(row) for row in itertools.permutations(arms)]
    return {"panel": i, "arms": arms, "predictions": forecasts, "strategy": order}


def forecast(train_raw, preflight):
    training = audit.replay(train_raw, preflight, held=False)
    model = fit(training)
    designs = audit.designs()
    return {
        "schema": "ironmule.column-forecast/1",
        "history": d.digest(train_raw),
        "coefficients": list(map(pack, model[0])),
        "fixed_gain_sums": list(model[1]),
        "predictions": [propose(i, designs[i], model) for i in race.HELD],
        "max_probes": 2,
        "budget_ns": CAP_NS,
        **audit.NOT_RUN,
    }


def cost(order, trials, limit):
    """One bounded replay. Never inspect a candidate if its cost cannot be paid."""
    need(
        type(limit) is int
        and limit in (1, 2)
        and len(set(order)) == len(order)
        and all(k in trials for k in order),
        "invalid proposal",
    )
    elapsed = first = attempts = best = 0
    for k in order[:limit]:
        if elapsed >= CAP_NS:
            break
        t = trials[k]
        attempts += 1
        ns = t["ns"]
        need(type(ns) is int and ns > 0, "invalid debit")
        if ns > CAP_NS - elapsed:
            elapsed = CAP_NS
            break
        elapsed += ns
        best = max(best, t["gain"])
        if t["strict"] and not first:
            first = elapsed
    return {
        "regret_ppm": max(t["gain"] for t in trials.values()) - best,
        "success": int(first > 0),
        "first_or_spent_ns": first or elapsed,
        "probes": attempts,
        "spent_ns": elapsed,
    }


def orders(name, item, trials):
    """Only coordinate tuning sees an earlier probe, and only if affordable."""
    plan = item["strategy"][name]
    if name == "random":
        return plan
    if name == "coordinate":
        first = trials[1]
        use = first["ns"] <= CAP_NS and first["strict"]
        plan = plan["on_pass" if use else "on_fail"]
    return [plan]


def evaluate(item, outcome):
    arms = item["arms"]
    trials = {t["arm"]: t for t in outcome["trials"] if t["distinct"]}
    need(
        item["panel"] == outcome["panel"] and arms == list(trials), "missed opportunity"
    )
    errors = {}
    for key, estimates in item["predictions"].items():
        errors[key] = [
            F(*estimate) - F(*trials[k]["ratio"])
            for estimate, k in zip(estimates, arms, strict=True)
        ]
    values = {}
    for key in METHODS:
        plans = orders(key, item, trials)
        need(all(sorted(p) == arms for p in plans), "changed search space")
        for limit in (1, 2):
            rows = [cost(p, trials, limit) for p in plans]
            values[key, limit] = {
                k: sum(F(r[k]) for r in rows) / len(rows) for k in rows[0]
            }
    return values, errors


def aggregate(rows):
    out = {}
    for key, limit in itertools.product(METHODS, (1, 2)):
        values = [row[0][key, limit] for row in rows]
        metrics = {k: mean(r[k] for r in values) for k in values[0]}
        metrics["ns_per_improvement"] = (
            metrics["spent_ns"] / metrics["success"] if metrics["success"] else None
        )
        out[key, limit] = metrics
    return out


def score(train_raw, held_raw, proof, forecast_raw):
    """Score only the sealed forecast, including every losing window."""
    predictions = audit.strict(forecast_raw)
    need(
        d.encode(forecast(train_raw, proof)) == d.encode(predictions),
        "forecasts changed",
    )
    panel = audit.replay(held_raw, proof, held=True)
    need(
        audit.strict(train_raw)["build"] == audit.strict(held_raw)["build"],
        "mixed builds",
    )
    result = [
        evaluate(item, p)
        for item, p in zip(predictions["predictions"], panel, strict=True)
    ]
    choice = [
        r for r, p in zip(result, panel, strict=True) if len(set(p["aliases"])) > 2
    ]
    all_metrics = aggregate(result)
    nontrivial = aggregate(choice) if choice else {}
    mae = {k: mean(mean(abs(v) for v in e[k]) for _, e in result) for k in METHODS[:3]}
    useful = (
        bool(choice)
        and mae["learned"] <= mae["no_history"]
        and all(
            all_metrics["learned", 1]["regret_ppm"] < all_metrics[k, 1]["regret_ppm"]
            and all_metrics["learned", 1]["success"] >= all_metrics[k, 1]["success"]
            and all_metrics["learned", 2]["success"] >= all_metrics[k, 2]["success"]
            and all_metrics["learned", 2]["regret_ppm"]
            <= all_metrics[k, 2]["regret_ppm"]
            and all(
                nontrivial["learned", limit]["regret_ppm"]
                <= nontrivial[k, limit]["regret_ppm"]
                for limit in (1, 2)
            )
            for k in METHODS[1:]
        )
    )

    def packed(metrics):
        return (
            {
                key: [
                    {
                        name: pack(v) if v is not None else None
                        for name, v in metrics[key, n].items()
                    }
                    for n in (1, 2)
                ]
                for key in METHODS
            }
            if metrics
            else {}
        )

    return {
        "schema": "ironmule.column-ranking/1",
        "prediction": d.digest(forecast_raw),
        "observations": d.digest(held_raw),
        "panels": len(panel),
        "choices": len(choice),
        "metrics": packed(all_metrics),
        "choice_metrics": packed(nontrivial),
        "per_panel": [packed(r) for r, _ in result],
        "signed_errors": [{k: list(map(pack, e[k])) for k in e} for _, e in result],
        "mae": {k: pack(v) for k, v in mae.items()},
        "evidence_of_advantage": useful,
        **audit.NOT_RUN,
    }
