"""An equal-clock advisory benchmark. No reverse timing enters plan()."""

from __future__ import annotations

from decimal import Decimal
from math import comb
from statistics import fmean

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_clock
from . import dream_learning as old
from . import dream_performance_choice as pc

LOCK = "191af222a32f198f61f9f6ac31a463aa850a0af04e0a4cb8b43988889bc7ba4f"
SLOTS = 4
MODES = ("paid_clock", "fixed_openings")
PREFIX = (0, 1, 2, 4)
CONTROL = ("previous", "grid", "coordinate", "static", "wide", "cold", "random")
POLICIES = ("learned", *CONTROL, "fit1", "fit2")
DENY = {
    "g2": False,
    "permission": False,
    "qualified_gains": None,
    "cost_per_qualification": None,
    "gpu_runs": 0,
}
check = pc.check


def train(hosts):
    check(len(hosts) == 4)
    return {n: pc.fit(hosts[:n]) for n in PREFIX}


def _frozen(model):
    matrix = np.asarray(model.prior_state["prior"][1])
    regret = old._risk(matrix)
    pref = sorted(old.ALL, key=lambda i: (float(regret[i]), i))
    return pref[0], (0, *(i for i in pref if i))


def _next(k, points, model, fixed, random):
    n = len(points)
    if k == "previous":
        return old.next_test(model.prior_state, points)
    if k == "grid":
        return n
    if k == "static":
        return fixed[1][n]
    if k == "coordinate":
        return old._coordinate(points, n + 1)[n]
    if k == "wide":
        return (0, 4, 5, 2)[n]
    if k == "random":
        return random[n]
    return model.suggest(points)["next"]


def _nominate(k, points, model, fixed):
    ids = sorted(points)
    if k in ("learned", "fit1", "fit2", "cold"):
        forecast = model.suggest(points)
        return forecast["choice"], [forecast["expected"][i] for i in ids]
    if k == "previous":
        f = old.forecast(model.prior_state, points)
        return f["choice"], f["expected"]
    if k == "static":
        return fixed[0] if fixed[0] in points else 0, [
            model.prior_state["prior"][1][i] for i in ids
        ]
    measured = old._values(points)
    return old._choice(measured), [measured[i].tolist() for i in ids]


def _path(k, model, fixed, read, cap, random=()):
    points = {}
    spent = Decimal()
    receipt = []
    stop = None
    while len(points) < SLOTS:
        i = _next(k, points, model, fixed, random)
        check(i in old.ALL and i not in points and (points or i == 0))
        observation = read(i, cap - spent)
        if observation is None:
            stop = i
            break
        value, cost = observation
        check(cost > 0 and spent + cost <= cap)
        spent += cost
        points[i] = value
        receipt.append(str(spent))
    pick, pred = _nominate(k, points, model, fixed)
    check(pick in points and len(points) >= 1)
    return {
        "order": list(points),
        "cap_ms": str(cap),
        "finished_ms": str(spent),
        "used_ms": str(cap if stop is not None else spent),
        "times": receipt,
        "censored": stop,
        "pick": pick,
        "estimate": pred,
        "inputs": sha(encode([[i, points[i]] for i in sorted(points)])),
    }


def plan(models, offer, mode):
    check(
        mode in MODES
        and set(models) == set(PREFIX)
        and set(offer) == {"forward", "cost"}
    )
    cost = pc.costs(offer["cost"])
    rows = offer["forward"]
    check(len(rows) == pc.N)
    budget = cost[0] * SLOTS if mode == "paid_clock" else Decimal(13_000_000 * SLOTS)

    def read(i, left):
        if cost[i] > left:
            return None
        return rows[i], cost[i]

    fixed = _frozen(models[4])
    result = {}
    for k in POLICIES:
        model = models[{"fit1": 1, "fit2": 2, "cold": 0}.get(k, 4)]
        cases = []
        for order in dream_clock.PERMUTATIONS if k == "random" else ((),):
            cases.append(_path(k, model, fixed, read, budget, (0, *order)))
        result[k] = cases
    # Matched forecasts at the same two openings on disjoint hosts.
    # This diagnostic is not fed back into a policy or its budget.
    common = {}
    if sum(cost[:2]) <= budget:
        points = {0: rows[0], 1: rows[1]}
        for n in PREFIX:
            common[str(n)] = models[n].suggest(points)["expected"]
    return {
        "mode": mode,
        "paths": result,
        "price_source": sha(encode(offer["cost"])),
        "paired_diagnostic": common,
        **DENY,
    }


def _mean(values):
    keys = values[0].keys()
    check(all(v.keys() == keys for v in values))
    return {k: fmean(x[k] for x in values) for k in keys}


def _grade(p, y, risk, target, elapsed):
    opened = p["order"]
    selected = p["pick"]
    ids = sorted(opened)
    check(
        1 <= len(ids) <= SLOTS
        and selected in ids
        and len(set(ids)) == len(ids)
        and opened[0] == 0
    )
    pred = np.asarray(p["estimate"])
    check(pred.shape == (len(ids), pc.M) and np.isfinite(pred).all())
    hit = next((j for j, i in enumerate(opened, 1) if i in target), None)
    paid = float(p["used_ms"])
    return {
        "elapsed_ms": paid,
        "completed_ms": float(p["finished_ms"]),
        "experiments": len(ids),
        "timeouts": int(p["censored"] is not None),
        "excess_log_cost": float(risk[selected] - min(risk)),
        "elapsed_regret": float(elapsed[selected] / min(elapsed) - 1),
        "best": int(risk[selected] == min(risk)),
        "worse_than_anchor": int(max(y[selected]) > 0),
        "direct_dominance": int(selected in target),
        "hit": int(hit is not None),
        "hit_count_sum": hit if hit else 0,
        "hit_time_ms_sum": float(p["times"][hit - 1]) if hit else 0.0,
        "has_metric": int(len(ids) > 1),
        "mae_sum": float(np.abs(pred[1:] - y[ids[1:]]).mean()) if len(ids) > 1 else 0.0,
    }


def score(frozen, grade):
    check(set(grade) == {"reverse", "validation_ms"} and frozen["mode"] in MODES)
    data = grade["reverse"]
    y = old._logs(data)
    risk = old._risk(y)
    elapsed = np.array([sum(r[k] for k in pc.ACTIVE) for r in data])
    target = {
        i
        for i in old.ALL[1:]
        if all(v < w for v, w in zip(data[i], data[0], strict=True))
    }
    check(set(frozen["paths"]) == set(POLICIES))
    results = {}
    for k, variants in frozen["paths"].items():
        check(len(variants) == (120 if k == "random" else 1))
        results[k] = _mean([_grade(p, y, risk, target, elapsed) for p in variants])
    masks = {}
    for key, p in frozen["paired_diagnostic"].items():
        pred = np.asarray(p)
        check(pred.shape == y.shape)
        masks[key] = float(np.abs(pred[2:] - y[2:]).mean())
    return {
        "methods": results,
        "error": masks,
        "dominates_anchor": sorted(target),
        "held_cost_ms": str(sum(pc.costs(grade["validation_ms"]))),
    }


def _rates(row):
    counts = row["hit"]
    return {
        **row,
        "conditional_hit_experiments": row["hit_count_sum"] / counts
        if counts
        else None,
        "conditional_hit_ms": row["hit_time_ms_sum"] / counts if counts else None,
        "mae_observed": row["mae_sum"] / row["has_metric"]
        if row["has_metric"]
        else None,
    }


def aggregate(hosts):
    check(len(hosts) == 4 and all(len(rows) == 3 for rows in hosts))
    diagnostics = [r for rows in hosts for r in rows if r["error"]]
    rates = [
        {k: _mean([r["methods"][k] for r in rows]) for k in POLICIES} for rows in hosts
    ]
    pooled = {k: _rates(_mean([host[k] for host in rates])) for k in POLICIES}
    effects = {}
    for k in CONTROL:
        diffs = [
            row[k]["excess_log_cost"] - row["learned"]["excess_log_cost"]
            for row in rates
        ]
        win = sum(v > 0 for v in diffs)
        # Non-wins including ties count against a change.
        p = sum(comb(len(rates), j) for j in range(win, len(rates) + 1)) / 2 ** len(
            rates
        )
        effects[k] = {
            "wins": win,
            "p": p,
            "deltas": diffs,
            "clear": win == len(rates) and p <= 0.05 / len(CONTROL),
        }
    return {
        "per_device": rates,
        "summary": pooled,
        "tests": effects,
        "devices": len(rates),
        "paired_diagnostics": _mean([r["error"] for r in diagnostics])
        if diagnostics
        else None,
        "matched": len(diagnostics),
        "direct_opportunities": sum(
            bool(r["dominates_anchor"]) for h in hosts for r in h
        ),
        "blocked": [k for k, e in effects.items() if not e["clear"]],
        "replace_existing": False,
        **DENY,
    }
