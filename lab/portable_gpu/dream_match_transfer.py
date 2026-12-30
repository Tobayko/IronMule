"""Can Dream borrow a cost model from other shapes? Closed retrospective replay.

Each rule buys its own forward calls, including a control. Forecast errors
become visible only for completed purchases at the end of each round.
Hidden reverse times never train either the predictor or its selector.
"""

from collections import Counter
from fractions import Fraction
from statistics import mean

from . import dream_delta_search as old
from .dream_match import need

MODES = ("local_cost", "pooled_cost", "adaptive")


def forecast(history, shape, tile):
    own = history[shape][tile]
    # One vote per other measured shape regardless of visit count.
    prior = [
        mean(rows[tile]) for s, rows in history.items() if s != shape and rows[tile]
    ]
    local = mean(own) if own else Fraction(1)
    pooled = mean([*own, mean(prior)]) if prior else local
    return {"local_cost": local, "pooled_cost": pooled}


def open_calls(table, rule, capped):
    need(rule in MODES, "meta rule")
    history = {s: {k: [] for k in old.PREFERENCE} for s in old.SHAPES}
    loss = {s: {"local_cost": Fraction(0), "pooled_cost": Fraction(0)} for s in history}
    plans = []
    for r in range(3):
        observations = []
        panel = {}
        for shape in old.SHAPES:
            forward = table[shape][r][0]
            cap = 4 * forward[0] if capped else None
            mode = rule if rule != "adaptive" else min(loss[shape], key=loss[shape].get)
            pred = {k: forecast(history, shape, k) for k in old.PREFERENCE}
            exploit = sorted(old.PREFERENCE, key=lambda k: pred[k][mode])[:2]
            extra = min(
                (k for k in old.PREFERENCE if k not in exploit),
                key=lambda k: len(history[shape][k]),
            )
            path = exploit + [extra]
            seen, choice, spent = old._buy(path, forward, cap)
            costs = {k: Fraction(ns, seen[0]) for k, ns in seen.items() if k}
            observations.append((shape, costs, pred))
            panel[shape] = {
                "model": mode,
                "opened": list(seen),
                "choice": choice,
                "spent_ns": spent,
                "path": path,
                "prior_loss": {m: float(v) for m, v in loss[shape].items()},
                "expected_ratios": {str(k): float(pred[k][mode]) for k in path},
            }
        plans.append(panel)
        for shape, costs, pred in observations:
            for k, ratio in costs.items():
                history[shape][k].append(ratio)
                for m in loss[shape]:
                    loss[shape][m] += abs(pred[k][m] - ratio)
    return plans


def score(table, plans, capped):
    totals = Counter()
    curve = []
    for r, panel in enumerate(plans):
        row = Counter()
        for shape, decision in panel.items():
            f, b = table[shape][r]
            cap = 4 * f[0] if capped else None
            choice = decision["choice"]
            oracle = min(
                ns
                for k, ns in enumerate(b)
                if not k or cap is None or f[0] + f[k] <= cap
            )
            row.update(
                cases=1,
                spent_ns=decision["spent_ns"],
                completed=len(decision["opened"]) - 1,
                timeouts=int(len(decision["opened"]) < 4),
                original=int(choice == 0),
                hits=int(b[choice] == oracle),
                regret_ns=b[choice] - oracle,
                full_regret_ns=b[choice] - min(b),
            )
        totals.update(row)
        curve.append(dict(row))
    return {"curve": curve, "totals": dict(totals), "choices": plans}


def compare(table):
    scores = old.compare(table)
    for budget, methods in scores.items():
        for rule in MODES:
            capped = budget == "cpu"
            methods[rule] = score(table, open_calls(table, rule, capped), capped)
        need(
            methods["local_cost"]["totals"] == methods["dream"]["totals"],
            "control drift",
        )

    def dominates(methods):
        a = methods["adaptive"]["totals"]
        return all(
            a["regret_ns"] * t["cases"] < t["regret_ns"] * a["cases"]
            and a["hits"] * t["cases"] >= t["hits"] * a["cases"]
            for k, v in methods.items()
            if k != "adaptive"
            for t in (v["totals"],)
        )

    return {
        "budgets": scores,
        "strict_advantage": all(dominates(m) for m in scores.values()),
        "retrospective": True,
        "rank_change": False,
        "gpu_evidence": False,
    }
