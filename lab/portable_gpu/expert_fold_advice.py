"""Predict logical tile savings from earlier expert selection counts.

This is a post hoc, equal-query archive comparison. It cannot replace
hardware timing. In particular a good prediction of the number of blocks
removed can be a poor prediction of latency when occupancy changes.
"""

from __future__ import annotations

import json
import random
from functools import lru_cache
from math import exp
from statistics import mean, median

from ironmule import expert_tiles, performance_moe
from ironmule._experience_store import encode, sha
from ironmule.performance_work import Batch, Projection

from . import dream_frontier571_verify as training
from . import dream_holdout661_verify as evaluation
from . import expert_fold_build as build
from .dream_match import need

PAIR = Projection(2048, 512, 2, "Q4_K", 256, 8)
# Common *archive domain*. No durable CPU or GPU identity is inferred.
DOMAIN = sha(encode(["four-block-cpu-excerpt", training.MODEL, evaluation.MODEL]))
BUDGETS = (1, 4)
SEEDS = 256
FROZEN = "069fa20a7b7c81d5d266cc30f4c9f025e254c4db8aecef0002ea682f233e985f"


def splits(panel):
    """Reconstruct logical per-call offsets before looking at router values."""
    need(panel is training or panel is evaluation, "foreign fold panel")
    limit = 18 if panel is training else 20
    for i, lengths in enumerate(panel.LENGTHS[:limit]):
        old = panel.ARRIVING.get(i, 0)
        kv = (panel.LENGTHS[i - 1].copy() if old else []) + [0] * (len(lengths) - old)
        need(len(kv) == len(lengths) and all(t == 1 for t in lengths[:old]), "unbound predecessors")
        calls = []
        for j, (first, end, size) in enumerate(build.maps.transfer.cuts(lengths)):
            requests = tuple((size, kv[k], k < old) for k in range(first, end))
            key = sha(encode([panel.ROOT, i, j, requests]))
            calls.append(Batch(panel.MODEL, key, requests))
            for k in range(first, end):
                kv[k] += size
        need([r.tokens for r in calls] == panel.WIDTHS[i], "different segmentation")
        yield calls


def savings(histogram):
    n = expert_tiles.size(histogram)
    need(2 <= n <= 256, "unsupported panel")
    return sum((c + 7) // 8 - (c + 15) // 16 for c in histogram)


def history():
    data = (build.ROOT / "q4k-expert-order-maps-20270101.json").read_bytes()
    need(sha(data) == build.tools.GROUPS, "training census")
    # Earlier ordinary groups appear in native call, split, then layer order.
    entries = json.loads(data)["ordinary"]
    result = {}
    seen = 0
    for parts in splits(training):
        for batch in parts:
            for layer in range(3):
                row = tuple(entries[seen])
                need(expert_tiles.size(row) == batch.tokens, "training route size")
                result.setdefault((layer, batch.wire()["phase"]), []).append((batch, row))
                seen += 1
    need(seen == sum(len(r) for r in training.WIDTHS[:18]) * 3 and seen <= len(entries),
         "missing training data")
    return result


def forecast():
    """Only take held-out lengths, continuing slots and graph shapes as input."""
    need(training.MODEL == evaluation.MODEL and training.ROOT != evaluation.ROOT, "panel scope")
    tables = history()
    priors = {k: performance_moe.learn(DOMAIN, PAIR, k[0], tuple(rows)) for k, rows in tables.items()}

    @lru_cache(maxsize=256)
    def predict(batch, prior):
        values = [performance_moe.estimate(batch, PAIR, width, device=DOMAIN,
                                           prior=prior)["expected_tiles"] for width in (8, 16)]
        return round(values[0] - values[1], 6)

    prediction = []
    for i, parts in enumerate(splits(evaluation)):
        totals = dict.fromkeys(("marginals", "uniform", "nearest", "fixed", "previous"), 0)
        for batch in parts:
            for layer in range(3):
                key = layer, batch.wire()["phase"]
                rows = tables[key]
                totals["marginals"] += predict(batch, priors[key])
                totals["uniform"] += predict(batch, None)
                nearest = min(rows, key=lambda x: abs(batch.tokens - x[0].tokens))
                totals["nearest"] += savings(nearest[1])
                totals["fixed"] += median(savings(row) for _, row in rows)
                # Rearranging the same work changes no tile counts.
        prediction.append({
            "group": i, "graphs": [batch.tokens for batch in parts],
            "estimates": {k: round(v, 6) for k, v in totals.items()},
        })
    return {
        "source": training.ROOT, "test": evaluation.ROOT, "target": "nonempty_tiles_removed_per_group",
        "model": training.MODEL, "domain": DOMAIN, "budgets": BUDGETS, "seeds": SEEDS,
        "training_layers": sum(len(rows) for rows in tables.values()),
        "priors": {f"{layer}:{phase}": sha(encode(value.wire())) for (layer, phase), value in priors.items()},
        "prediction": prediction, "post_hoc": True, **build.maps.study.DENY,
    }


def _cold(graphs, observe):
    """Zero-history GP-UCB with fixed features and one query per decision."""
    import numpy as np

    features = [(sum(row) / 256, max(row) / 256, len(row) / 4) for row in graphs]
    kernel = np.array([[exp(-4 * sum((a - b) ** 2 for a, b in zip(u, v, strict=True)))
                        for u in features] for v in features])
    ids, values = [], []
    for _ in range(max(BUDGETS)):
        if not ids:
            pick = 0
        else:
            cross = kernel[ids]
            weight = np.linalg.solve(cross[:, ids] + np.eye(len(ids)) * 0.01, cross)
            deviation = np.sqrt(np.maximum(0, 1 - (cross * weight).sum(axis=0)))
            ucb = np.asarray(values) @ weight + 2 * deviation
            pick = max((i for i in range(len(graphs)) if i not in ids), key=lambda i: round(float(ucb[i]), 8))
        ids.append(pick)
        values.append(observe(pick) / 100)
    return ids


def compare(prior, target):
    """Rank workload groups for isolation, never interpret blocks as speed."""
    need(sha(encode(prior)) == FROZEN, "changed workload predictions")
    evaluation_rows = prior["prediction"]
    build.maps.transfer._validate(target)
    totals = [sum(savings(tuple(row)) for chunk in group["blocks"] for row in chunk) for group in target]
    need(len(totals) == len(evaluation_rows) == 20 and min(totals) >= 0, "missing held workload")
    graphs = [row["graphs"] for row in evaluation_rows]
    choices = list(range(len(totals)))
    scores = {}
    orders = {}
    for key in evaluation_rows[0]["estimates"]:
        pred = [row["estimates"][key] for row in evaluation_rows]
        errors = [x - y for x, y in zip(pred, totals, strict=True)]
        scores[key] = {"mae": round(mean(map(abs, errors)), 6), "bias": round(mean(errors), 6)}
        orders[key] = [sorted(choices, key=lambda x: -pred[x])]
    orders["grid"] = [sorted(choices, key=lambda x: (sum(graphs[x]), len(graphs[x])))]
    orders["cold_gp_ucb"] = [_cold(graphs, totals.__getitem__)]
    orders["random"] = [random.Random(seed).sample(choices, max(BUDGETS)) for seed in range(SEEDS)]
    comparison = {}
    for name, sequences in orders.items():
        need(all(len(set(p[:max(BUDGETS)])) == max(BUDGETS) and set(p) <= set(choices) for p in sequences),
             "unequal trial counts")
        series = {}
        for budget in BUDGETS:
            best = [max(totals[i] for i in order[:budget]) for order in sequences]
            series[str(budget)] = {"best_mean": mean(best), "regret": max(totals) - mean(best),
                                   "optimal": best.count(max(totals)), "orders": len(sequences)}
        comparison[name] = series
    alternatives = ("uniform", "nearest", "fixed", "previous")
    improves = all(scores["marginals"]["mae"] < scores[x]["mae"] for x in alternatives)
    better = all(comparison["marginals"][str(b)]["regret"] < comparison[x][str(b)]["regret"]
                 for x in orders if x != "marginals" for b in BUDGETS)
    return {
        "forecast": FROZEN, "observed": totals, "error": scores, "query_comparison": comparison,
        "best_error": improves, "strict_selection_gain": better, "budgets": BUDGETS,
        "estimated_quantity": "removed nonempty tiles across three projections",
        "post_hoc": True, "time_matched": False, "qualified_improvements": None, "selection_enabled": False,
        **build.maps.study.DENY,
    }
