"""Replay a finite GPU search budget on the existing, device-disjoint A6000 split.

This tests the order in which the CPU would try CUDA reductions. It cannot
reconstruct wall time, a deployed mixed-width kernel or an HTTP comparison.
An archive used during development is a retrospective check only.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import fmean, median

import numpy as np

from ironmule import reduction_policy
from ironmule._experience_store import DIGEST, encode, sha

from . import generation_bundle, kernel_prior, width_probe
from . import local_shape_learning as local
from . import training_history as history

PARENT = local.INCUMBENT
ARMS = tuple(s for s in local.SHAPES if s != PARENT)
WIDTHS = local.WIDTHS
BUDGETS = (1, 2, 4, 8, len(ARMS))


def _freeze(training):
    """Extend the existing generator's single offer to an ordered list, before opening test files."""
    model = local.fit(training)
    forecasts = [local._forecast(model, local._relative(grids[0])) for grids in training]
    averages = np.mean(forecasts, axis=(0, 2))
    order = sorted((i for i in range(len(local.SHAPES)) if i != local.BASE),
                   key=lambda i: (averages[i], local.SHAPES[i]))
    # Apply the same cross-device support rule to *both* methods. The secondary
    # random pool removes every shape that could never change a single row.
    medians = [[np.exp(local._relative(grid)) for grid in grids] for grids in training]
    offers = []
    for i in order:
        supported = [width for j, width in enumerate(WIDTHS)
                     if all(median(grid[i, j] for grid in host) * 1.02 < 1 for host in medians)]
        offers.append({"shape": list(local.SHAPES[i]), "widths": supported})
    generator = width_probe.learn(training)
    if (generator["shape"] != list(PARENT)
            and any(offers[0][key] != generator[key] for key in ("shape", "widths"))):
        raise ValueError("ranking differs from width proposal")
    return {"model_sha256": sha(encode(model)), "parent": list(PARENT), "offers": offers,
            "original_offer": {k: generator[k] for k in ("shape", "widths")}}


def _historical_order(training):
    """Check whether a plain historical average reproduces the model ranking.

    In local.fit each offset is mean(y) - weight * mean(x). Averaging forecasts
    over those same hosts cancels the fitted local correction. Compare against
    a direct computation that uses no weights or first-grid observations.
    """
    targets = [reduction_policy._grid(g) for host in training for g in host[1:]]

    def score(shape):
        return fmean(math.log(grid[(*shape, w)] / grid[(*PARENT, w)]) for grid in targets for w in WIDTHS)

    return list(map(list, sorted(ARMS, key=lambda s: (score(s), s))))


def _choose(first, subset, supported):
    """Only these first-grid cells are available. No re-ranking after validation."""
    selected = []
    for width in WIDTHS:
        baseline = first[(*PARENT, width)]
        choices = [(first[(*s, width)], s) for s in subset]
        candidates = [(us, s) for us, s in choices if width in supported[s] and 1.02 * us < baseline]
        selected.append(min(candidates)[1] if candidates else PARENT)
    return tuple(selected)


def _score(selected, targets):
    ratios = [grid[(*s, w)] / grid[(*PARENT, w)] for grid in targets
              for s, w in zip(selected, WIDTHS, strict=True)]
    return {"log_ratio": fmean(map(math.log, ratios)), "worst_ratio": max(ratios),
            "strict_gain": max(ratios) <= 1 and min(ratios) < 1,
            "regressed": max(ratios) > 1, "unchanged": all(s == PARENT for s in selected)}


def _random(first, pool, k, supported, targets, ranked):
    # Many subsets pick the same route. Weight by multiplicity, never by the
    # number of distinct routes. Conditional and unrestricted pools are separate.
    counts = Counter(_choose(first, subset, supported) for subset in combinations(pool, k))
    n = math.comb(len(pool), k)
    if sum(counts.values()) != n or not n:
        raise ValueError("invalid uniform search budget")
    values = [(_score(choice, targets), count) for choice, count in counts.items()]

    def count_where(predicate):
        return sum(count for score, count in values if predicate(score))

    return {"subsets": n, "strict_gains": count_where(lambda s: s["strict_gain"]),
            "regressions": count_where(lambda s: s["regressed"]),
            "unchanged": count_where(lambda s: s["unchanged"]),
            "faster_than_ranked": count_where(lambda s: s["log_ratio"] < ranked["log_ratio"]),
            "tied_with_ranked": count_where(lambda s: s["log_ratio"] == ranked["log_ratio"]),
            "mean_log_ratio": math.fsum(s["log_ratio"] * count for s, count in values) / n}


def _pair(grids, pool, k, supported):
    first, *targets = grids
    selected = _choose(first, pool[:k], supported)
    ranked = _score(selected, targets)
    uniform = _random(first, pool, k, supported, targets, ranked)
    # All four measured grids, including every screened-out alternative. A
    # shape is present in exactly k/n of all k-subsets. These median-based
    # proxies cannot recover total GPU time or account for startup costs.
    proxy = {s: 21 * math.fsum(grid[(*s, w)] for grid in grids for w in WIDTHS) for s in (*pool, PARENT)}
    ranked["median_proxy_us"] = proxy[PARENT] + math.fsum(proxy[s] for s in pool[:k])
    uniform["median_proxy_us"] = proxy[PARENT] + (k / len(pool)) * math.fsum(proxy[s] for s in pool)
    return {"selected": list(map(list, selected)), "ranked": ranked, "random": uniform}


def _summarize(rows):
    return {"ranked": {"ratio": math.exp(fmean(r["ranked"]["log_ratio"] for r in rows)),
                       "strict_gains": sum(r["ranked"]["strict_gain"] for r in rows),
                       "regressions": sum(r["ranked"]["regressed"] for r in rows)},
            "random": {"ratio": math.exp(fmean(r["random"]["mean_log_ratio"] for r in rows)),
                       "strict_gain_probability": fmean(r["random"]["strict_gains"] / r["random"]["subsets"]
                                                        for r in rows),
                       "regression_probability": fmean(r["random"]["regressions"] / r["random"]["subsets"]
                                                       for r in rows)}}


def _replay(plan, studies):
    order = tuple(tuple(a["shape"]) for a in plan["offers"])
    supported = {tuple(a["shape"]): a["widths"] for a in plan["offers"]}
    eligible = tuple(a for a in order if supported[a])
    if len(order) != len(ARMS) or set(order) != set(ARMS):
        raise ValueError("invalid proposal order")
    if not studies or any(len(study) != 4 for study in studies):
        raise ValueError("four complete grids per held-out device required")
    hosts = [[reduction_policy._grid(g) for g in study] for study in studies]
    curve = []
    for k in BUDGETS:
        # Charge screening and *all* repeat cells for each proposed shape
        # and the parent. Oracle counts follow the pinned reduce_oracle.
        calls = (k + 1) * 4
        cells = calls * len(WIDTHS)
        point = {"alternatives": k, "cells_per_host": cells, "warmups_per_host": cells,
                 "timed_samples_per_host": cells * 21, "oracle_rows_per_host": calls * 40,
                 "oracle_fallback_batches_per_host": calls * 3}
        for label, pool in (("all", order), ("eligible", eligible)):
            if k <= len(pool):
                rows = [_pair(grids, pool, k, supported) for grids in hosts]
                point[label] = {"hosts": rows, "overall": _summarize(rows)}
        curve.append(point)
    return {"scope": "retrospective-a6000-reduction-search-v1", "frozen": plan,
            "frozen_sha256": sha(encode(plan)), "widths": list(WIDTHS), "eligible_count": len(eligible),
            "primary_alternatives": 1, "curve": curve, "ratio_reference": list(PARENT),
            "equal_gpu_time_verified": False, "new_gpu_runs": 0, "performance_evidence": False,
            "serving_authorized": False}


def run(root, index, digest):
    """Consume only verified trials. The private root and trusted digest are supplied separately."""
    raw = generation_bundle._read(index, 8192)
    if sha(raw) != digest:
        raise ValueError("untrusted study index")
    pins = history._json(raw)
    if (not isinstance(pins, dict) or set(pins) != set(history.TRAIN + history.TEST)
            or not all(type(v) is str and DIGEST.fullmatch(v) for v in pins.values())
            or len(set(pins.values())) != len(pins)):
        raise ValueError("invalid study index")

    def read(name):
        return history._read_study(root / f"mixed-{name}" / "analysis", pins[name], direct=name in history.DIRECT)

    rows = [read(name) for name in history.TRAIN]
    prior = [r[2] for r in rows]
    plan, naive = _freeze(prior), _historical_order(prior)
    rows.extend(read(name) for name in history.TEST)
    (training, test), _ = history._split(rows)
    seen = set()
    kernel_prior._observations(training, seen)
    kernel_prior._observations(test, seen)
    report = _replay(plan, test)
    report.update(index_sha256=digest, training=list(history.TRAIN), held_out=list(history.TEST),
                  historical_mean_order=naive,
                  same_order_as_historical_mean=naive == [offer["shape"] for offer in plan["offers"]],
                  training_cells=len(training) * 4 * len(local.SHAPES) * len(WIDTHS))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(encode(run(args.root, args.index, args.sha256)).decode())
