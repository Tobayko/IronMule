"""Cross the frozen placement policies with reduced work, without fitting again."""

from __future__ import annotations

import json
import random
from collections import Counter

from ironmule import expert_locality as cache
from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import expert_fold_build as build
from . import expert_fold_counts as costs
from . import expert_order_emit as placement
from .dream_match import need

WIDTHS = (9, 11, 17, 25, 48, 74, 125, 149, 151, 197, 225, 249, 255, 256, 257)
SEEDS = (82037, 82051, 82073, 82099)
FAMILIES = ("uniform", "concentrated", "skewed")
LAYOUTS = ("stock", "adjacent", "trained", "fold", "fold_adjacent", "fold_trained")


def rule():
    raw = (build.ROOT / "q4k-expert-order-maps-20270101.json").read_bytes()
    need(sha(raw) == build.tools.GROUPS, "wrong discovery archive")
    policy = placement.select(json.loads(raw))
    need(policy == cache.Rule(None, True), "placement drift")
    return policy


def synthetic(*, lengths=WIDTHS, seeds=SEEDS):
    for length in lengths:
        for seed in seeds:
            for family in FAMILIES:
                rng = random.Random(f"fold-stress-v1/{length}/{seed}/{family}")
                hot = rng.sample(range(256), 32)
                routes = bytearray()
                for _ in range(length):
                    if family == "uniform":
                        route = rng.sample(range(256), 8)
                    elif family == "concentrated":
                        route = hot[:8]
                    else:
                        route = rng.sample(hot, 6)
                        route += rng.sample([e for e in range(256) if e not in route], 2)
                    routes.extend(route)
                yield family, expert_tiles.from_ranks(bytes(routes))


def layouts(row, policy):
    n = expert_tiles.size(row)
    width = 8 if n <= 256 else 16
    stock = costs.tiled(row, width)[0]
    if not 9 <= n <= 256:
        return dict.fromkeys(LAYOUTS, stock)

    def permutations(j):
        columns = costs.tiled(row, j)[0]
        return columns, cache.adjacent(columns, j, n), cache.place(columns, j, n, policy)

    return dict(zip(LAYOUTS, (*permutations(8), *permutations(16)), strict=True))


def _stress(labels, mode):
    """Reuse identical traversal sequences within one example only."""
    group = {}
    out = {}
    for key, columns in labels.items():
        trace = cache.sequence(columns, mode)
        if trace not in group:
            group[trace] = tuple(cache.misses(trace, size) for size in cache.CAPACITIES)
        out[key] = group[trace]
    return out


def evaluate(rows, policy):
    groups = {}
    scenarios = 0
    for group, row in rows:
        labels = layouts(row, policy)
        per_case = groups.setdefault(group, {k: Counter() for k in LAYOUTS})
        for mode in cache.SCHEDULES:
            result = _stress(labels, mode)
            for key, values in result.items():
                cell = per_case[key]
                for cap, base, test in zip(cache.CAPACITIES, result["stock"], values, strict=True):
                    cell["misses"] += test
                    cell["worse"] += int(test > base)
                    cell["better"] += int(test < base)
                    cell["ties"] += int(test == base)
                    cell["excess"] += max(0, test - base)
                    if test > base:
                        cell[f"{mode}_{cap}"] += 1
            scenarios += len(cache.CAPACITIES)
    summary = {k: {field: sum(values[k][field] for values in groups.values())
                   for field in ("worse", "better", "ties", "excess", "misses")} for k in LAYOUTS}
    need(all(x["worse"] + x["better"] + x["ties"] == scenarios for x in summary.values()),
         "incomplete comparisons")
    return {"scenarios": scenarios, "groups": groups, "summary": summary, "rows": sha(encode(rows))}


def report():
    policy = rule()
    captured = evaluate(build.samples(), policy)
    fresh = evaluate(list(synthetic()), policy)
    return {
        "selection": placement.PLAN, "widths": WIDTHS, "seeds": SEEDS,
        "captured": captured, "synthetic": fresh,
        "counterexamples": {k: sum(panel["summary"][k]["worse"] for panel in (captured, fresh))
                            for k in LAYOUTS[1:]},
        "post_hoc": True, **build.maps.study.DENY,
    }
