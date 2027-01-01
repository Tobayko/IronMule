"""Search empty-slot placement without changing any live tile, then freeze."""

from __future__ import annotations

import random
from dataclasses import asdict

from ironmule import expert_locality as cache
from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import expert_order_study as study
from .dream_match import need

WIDTHS = (2, 26, 55, 81, 110, 149, 211, 256, 257, 298, 367, 512)
SEEDS = (910057, 910067, 910099, 910127)
FAMILIES = ("uniform", "concentrated", "skewed")
TRAIN = ("old_pairs", "train")


def train(discovery):
    """No other keys are accepted here. Training optimizes a logical cost only."""
    need(set(discovery) == set(TRAIN) and len(discovery["old_pairs"]) == 24
         and len(discovery["train"]) == 117, "discovery only")
    examples = []
    for row in discovery["old_pairs"]:
        need(expert_tiles.size(tuple(row)) == 110, "training shape")
        examples.append((tuple(study.routes.map_counts(row, 8)), 8, 110))
    examples.extend((tuple(cols), 16, 298) for cols in discovery["train"])
    rule, grid = cache.train(examples)
    return {
        "schema": "expert-order-rule/1", "training": sha(encode(discovery)),
        "conditions": {"widths": WIDTHS, "seeds": SEEDS, "families": FAMILIES},
        "selected": asdict(rule), "grid": [[asdict(policy), loss] for policy, loss in grid],
        "post_hoc": True, **study.DENY,
    }


def synthetic(n, seed, kind):
    need(n in WIDTHS and seed in SEEDS and kind in FAMILIES, "unknown holdout")
    rng = random.Random(f"expert-order/v1/{n}/{seed}/{kind}")
    hot = rng.sample(range(256), 24)
    routes = []
    for _ in range(n):
        if kind == "uniform":
            route = rng.sample(range(256), 8)
        elif kind == "concentrated":
            route = hot[:8]
        else:
            route = rng.sample(hot, 5)
            route.extend(rng.sample([x for x in range(256) if x not in route], 3))
        routes.extend(route)
    return expert_tiles.from_ranks(bytes(routes))


def evaluate(groups, frozen, pin):
    need(sha(encode(frozen)) == pin and encode(frozen) == encode(train({k: groups[k] for k in TRAIN})),
         "unsealed rule")
    rule = cache.Rule(**frozen["selected"])
    results = {k: [] for k in (*study.COUNTS, *FAMILIES)}
    control = {k: [] for k in FAMILIES}
    pairs = []

    def observe(group, width, n, counts, columns):
        assigned = cache.place(columns, width, n, rule)
        checked = cache.compare(columns, width, n, rule)
        expected = tuple(b for _, b in checked["loads"]["interleaved"])
        need(cache.interleaved(assigned) == expected, "reuse count disagreement")
        results[group].append(checked)
        if group in control:
            control[group].append(cache.compare(columns, width, n))
        pairs.append([group, n, width, sha(encode(counts)), sha(encode(assigned))])

    for example in study.assignments(groups):
        observe(*example)
    for n in WIDTHS:
        width = 8 if n <= 256 else 16
        for seed in SEEDS:
            for family in FAMILIES:
                counts = synthetic(n, seed, family)
                observe(family, width, n, counts, tuple(study.routes.map_counts(counts, width)))
    summaries = {key: cache.summarize(rows) for key, rows in results.items()}
    risk = any(row["regressions"] for row in summaries.values())
    return {
        "schema": "expert-order-search/1", "plan": pin, "pairs": sha(encode(pairs)),
        "scenarios": summaries, "unchanged_adjacent": {k: cache.summarize(v) for k, v in control.items()},
        "archive_post_hoc": True, "synthetic_maps": len(SEEDS) * len(WIDTHS) * len(FAMILIES),
        "risk": risk, "next": "review_issue_order" if risk else "inspect_device_counters",
        "model_advantage_established": False, "simulated": True, **study.DENY,
    }
