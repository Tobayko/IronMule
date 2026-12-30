"""Score once per physical prompt pair and keep slot/order controls separate."""

import math
from fractions import Fraction
from itertools import product

from ironmule._experience_store import encode, sha

from . import dream_router_audit as audit
from . import dream_tile_collect as study
from .dream_match import need

predict = study.predict


def reconcile(reader, stock):
    pairs = {}
    for probe, rows in ((True, reader), (False, stock)):
        keys = list(study.panel.jobs(probe))
        need(len(rows) == len(keys), "incomplete panel")
        for key, row in zip(keys, rows, strict=True):
            audit.verify(key, row, probe)
            pair = row["streams"]
            if probe:
                pairs[key] = pair
                if key[-1] == 2:
                    need(
                        encode(pair) == encode(pairs[(*key[:-1], 0)]), "unstable repeat"
                    )
            else:
                need(
                    encode(pair) == encode(audit.prev.public(pairs[key])),
                    "instrumentation drift",
                )
    return pairs


def choose(history, prior=()):
    """Only revealed rewards are supplied. Ties resolve to the first block."""
    need(
        len(history) < 6 and len(prior) in (0, 3) and all(0 <= q <= 1 for q in prior),
        "inspection budget",
    )
    count = [2 if prior else 0] * 3
    total = [2 * q for q in prior] if prior else [Fraction(0)] * 3
    for i, r in history:
        need(type(i) is int and i in range(3) and 0 <= r <= 1, "bad reward")
        count[i] += 1
        total[i] += r
    if 0 in count:
        return count.index(0)
    return max(
        range(3),
        key=lambda i: (
            float(total[i] / count[i])
            + math.sqrt(2 * math.log(1 + sum(count)) / count[i])
        ),
    )


def replay(rows, prior):
    need(len(rows) == 6 and len(prior) == 3, "search length")
    predict.fit(rows)
    rewards = [[Fraction(k, n) for k, n in row] for row in rows]
    paths = {}
    for method in ("dream", "cold_ucb", "grid"):
        trail = []
        for t in range(6):
            i = (
                t % 3
                if method == "grid"
                else choose(trail, prior if method == "dream" else ())
            )
            trail.append((i, rewards[t][i]))
        paths[method] = trail
    groups = []
    for start in (0, 3):
        indices = range(start, start + 3)
        scores = {
            name: sum(trail[i][1] for i in indices) / 3 for name, trail in paths.items()
        }
        uniform = [
            sum(rewards[i][perm[i]] for i in indices) / 3
            for perm in product(range(3), repeat=6)
        ]
        scores["uniform"] = sum(uniform) / len(uniform)
        groups.append(
            {
                "mean": {k: str(v) for k, v in scores.items()},
                "random_at_least_dream": sum(x >= scores["dream"] for x in uniform),
                "sequences": len(uniform),
                "better": all(
                    scores["dream"] > scores[k] for k in ("uniform", "grid", "cold_ucb")
                ),
            }
        )
    return {
        "visits": {k: [[i, str(r)] for i, r in trail] for k, trail in paths.items()},
        "groups": groups,
        "prior_supported": all(g["better"] for g in groups),
        "queries": 6,
        "gpu_budget": 0,
        "wall_time_compared": False,
    }


def diagnostic(pairs):
    results = []
    for key in study.panel.jobs(True):
        if key[-1]:
            continue
        mode, i, _, _, _ = key
        first = pairs[key]
        swapped = pairs[(*key[:-1], 1)]
        clean = predict.ids(first)
        reverse = predict.ids(swapped)
        need(
            [list(map(len, x)) for x in clean]
            == [[n * 8] * 3 for n in study.panel.router.SIZES[mode]],
            "length mismatch",
        )
        streams = predict.copy(first) if mode == "copy" else clean[0] + clean[1]
        hist = [predict.table(x)[1] for x in streams]
        results.append(
            {
                "pair": [mode, i],
                "histograms": hist,
                "routes": [sha(x) for x in streams],
                "rank_stable": clean == reverse[::-1],
                "path_stable": all(
                    audit.path(a) == audit.path(b)
                    for a, b in zip(first, swapped, strict=True)
                ),
            }
        )
    return results


def report(pairs, forecast):
    need(
        encode(predict.forecast(forecast["rows"])) == encode(forecast), "changed prior"
    )
    cases = diagnostic(pairs)
    rows = [[predict.sample(h) for h in r["histograms"]] for r in cases[:6]]
    need(
        len(cases) == 8
        and all(len(h) == 9 for r in cases[6:] for h in r["histograms"]),
        "mixed control drift",
    )
    model = forecast["model"]
    scores = predict.fit(forecast["rows"])
    groups = []
    for name, start in (("normal", 0), ("shift", 3)):
        block = rows[start : start + 3]
        errors = {k: [predict.loss(row, v) for row in block] for k, v in scores.items()}
        mean = {k: sum(v) / 3 for k, v in errors.items()}
        beat = [k for k in ("half", "pooled") if k != model]

        def superior(values, beat=beat):
            return all(values[model] < values[k] for k in beat)

        groups.append(
            {
                "family": name,
                "loss": {k: str(v) for k, v in mean.items()},
                "passed": superior(mean),
                "exceptions": [
                    j + start
                    for j in range(3)
                    if not superior({k: v[j] for k, v in errors.items()})
                ],
                "short": sum(k for r in block for k, _ in r),
                "active": sum(n for r in block for _, n in r),
            }
        )
    stable = all(r["rank_stable"] for r in cases)
    return {
        "cases": cases,
        "groups": groups,
        "stable_ranks": stable,
        "stable_paths": all(r["path_stable"] for r in cases),
        "model": model,
        "forecast_supported": stable and all(g["passed"] for g in groups),
        "replay": replay(rows, scores[model]),
        "mixed_width_changes": 0,
        "timing_eligible": False,
    }


def decide(report):
    need(
        len(report["groups"]) == 2
        and report["mixed_width_changes"] == 0
        and not report["timing_eligible"],
        "incomplete controls",
    )
    passed = (
        report["forecast_supported"]
        and report["stable_paths"]
        and report["replay"]["prior_supported"]
    )
    return {
        "forecast_supported": report["forecast_supported"],
        "selection_prior_retired": not passed,
        "repeat_allowed": False,
        "service_change": False,
        "next": {
            "target": "native_device_projection_controls",
            "require": [
                "all_layers",
                "mixed_55_26",
                "stock_and_j8",
                "device_numerics",
                "two_local_g1_controls",
                "independent_watcher",
            ],
            "execute": False,
            "allow_payment": False,
        },
        "g2": False,
        **study.p.plan.DENY,
    }
