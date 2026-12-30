"""Reprice nominations from the original A6000 race without opening any extra probes."""

from __future__ import annotations

import json
from math import comb
from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_performance_race as race
from . import dream_performance_regret as regret
from . import dream_race_replay as archive
from . import dream_rank as legacy
from . import dream_rank_transfer as rank

DESIGN = "7b4fe662cd0fd503010654e98ddb5889e46de7fe5e3f9f3c7536480fed063e4b"
METHODS = (
    "original",
    "legacy_ridge",
    "forecast_minima",
    "training_means",
    "direct_1",
    "direct_2",
    "direct_4",
)
BASELINES = ("original", "legacy_ridge", *race.CONTROL)
check = race.check


def _match(controller, rankers, earlier, offer, path):
    check(set(offer) == {"forward", "cost"})
    order = path["order"]
    pcost = race.pc.costs(offer["cost"])
    total = sum(pcost[i] for i in order)
    check(str(total) == path["finished_ms"] and path["censored"] not in order)
    opened = {i: offer["forward"][i] for i in order}
    check(sha(encode([[i, opened[i]] for i in sorted(opened)])) == path["inputs"])
    result = rank.decisions(controller, rankers, opened)
    check(result["original"]["choice"] == path["pick"])
    weights = earlier["ridge"]
    values = race.old._values(opened)
    scores = {
        i: weights["offsets"][i] + x @ weights["slopes"] for i, x in values.items()
    }
    prediction = rank._prediction(sorted(opened), scores)
    check(prediction["choice"] == legacy.challenger(earlier, opened))
    result["legacy_ridge"] = prediction
    check(set(result) == set(METHODS))
    return {
        "path": sha(encode(path)),
        "experiments": len(order),
        "used_ms": path["used_ms"],
        "forecasts": result,
    }


def _freeze(training, offers, plans):
    controller = race.pc.fit(training)
    earlier = legacy.fit(race.pc._rows(training))
    models = {n: rank.fit(training[:n]) for n in (1, 2, 4)}
    # The original archive pins all 120 random paths, censoring, observations
    # and search orders before providing the paths to this experiment.
    check(sha(encode(plans)) == archive.DESIGN)
    return {
        mode: {
            name: [
                _match(controller, models, earlier, offer, p["paths"]["learned"][0])
                for offer, p in zip(offers[name], planned[name], strict=True)
            ]
            for name in archive.TEST
        }
        for mode, planned in plans.items()
    }


def _digest(frozen):
    # Solvers can differ by a few ulps. Bind actual choices, charged paths
    # and forecasts at a precision finer than the published error table.
    def stable(value):
        if type(value) is float:
            return round(value, 12) or 0.0
        if isinstance(value, list):
            return [stable(x) for x in value]
        if isinstance(value, dict):
            return {k: stable(v) for k, v in value.items()}
        return value

    return sha(encode(stable(frozen)))


def _score_one(frozen, grade):
    y = race.old._logs(grade["reverse"])
    costs = race.old._risk(y).tolist()
    results = {}
    for key, p in frozen["forecasts"].items():
        ids, selected, delta = p["order"], p["choice"], p["deltas"]
        check(
            ids == sorted(set(ids))
            and ids[0] == 0
            and len(ids) == len(delta) == frozen["experiments"]
            and delta[0] == 0
            and p["permission"] is False
            and selected == rank._pick(ids, dict(zip(ids, delta, strict=True)))
        )
        errors = [
            abs(v - (costs[i] - costs[0]))
            for i, v in zip(ids[1:], delta[1:], strict=True)
        ]
        results[key] = {
            **regret.split(costs, ids, selected),
            "regressed": int(max(y[selected]) > 0),
            "reference": int(selected == 0),
            "changed": int(selected != frozen["forecasts"]["training_means"]["choice"]),
            "has_peer": int(bool(errors)),
            "error": fmean(errors) if errors else 0.0,
            "used_ms": float(frozen["used_ms"]),
            "experiments": frozen["experiments"],
        }
    check(set(results) == set(METHODS))
    return results


def _contrast(by_host, controls):
    candidate = by_host["direct_4"]
    tests = {}
    for k in BASELINES:
        losses = (
            [x["total"] for x in by_host[k]]
            if k in ("original", "legacy_ridge")
            else [h[k]["excess_log_cost"] for h in controls]
        )
        diffs = [v - y["total"] for v, y in zip(losses, candidate, strict=True)]
        wins = sum(d > 0 for d in diffs)
        prob = sum(comb(len(diffs), i) for i in range(wins, len(diffs) + 1)) / 2 ** len(
            diffs
        )
        tests[k] = {
            "mean_delta": fmean(diffs),
            "wins": wins,
            "sign_p": prob,
            "clear": wins == len(diffs) and prob <= 0.05 / len(BASELINES),
        }
    return tests


def _evaluate(names, held, scores):
    groups = [
        [_score_one(x, g) for x, g in zip(names[name], held[name], strict=True)]
        for name in archive.TEST
    ]
    by_host = {
        key: [race._mean([r[key] for r in group]) for group in groups]
        for key in METHODS
    }
    summary = {}
    for key, stats in by_host.items():
        avg = race._mean(stats)
        summary[key] = {
            "mean_loss": avg["total"],
            "worst_host": max(r["total"] for r in stats),
            "mean_ranking": avg["ranking"],
            "mean_search": avg["search"],
            "mean_abs_error": avg["error"] / avg["has_peer"]
            if avg["has_peer"]
            else None,
            "best": sum(row[key]["won"] for group in groups for row in group),
            "regressed": sum(
                row[key]["regressed"] for group in groups for row in group
            ),
            "reference_choices": sum(
                row[key]["reference"] for group in groups for row in group
            ),
            "different_from_training_means": sum(
                row[key]["changed"] for group in groups for row in group
            ),
            "mean_ms": avg["used_ms"],
            "mean_probes": avg["experiments"],
        }
    old = scores["summary"]["learned"]
    baseline = summary["original"]
    check(
        baseline["mean_loss"] == old["excess_log_cost"]
        and baseline["mean_probes"] == old["experiments"]
        and baseline["mean_ms"] == old["elapsed_ms"]
    )
    tests = _contrast(by_host, scores["per_device"])
    return {
        "methods": summary,
        "comparisons": tests,
        "eligible_for_independent_study": all(s["clear"] for s in tests.values())
        and summary["direct_4"]["regressed"] <= baseline["regressed"],
    }


def replay():
    train, offers, held = archive._split(archive.DATA.read_bytes())
    plans, crosses = archive._plan(train, offers)
    frozen = _freeze(train, offers, plans)
    check(_digest(frozen) == DESIGN)
    scores, _ = archive._grade(plans, crosses, held)
    return {
        **race.DENY,
        "design": DESIGN,
        "input": archive.DIGEST,
        "search": archive.DESIGN,
        "training_hosts": 4,
        "test_hosts": 4,
        "blocks_per_host": 3,
        "replace_existing": False,
        "retrospective": True,
        "results": {
            mode: _evaluate(frozen[mode], held, scores[mode]) for mode in race.MODES
        },
    }


if __name__ == "__main__":
    print(json.dumps(replay(), sort_keys=True, indent=2, allow_nan=False))
