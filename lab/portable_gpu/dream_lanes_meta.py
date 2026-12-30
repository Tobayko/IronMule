"""Chronological forecasting, conservative model selection and matched replay.

Predictions concern the CPU fixture. No arm here can advance a generation.
"""

from itertools import permutations
from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_lanes as plan
from . import dream_lanes_review as review

need = plan.require
ARMS = tuple(plan.FACTORS)
TARGETS = ("first55", "first26", "throughput", "clean")
MODELS = ("neutral", "pooled", "by_lead")
SLOTS = 3
CHARGE = 10_000_000_000


def _events(cell, a):
    r = cell["comparisons"][a]
    return {
        **{k: r["ratios"][k] < 1 for k in TARGETS[:2]},
        "throughput": "throughput" not in r["losses"],
        "clean": not r["losses"],
    }


def _fit(train, mode, lead, a, k):
    if mode == "neutral":
        return 0.5
    rows = [r for r in train if mode == "pooled" or r["lead"] == lead]
    return (1 + sum(_events(r, a)[k] for r in rows)) / (2 + len(rows))


def precommit(train):
    review.validate(train, plan.TRAIN)
    return {
        "train": sha(encode(train)),
        "targets": list(plan.VALIDATE),
        "models": {
            m: [
                {a: {k: _fit(train, m, lead, a, k) for k in TARGETS} for a in ARMS}
                for lead in (0, 1)
            ]
            for m in MODELS
        },
        **plan.DENY,
    }


def _brier(model, rows, k):
    return fmean(
        (model[r["lead"]][a][k] - _events(r, a)[k]) ** 2 for r in rows for a in ARMS
    )


def select(train, validation, commit):
    need(encode(commit) == encode(precommit(train)), "changed initial forecast")
    review.validate(train + validation, plan.TRAIN + plan.VALIDATE)
    scores = {}
    best = {}
    predictions = [{a: {} for a in ARMS} for _ in range(2)]
    for k in TARGETS:
        scores[k] = {
            m: [
                _brier(p, [r for r in validation if r["seed"] == seed], k)
                for seed in plan.VALIDATE
            ]
            for m, p in commit["models"].items()
        }
        winner = "neutral"
        for mode in MODELS[1:]:
            if all(
                x < y for x, y in zip(scores[k][mode], scores[k][winner], strict=True)
            ):
                winner = mode
        best[k] = winner
        for lead in (0, 1):
            for a in ARMS:
                predictions[lead][a][k] = commit["models"][winner][lead][a][k]

    def risk(lead, a):
        p = predictions[lead][a]
        return (-min(p.values()), -sum(p.values()), ARMS.index(a))

    return {
        "prior": sha(encode(commit)),
        "validation": sha(encode(validation)),
        "brier": scores,
        "selected": best,
        "predictions": predictions,
        "queue": [sorted(ARMS, key=lambda a: risk(i, a)) for i in (0, 1)],
        "targets": list(plan.TEST),
        "probes": SLOTS,
        "charge_ns": CHARGE,
        **plan.DENY,
    }


def _quality(rows, a):
    rs = [r["comparisons"][a] for r in rows]
    valid = all(not x["losses"] for x in rs)
    unreliable = any(
        set(x["losses"]) & {"accuracy", "answer", "unobserved_parallelism"} for x in rs
    )
    # Finite regret only ranks failed probes for analysis. Never used for acceptance.
    return (int(not valid), int(unreliable), max(max(x["ratios"].values()) for x in rs))


def _flip(a, axis):
    bits = list(plan.FACTORS[a])
    bits[axis] = 1 - bits[axis]
    return next(b for b, v in plan.FACTORS.items() if v == tuple(bits))


def _paths(opening, priority, score):
    # Both coordinate orders are averaged. Only the two charged points inform step 3.
    paths = []
    for axis in (0, 1):
        next_arm = _flip(opening, axis)
        center = min((opening, next_arm), key=score)
        paths.append([opening, next_arm, _flip(center, 1 - axis)])
    i = ARMS.index(opening)
    others = [k for k in ARMS if k != opening]
    return {
        "dream": [[opening, *[a for a in priority if a != opening][:2]]],
        "grid": [list((ARMS + ARMS)[i : i + SLOTS])],
        "coordinate": paths,
        "random": [[opening, *rest] for rest in permutations(others, SLOTS - 1)],
    }


def contest(test, queue):
    """Fixed slot reservations, both orders per probe, average over every opening."""
    review.validate(test, plan.TEST)
    need(
        all(a["clock"]["elapsed"] <= CHARGE for r in test for a in r["arms"].values()),
        "time ceiling",
    )
    records = []
    for seed in plan.TEST:
        for lead in (0, 1):
            group = [r for r in test if r["seed"] == seed and r["lead"] == lead]
            values = {a: _quality(group, a) for a in ARMS}
            optimal = min(values.values())
            for opening in ARMS:
                methods = _paths(opening, queue[lead], values.__getitem__)
                for method, paths in methods.items():
                    results = []
                    for path in paths:
                        need(
                            len(set(path)) == len(path) == SLOTS and path[0] == opening,
                            "unequal trials",
                        )
                        picks = [
                            min(values[a] for a in path[:i])
                            for i in range(1, SLOTS + 1)
                        ]
                        results.append(
                            {
                                "path": "".join(path),
                                "found": int(not picks[-1][0]),
                                "best_seen": int(picks[-1] == optimal),
                                "measured_ns": sum(
                                    r["arms"][a]["clock"]["elapsed"]
                                    for r in group
                                    for a in (*plan.CONTROL, *path)
                                ),
                                "best_at": [int(v == optimal) for v in picks],
                            }
                        )
                    records.append(
                        {
                            "method": method,
                            "seed": seed,
                            "lead": lead,
                            "opening": opening,
                            "paths": results,
                        }
                    )
    summary = {}
    for m in ("dream", "grid", "coordinate", "random"):
        groups = [r["paths"] for r in records if r["method"] == m]
        summary[m] = {
            k: fmean(fmean(row[k] for row in g) for g in groups)
            for k in ("found", "best_seen", "measured_ns")
        }
        summary[m]["curve"] = [
            fmean(fmean(row["best_at"][i] for row in g) for g in groups)
            for i in range(SLOTS)
        ]
    return {
        "all_openings": len(ARMS),
        "trials": SLOTS,
        "charged_ns": 2 * (len(plan.CONTROL) + SLOTS) * CHARGE,
        "actual_durations_equal": False,
        "gpu_seconds": 0,
        "paths": records,
        "summary": summary,
    }


def evaluate(train, validation, test, initial, frozen):
    need(
        encode(frozen) == encode(select(train, validation, initial)),
        "different frozen model",
    )
    cells = train + validation + test
    review.validate(cells, plan.TRAIN + plan.VALIDATE + plan.TEST)
    brier = {k: _brier(frozen["predictions"], test, k) for k in TARGETS}
    return {
        "test_brier": brier,
        "neutral": 0.25,
        "retire": [k for k, v in brier.items() if v >= 0.25],
        "search": contest(test, frozen["queue"]),
        "all": review.summarize(cells),
        "holdout": review.summarize(test),
        "cells": cells,
        "remaining_sweeps": 0,
        "transfer_proven": False,
        "new_devices": 0,
        **plan.DENY,
    }
