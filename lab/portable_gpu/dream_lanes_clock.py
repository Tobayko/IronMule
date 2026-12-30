"""Audit the same frozen search paths at equal measured-work deadlines.

For use after verified journal replay. No fitting on test outcomes and
no extrapolation to fresh devices, HTTP, or billed GPU seconds.
"""

import argparse
import fcntl
import os
from pathlib import Path
from statistics import fmean

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_lanes as plan
from . import dream_lanes_meta as meta
from . import dream_lanes_study as study

LIMITS = (1, 2, 4, 8, 16, 32, 64, 100)
SECOND = 1_000_000_000
STOP = LIMITS[-1] * SECOND
METHODS = ("dream", "grid", "coordinate", "random")
need = plan.require


def _account(order, reference, costs, values):
    need(
        len(order) == len(set(order)) == meta.SLOTS and set(order) <= set(plan.FACTORS),
        "path",
    )
    elapsed = reference
    optimum = min(values.values())
    first = best = None
    for a in order:
        elapsed += costs[a]
        if elapsed > STOP:
            break
        if not values[a][0] and first is None:
            first = elapsed
        if values[a] == optimum and best is None:
            best = elapsed
    return {
        "found": [int(first is not None and first <= s * SECOND) for s in LIMITS],
        "optimum": [int(best is not None and best <= s * SECOND) for s in LIMITS],
        "time_to_success": (STOP if first is None else first) / SECOND,
        "time_to_best": (STOP if best is None else best) / SECOND,
    }


def _mean(values):
    return {
        **{k: fmean(r[k] for r in values) for k in ("time_to_success", "time_to_best")},
        **{
            k: [fmean(r[k][i] for r in values) for i in range(len(LIMITS))]
            for k in ("found", "optimum")
        },
    }


def _times(test, contest):
    groups = {m: [] for m in METHODS}
    for path in contest["paths"]:
        subset = [
            r for r in test if (r["seed"], r["lead"]) == (path["seed"], path["lead"])
        ]
        need(len(subset) == 2, "missing order")
        costs = {
            a: sum(r["arms"][a]["clock"]["elapsed"] for r in subset)
            for a in plan.ORDERS[0]
        }
        controls = sum(costs[k] for k in plan.CONTROL)
        values = {a: meta._quality(subset, a) for a in plan.FACTORS}
        readings = []
        for trial in path["paths"]:
            need(
                controls + sum(costs[k] for k in trial["path"])
                == trial["measured_ns"]
                <= STOP,
                "accounting",
            )
            reading = _account(trial["path"], controls, costs, values)
            need(
                reading["found"][-1] == trial["found"]
                and reading["optimum"][-1] == trial["best_seen"],
                "different terminal score",
            )
            readings.append(reading)
        groups[path["method"]].append(_mean(readings))
    return {k: _mean(v) for k, v in groups.items()}


def _reference(train, test, forecast, k):
    targets = [int(meta._events(r, a)[k]) for r in train for a in plan.FACTORS]
    constant = (1 + sum(targets)) / (2 + len(targets))
    reality = [int(meta._events(r, a)[k]) for r in test for a in plan.FACTORS]
    base = fmean((constant - y) ** 2 for y in reality)
    estimate = meta._brier(forecast, test, k)
    return {
        "train_rate": constant,
        "constant_brier": base,
        "model_brier": estimate,
        "successes": sum(reality),
        "cases": len(reality),
        "negative_only_brier": fmean(reality),
        "positive_only_brier": 1 - fmean(reality),
        "discriminating_support": len(set(reality)) == 2
        and estimate < min(0.25, base, fmean(reality), 1 - fmean(reality)),
    }


def replay(report):
    """Rebuild the order of information and verify the full evaluation first."""
    rows = report["review"]["cells"]
    n = len(plan.blocks(plan.TRAIN))
    cut = n + len(plan.blocks(plan.VALIDATE))
    train, validation, test = rows[:n], rows[n:cut], rows[cut:]
    evaluated = meta.evaluate(
        train, validation, test, report["initial"], report["frozen"]
    )
    need(encode(evaluated) == encode(report["review"]), "changed evaluation")
    comparison = _times(test, evaluated["search"])
    references = {
        k: _reference(train, test, report["frozen"]["predictions"], k)
        for k in meta.TARGETS
    }
    return {
        "report": sha(encode(report)),
        "deadlines_s": list(LIMITS),
        "methods": comparison,
        "references": references,
        "independent_devices": 0,
        "training_included_in_probe_clock": False,
        "retired_for_future_studies": [
            k for k, r in references.items() if not r["discriminating_support"]
        ],
        "next_action": "require_new_evidence",
        "additional_trials": 0,
        **plan.DENY,
    }


def _remember(memory, report):
    result = replay(report)
    (parent,) = study.prior._records(memory, "lanes.review")
    need(
        encode(parent["payload"]["data"]) == encode(report["review"]),
        "independent review",
    )
    scope = {"clock": sha(Path(__file__).read_bytes()), "manifest": report["manifest"]}
    kind = "lanes.lessons"
    existing = study.prior._records(memory, kind)
    if existing:
        row = existing[0]
        need(
            row["dependencies"] == [parent["id"]]
            and row["scope"] == scope
            and not row["artifacts"]
            and encode(row["payload"]) == encode(result),
            "changed lesson",
        )
    else:
        memory.append(kind, scope, result, dependencies=[parent["id"]])
    memory.verify()
    return result


def audit(model, store):
    """Only add a dependent diagnostic after regrading every native record."""
    report = study.audit(model, store)
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _remember(Memory(store / "experience"), report)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--store", required=True, type=Path)
    args = parser.parse_args()
    print(encode(audit(args.model, args.store)).decode())


if __name__ == "__main__":
    main()
