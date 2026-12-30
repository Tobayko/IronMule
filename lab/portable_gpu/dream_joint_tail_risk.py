"""Interpret a failed comparison without relaxing its gate or discarding a loss."""

import math
from collections import Counter, defaultdict

from ironmule._experience_store import encode, sha

from . import dream_joint_study as study
from .dream_match import need

same = study.same


def classify(times):
    need(
        type(times) is list
        and len(times) == 3
        and all(
            type(v) in (int, float) and 0 < v < 2**63 and math.isfinite(v)
            for v in times
        ),
        "invalid gate clock",
    )
    a, b, aa = times
    if b < min(a, aa):
        return "pass"
    if b > max(a, aa):
        return "above_both"
    if b in (a, aa):
        return "tie"
    return "between"


def one(item):
    n = len(study.live.CASES[item["case"]])
    fields = [
        *study.paired.METRICS,
        *(f"{key}{i}" for i in range(n) for key in ("first", "finish")),
    ]
    need(all(k in item["elapsed"] for k in fields), "missing decision field")
    audit = {k: classify(item["elapsed"][k]) for k in fields}
    failed = {k: v for k, v in audit.items() if v != "pass"}
    same(list(failed), item["violations"])
    status = next(
        (k for k in ("above_both", "tie", "between") if k in failed.values()), "pass"
    )
    return status, failed


def explain(rows):
    # All trials remain in the denominator. Descriptions apply only to
    # independently verified clocks from this protocol.
    count = Counter()
    misses = defaultdict(Counter)
    repeated = defaultdict(lambda: [0, 0])
    slots = [Counter(), Counter()]
    for row in rows:
        status, failed = one(row)
        count[status] += 1
        direction = row["direction"]
        slots[direction][status] += 1
        for key, outcome in failed.items():
            misses[key][outcome] += 1
            if outcome == "above_both":
                repeated[row["case"], key][direction] += 1
    same([sum(x.values()) for x in slots], [len(rows) // 2] * 2)
    return {
        "n": len(rows),
        "outcomes": dict(count),
        "orders": [dict(group) for group in slots],
        "metrics": {k: dict(v) for k, v in misses.items()},
        "both_orders_twice": [
            {"case": i, "metric": k, "above_both_counts": counts}
            for (i, k), counts in sorted(repeated.items())
            if min(counts) >= 2
        ],
    }


def diagnose(report, series):
    need(sha(encode(series)) == report["series"] and len(series) == 384, "wrong study")
    sample = {}
    for row in series:
        key = tuple(row[k] for k in ("case", "cycle", "direction", "control"))
        i, cycle, direction, control = key
        need(
            all(type(v) is int for v in key[:3])
            and i in range(16)
            and cycle in range(3)
            and direction in (0, 1)
            and control in study.CONTROLS
            and key not in sample,
            "missing or duplicated comparison",
        )
        sample[key] = row
    output = {}
    for key, cases in study.VIEWS.items():
        by_control = {}
        for control in study.CONTROLS:
            selected = [
                sample[i, cycle, d, control]
                for i in cases
                for cycle in range(3)
                for d in range(2)
            ]
            stats = explain(selected)
            original = report["views"][key][control]
            same(stats["n"], original["n"])
            same(stats["outcomes"].get("pass", 0), original["passed"])
            same(
                [v.get("pass", 0) for v in stats["orders"]], original["passed_by_order"]
            )
            same(
                {k: sum(v.values()) for k, v in stats["metrics"].items()},
                original["misses"],
            )
            by_control[control] = stats
        output[key] = by_control
    return {
        "source": report["series"],
        "views": output,
        "scope": "observed_control_positions_only",
        "threshold_changes": 0,
        "dropped": 0,
        "cause_confirmed": False,
        "adopt": False,
        "g2": False,
    }
