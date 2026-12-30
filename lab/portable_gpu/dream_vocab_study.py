"""Audit every control and measure complete transactions as well as operator time."""

from itertools import combinations
from statistics import median

from ironmule._experience_store import encode, sha
from ironmule.trial_policy import Trial

from . import dream_vocab_verify as audit
from . import dream_worker_cost as cpu
from .dream_match import need

same = audit.same
ARMS = tuple(range(1, 9))
FLOOR = 0.04


def task(i):
    need(type(i) is int and 0 <= i < 32, "bad panel")
    return (i // 16 * 8 + i % 8, i // 8 % 2)


def case(cell):
    a, b = cell
    need(type(a) is type(b) is int and 0 <= a < 16 and 0 <= b <= 1, "bad task")
    return 16 * (a // 8) + a % 8 + 8 * b


def contrast(items):
    a, b, z = items
    need(
        a["arm"] == z["arm"] and a["arm"] in (0, -1) and 1 <= b["arm"] <= 8,
        "unmatched projection",
    )
    times = [x["elapsed"] for x in items]
    charge = [x["cpu"] for x in items]
    purchase = [x["full_envelope_ns"] for x in items]
    cpu_charge = [x["acquisition_cpu_ns"] for x in items]
    for v in items:
        need(
            all(
                type(v[k]) is int and v[k] > 0
                for k in ("elapsed", "cpu", "full_envelope_ns", "acquisition_cpu_ns")
            )
            and v["elapsed"] < v["full_envelope_ns"]
            and v["cpu"] < v["acquisition_cpu_ns"]
            and v["elapsed"] == v["single_ns"] + v["dual_ns"] + v["other_ns"]
            and len(v["brackets"]) == 2
            and all(x >= 0 for x in (v["single_ns"], v["dual_ns"], v["other_ns"])),
            "inconsistent projection",
        )
    limit = cpu.feasibility(
        tuple(cpu.Window(*w) for w in b["brackets"]), (times[0], times[2])
    )
    deadline = min(times[0], times[2])
    ref = 0 if times[0] <= times[2] else 2
    decomposition = [b[k] - items[ref][k] for k in ("dual_ns", "single_ns", "other_ns")]
    same(sum(decomposition), times[1] - deadline)
    if limit["feasible_clock"]:
        need(limit["balanced"]["lower_ns"] <= times[1], "inconsistent work")
    return {
        "elapsed": times,
        "cpu": charge,
        "charge": purchase,
        "charge_cpu": cpu_charge,
        "clock_limit": limit,
        "delta_ns": decomposition,
        "saved": 1 - times[1] / deadline,
        "worker_saved": 1 - charge[1] / min(charge[::2]),
        "each": [1 - times[1] / v for v in times[::2]],
        "drift": abs(times[0] - times[2]) / deadline,
        "both": times[1] < deadline,
        "clears_drift": deadline - times[1] > abs(times[0] - times[2]),
    }


def pairs(i, values):
    arms = audit.schedule("timed", i)
    same([v["arm"] for v in values], arms)
    result = []
    count = len(audit.controls(i))
    seen = set()
    for pos in range(0, len(values), 6):
        group = values[pos : pos + 6]
        ref, arm = arms[pos : pos + 2]
        same(arms[pos : pos + 6], [ref, arm, ref, arm, ref, ref])
        key = (ref, arm)
        need(key not in seen and ref in audit.controls(i), "repeated condition")
        seen.add(key)
        result.append(
            {
                "case": i,
                "outputs": audit.BASES[i][0],
                "control": ref,
                "arm": arm,
                "slot": pos // (6 * count),
                "which": (pos // 6) % count,
                "directions": [
                    contrast(group[:3]),
                    contrast([group[j] for j in (4, 3, 5)]),
                ],
            }
        )
    need(len(seen) == 8 * count, "missing program")
    return result


def distribution(vals):
    need(len(vals) > 0, "missing clocks")
    return {"min": min(vals), "median": median(vals), "max": max(vals)}


def summary(rows):
    items = [t for r in rows for t in r["directions"]]
    n = len(items)
    need(n == 2 * len(rows) > 0, "no comparisons")
    failed = [v for v in items if not v["both"]]
    clocks = [r["clock_limit"] for r in failed]
    valid = [r for r in clocks if r["feasible_clock"]]
    small = [min(x["saved"] for x in r["directions"]) for r in rows]
    return {
        "n": n,
        "wins": n - len(failed),
        "clears_drift": sum(v["clears_drift"] for v in items),
        "saved": distribution([v["saved"] for v in items]),
        "worst_order": distribution(small),
        "by_order": [
            distribution([v["directions"][j]["saved"] for v in rows]) for j in (0, 1)
        ],
        "worker": distribution([v["worker_saved"] for v in items]),
        "drift": distribution([v["drift"] for v in items]),
        "wall_ns": sum(sum(v["elapsed"]) for v in items),
        "cpu_ns": sum(sum(v["cpu"]) for v in items),
        "cost_ns": sum(sum(v["charge"]) for v in items),
        "cost_cpu_ns": sum(sum(v["charge_cpu"]) for v in items),
        "clock_unresolved": len(clocks) - len(valid),
        "at_fixed_work": sum(
            v["balanced"]["necessary_charge_cut_ns"] > 0 for v in valid
        ),
        "at_fixed_lane": sum(
            v["assigned"]["necessary_charge_cut_ns"] > 0 for v in valid
        ),
    }


def label(rows, i):
    same(sorted(r["control"] for r in rows), sorted(audit.controls(i)))
    n = 2 * len(rows)
    stats = summary(rows)
    refs = {str(r["control"]): summary([r]) for r in rows}
    weakest = min(v["saved"]["median"] for v in refs.values())
    passed = stats["wins"] == n and weakest >= FLOOR
    return {
        "all": stats,
        "references": refs,
        "minimum_median": weakest,
        "success": passed,
    }


def choose(cells):
    rank = []
    for arm, values in cells.items():
        stats = list(values.values())
        if not stats or not all(v["success"] for v in stats):
            continue
        limits = [v["minimum_median"] for v in stats]
        rank.append(
            (
                -min(limits),
                -median(limits),
                sum(v["all"]["cost_ns"] for v in stats),
                int(arm),
            )
        )
    return min(rank)[-1] if rank else None


def effects(cells):
    """Balanced factorial on stock controls. Keep every observed veto."""
    result = {}
    for length in (1, 2, 3):
        for factors in combinations(range(3), length):
            values = []
            for key in cells["1"]:
                diffs = []
                for arm in ARMS:
                    ref = cells[str(arm)][key]["references"]["0"]
                    sign = (-1) ** sum(not ((arm - 1) & (4 >> j)) for j in factors)
                    diffs.append(sign * ref["saved"]["median"])
                values.append(sum(diffs) / 2 ** (3 - length))
            name = "_and_".join(
                ("nibble", "broadcast", "quad_byte")[i] for i in factors
            )
            result[name] = {
                "values": values,
                "positive": sum(v > 0 for v in values),
                "median": median(values),
            }
    return result


def screen(values, *, forward):
    cases = list(range(16, 32) if forward else range(16))
    need(type(forward) is bool and sorted(values) == cases, "wrong acquisition")
    records = [row for i in cases for row in pairs(i, values[i])]
    all_values = summary(records)
    need(len(records) == 184 and all_values["n"] == 368, "missing comparison")
    shapes = {}
    for k in range(2):
        subset = [v for v in records if task(v["case"])[1] == k]
        ids = cases[8 * k : 8 * k + 8]
        arms = {}
        cells = {}
        for arm in ARMS:
            samples = [r for r in subset if r["arm"] == arm]
            costs = {
                str(i): label([r for r in samples if r["case"] == i], i) for i in ids
            }
            cells[str(arm)] = costs
            arms[str(arm)] = {
                "all": summary(samples),
                "cases": costs,
                "references": {
                    str(ref): summary([r for r in samples if r["control"] == ref])
                    for ref in sorted({s["control"] for s in samples})
                },
            }
        shapes[str(k)] = {
            "programs": arms,
            "discovery": None if forward else choose(cells),
            "effects": effects(cells),
        }
    return {
        "cases": cases,
        "shapes": shapes,
        "all": all_values,
        "windows": len(records) * 6,
        "measured_ns": all_values["wall_ns"],
        "acquisition_ns": all_values["cost_ns"],
        "series": sha(encode(records)),
        "held_out": forward,
        "checked_values": sum(v["outputs"] * audit.OUT * 6 for v in records),
        "adopt": False,
        "cause_confirmed": False,
        "g2": False,
        "usd": 0,
    }, records


def response(score):
    labels = {}
    for i in score["cases"]:
        cell = task(i)
        for arm in ARMS:
            observed = score["shapes"][str(cell[1])]["programs"][str(arm)]["cases"][
                str(i)
            ]
            ref = observed["references"]
            same(sorted(ref), sorted(map(str, audit.controls(i))))
            count = 2 * len(ref)
            result = observed["all"]
            passed = result["wins"] == count and all(
                x["wins"] == x["n"] == 2 and x["saved"]["median"] >= FLOOR
                for x in ref.values()
            )
            same(passed, observed["success"])
            same(
                observed["minimum_median"],
                min(x["saved"]["median"] for x in ref.values()),
            )
            same(result["wins"], sum(x["wins"] for x in ref.values()))
            same(result["saved"]["min"], min(x["saved"]["min"] for x in ref.values()))
            need(
                result["n"] == count
                and result["cost_ns"] == sum(v["cost_ns"] for v in ref.values()),
                "incorrect response",
            )
            labels[(*cell, arm)] = Trial(
                observed["minimum_median"],
                result["saved"]["min"],
                passed,
                result["cost_ns"],
            )
    need(len(labels) == 128, "missing labels")
    return labels
