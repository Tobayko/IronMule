"""Reconcile both measured Q8 panels and bound the six nomination vetoes."""

from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_slab366_memory as source
from . import dream_worker_cost as cost
from .dream_match import need

archive = source.archive
audit = archive.audit
same = audit.same
FILES = (
    "attest364.json",
    "series361.z",
    "series363.z",
    *(
        f"{filename}.z"
        for version in (361, 363)
        for (stage, _, filename) in archive.sequence(version, True)
        if stage == "timed"
    ),
)


def block(record, arm, n, kind):
    start, end = record[:2]
    lanes = record[4:]
    _, wall, cpu, dual, single, steps = audit.workers(lanes, start, end, n, arm, kind)
    # No worker reads its initial CPU clock until both arrive. The final
    # reading precedes a barrier and the call's outer timestamp. Allowing
    # the complete tail including verification is deliberately conservative.
    common = max(x[0] for x in lanes)
    brackets = tuple(cost.Window(common, x[2], x[3], end, x[4], x[5]) for x in lanes)
    parts = [dual, single, wall - dual - single]
    need(min(parts) >= 0, "lost clock coverage")
    return [
        arm,
        wall,
        cpu,
        dual,
        single,
        steps,
        end - start,
        record[3] - record[2],
    ], brackets


def one(meta, which, triple):
    """Match the exact direction, layer, dense program and control identities."""
    data = [
        block(row, arm, meta["width"], meta["kind"])
        for row, arm in zip(triple, (0, meta["program"], 0), strict=True)
    ]
    original = meta["directions"][which]
    same(source.study.triple([cell[0] for cell in data]), original)
    t = original["elapsed"]
    preference = 0 if t[0] <= t[2] else 2
    receipt = cost.feasibility(data[1][1], (t[0], t[2]))
    limits = receipt["balanced"]
    need(limits is None or limits["lower_ns"] <= t[1], "measured clock contradiction")
    bound = [cell[1] for cell in data]
    control_bounds = [[w.bounds() for w in bound[i]] for i in (0, 2)]
    clocks = receipt["feasible_clock"] and all(None not in x for x in control_bounds)
    partition = [
        original[k][1] - original[k][preference]
        for k in ("dual_ns", "single_ns", "overhead_ns")
    ]
    same(sum(partition), t[1] - t[preference])
    return {
        "case": meta["case"],
        "width": meta["width"],
        "kind": meta["kind"],
        "layer": meta["layer"],
        "program": meta["program"],
        "slot": meta["slot"],
        "direction": which,
        "elapsed": t,
        "won": original["won"],
        "failure_vs_both": t[1] >= max(t[0], t[2]),
        "drift_ns": abs(t[0] - t[2]),
        "delta_ns": sum(partition),
        "partition_ns": partition,
        "worker_clocks": receipt,
        "control_bounds": control_bounds,
        "usable": clocks,
        "fixed_work_blocks": None
        if not clocks
        else bool(limits["necessary_charge_cut_ns"]),
        "fixed_assignment_blocks": None
        if not clocks
        else bool(receipt["assigned"]["necessary_charge_cut_ns"]),
        "extra_if_balanced_ns": None
        if not clocks
        else limits["lower_ns"] - t[preference],
        "work_necessary_ns": None if not clocks else limits["necessary_charge_cut_ns"],
        "sensitivity_ns_per_lane": None
        if not clocks
        else (limits["necessary_charge_cut_ns"] + 1) // 2,
    }


def evaluate(raw, version):
    need(type(version) is int and version in (361, 363), "unknown series")
    groups = {}
    for j in archive.RANGES[version]:
        data = audit.unpack(raw[f"wave{version}-timed-{j}.z"])
        same([data["index"], data["stage"]], [j, "timed"])
        same([p["case"] for p in data["panels"]], audit.SPLIT[j])
        for p in data["panels"]:
            groups[p["case"]] = p["probes"]
    observations = []
    series = audit.unpack(raw[f"series{version}.z"])
    seen = set()
    for entry in series:
        i, k, j, slot = (entry[key] for key in ("case", "kind", "layer", "slot"))
        key = (i, k, j, slot)
        need(
            key not in seen and 0 <= slot < 8 and 0 <= j < audit.SHAPES[k][-1],
            "duplicate slot",
        )
        seen.add(key)
        same(entry["width"], audit.WIDTHS[i])
        order = audit.schedule("timed", i, k, j)
        same(entry["program"], order[6 * slot + 1])
        samples = groups[i][k][j]["records"]
        same([pair[4][6] for pair in samples], order)
        samples = samples[6 * slot : 6 * slot + 6]
        for direction, pos in enumerate(((0, 1, 2), (4, 3, 5))):
            observations.append(one(entry, direction, [samples[l] for l in pos]))
    need(len(seen) == 448 and len(observations) == 896, "partial study")
    return observations


def stats(items):
    failed = [v for v in items if not v["won"]]
    valid = [v for v in failed if v["usable"]]
    need(
        all(
            not v["fixed_work_blocks"] and not v["fixed_assignment_blocks"]
            for v in items
            if v["won"]
        ),
        "winner conflicts with bound",
    )
    return {
        "n": len(items),
        "failed": len(failed),
        "unresolved": sum(not v["usable"] for v in items),
        "lost_to_both": sum(v["failure_vs_both"] for v in failed),
        "exceeds_spread": sum(v["delta_ns"] > v["drift_ns"] for v in failed),
        "more_overlap_ns": sum(v["partition_ns"][0] > 0 for v in failed),
        "blocked_at_fixed_cost": sum(v["fixed_work_blocks"] for v in valid),
        "blocked_at_fixed_assignment": sum(v["fixed_assignment_blocks"] for v in valid),
        "median_cut_ns": median(v["work_necessary_ns"] for v in valid)
        if valid
        else None,
    }


def diagnose(raw):
    for k in FILES:
        need(
            type(raw[k]) is bytes and sha(raw[k]) == source.PINS[k],
            "foreign historical data",
        )
    frozen = archive.load(raw, "attest364")
    same([frozen["nominees"], frozen["separate_engine_screen"]], [[2, 7], [None, None]])
    allrows = {}
    summaries = {}
    for version in (361, 363):
        rows = evaluate(raw, version)
        allrows[str(version)] = rows
        choices = [v for v in rows if v["program"] == frozen["nominees"][v["kind"]]]
        need(len(choices) == 112, "changed nominee")
        summaries[str(version)] = {
            "all": stats(rows),
            "choices": stats(choices),
            "by_arm": [
                [
                    stats([v for v in rows if v["kind"] == k and v["program"] == a])
                    for a in range(1, 9)
                ]
                for k in range(2)
            ],
            "vetoes": [v for v in choices if not v["won"]],
        }
    need(
        not summaries["361"]["vetoes"] and len(summaries["363"]["vetoes"]) == 6,
        "lost veto",
    )
    return {
        "version": 367,
        "observations": summaries,
        "evidence": sha(encode(allrows)),
        "counterfactual": "fixed_body_thread_charge",
        "cause": "unresolved",
        "separate_engine_screen": [None, None],
        "training_from_holdout": False,
        "adopt": False,
        "g2": False,
        "usd": 0,
    }, allrows
