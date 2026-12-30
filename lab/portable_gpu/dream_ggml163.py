"""Diagnose the preparation split. Never convert these controls to serving labels."""

from . import dream_ggml162 as trace
from .dream_match import need


def overlap(pair):
    """Bounds for simultaneous CPU use *inside* the archived timing edges.

    The thread CPU reading may occur anywhere in its monotonic bracket.
    Subtract the largest possible work outside the original evaluate interval
    before applying inclusion-exclusion. CPU time does not measure FLOPs.
    """
    starts, stops = [], []
    lower = 0
    upper = []
    for d in pair:
        start, stop = d["start"], d["stop"]
        x, y = d["samples"][4:6]
        need(x[2] <= start < stop <= y[0], "evaluation edges")
        if not trace.clock_valid([x, y]):
            return None
        cpu = y[1] - x[1]
        lower += max(0, cpu - (start - x[0]) - (y[2] - stop))
        upper.append(min(cpu, stop - start))
        starts.append(start)
        stops.append(stop)
    result = [
        max(0, lower - (max(stops) - min(starts))),
        min(*upper, max(0, min(stops) - max(starts))),
    ]
    need(result[0] <= result[1], "inconsistent overlap")
    return result


def summarize(row):
    result = {k: v for k, v in row.items() if k != "data"}
    if not row["kind"]:
        return result
    lanes = row["data"]
    d = trace.detail(row)
    result.update(d["wall"])
    for key in ("prepare_barrier", "quant", "finish_barrier"):
        for i in range(2):
            result[key + str(i)] = sum(x[key][i] for x in d["nodes"])
    good = all(
        trace.clock_valid([s for o in lane for s in o["samples"]]) for lane in lanes
    )
    result["clock_feasible"] = good
    result["overlap"] = None
    result["off_cpu"] = None
    if good:
        intervals = [overlap(pair) for pair in list(zip(*lanes, strict=True))[:6]]
        result["overlap"] = [sum(bounds[j] for bounds in intervals) for j in (0, 1)]
        result["off_cpu"] = [x["uncharged_eval"] for x in d["nodes"]]
        need(result["overlap"][1] <= result["evaluate"], "cross-node double count")
    result["second_barrier"] = d["nodes"][1]["finish_barrier"]
    return result


def contrast(group, alternative, keys):
    """Use both preassigned orders. A tie is never a win."""
    need(
        len(group) == 6
        and [v["kind"] for v in group]
        == [
            alternative - 1 if alternative == 3 else 0,
            alternative,
            2 if alternative == 3 else 0,
            alternative,
            2 if alternative == 3 else 0,
            2 if alternative == 3 else 0,
        ],
        "wrong controls",
    )
    need(
        len({row["seed"] for row in group}) == 1
        and [r["trial"] for r in group]
        == list(range(group[0]["trial"], group[0]["trial"] + 6)),
        "mixed experiment",
    )
    result = []
    for order, slots in zip(("A-B-AA", "B-A-AA"), ((0, 1, 2), (4, 3, 5)), strict=True):
        a, b, aa = [group[i] for i in slots]
        outcomes = {}
        for key in keys:
            x, y, z = a[key], b[key], aa[key]
            outcomes[key] = {
                "a_b_aa": [x, y, z],
                "delta": [y - max(x, z), y - min(x, z)],
                "passes": y < min(x, z),
                "control_spread": abs(x - z),
            }
        result.append(
            {
                "width": b["width"],
                "seed": b["seed"],
                "order": order,
                "tickets": [a["ticket"], b["ticket"], aa["ticket"]],
                "metrics": outcomes,
            }
        )
    return result


def pulse(trio, who):
    need(len(trio) == 3 and [r["kind"] for r in trio] == [1, 4 + who, 1], "wrong pulse")
    _a, b, _c = trio
    off = b["off_cpu"]
    lower = off[1][who][0] if off is not None else None
    other = 1 - who
    peer = [row["second_barrier"][other] for row in trio]
    return {
        "lane": who,
        "uncharged_lower": lower,
        "peer": peer,
        "clock_check": lower is not None and lower >= 10000000,
        "barrier_check": peer[1] > max(peer[0], peer[2]),
    }


KEYS = (
    "wall",
    "prepare",
    "sync",
    "evaluate",
    "post",
    "other",
    "prepare_barrier0",
    "prepare_barrier1",
    "quant0",
    "quant1",
    "finish_barrier0",
    "finish_barrier1",
)


def learn(contrasts, probes):
    """Update an experiment diagnosis with strict, separate directional tests."""
    need(len(contrasts) == 6 and len(probes) == 2, "incomplete diagnosis")
    hits = {key: sum(c["metrics"][key]["passes"] for c in contrasts) for key in KEYS}
    conflicts = []
    for c in contrasts:
        m = c["metrics"]
        # Does even the smallest favorable graph delta exceed the entire
        # preparation envelope of its corresponding faster control?
        for i in (0, 2):
            wall = m["wall"]["a_b_aa"]
            prep = m["prepare"]["a_b_aa"]
            if wall[i] - wall[1] > prep[i]:
                conflicts.append(
                    [c["seed"], c["order"], i, wall[i] - wall[1] - prep[i]]
                )
    supported = all(p["clock_check"] and p["barrier_check"] for p in probes)
    if not supported:
        direction = "inspect_clock_controls"
    elif hits["prepare_barrier1"] < 6:
        direction = "inspect_worker_handoff"
    elif hits["prepare"] < 6 or hits["wall"] < 6 or conflicts:
        direction = "isolate_expert_cpu_cost_with_fixed_inputs"
    else:
        direction = "independent_observer_review"
    return {
        "strict_counts": hits,
        "pulse_controls": supported,
        "excess_beyond_free_preparation": conflicts,
        "consistent_preparation": hits["prepare"] == hits["prepare_barrier1"] == 6,
        "direction": direction,
        "causal_scope": "synthetic_ownership_change_only",
        "model_effect": None,
        "performance_gain": None,
        "training_labels": 0,
        "adopt": False,
        "repeat": False,
        "next": "pause",
    }


def audit(raw):
    rows = [summarize(r) for r in trace.parse(raw, "ablation")]
    contrasts = []
    probes = []
    costs = {"full": [], "clocks": []}
    primary = []
    for seed, n in trace.FRESH:
        g = [row for row in rows if row["seed"] == seed]
        primary.extend(g[1:7])
        contrasts.extend(contrast(g[1:7], 3, KEYS))
        for i, name in enumerate(costs):
            costs[name].extend(contrast(g[7 + i * 6 : 13 + i * 6], i + 1, ("wall",)))
        if n == 110:
            probes.extend([pulse(g[19:22], 0), pulse(g[22:25], 1)])
    need(len(rows) == 63 and len(primary) == 18, "missing comparison")
    observed = [row for row in rows if row["kind"]]
    baseline = [r for r in observed if r["kind"] in (1, 2) and r["clock_feasible"]]
    flags = [
        [r["ticket"], j, i]
        for r in baseline
        for j, pair in enumerate(r["off_cpu"])
        for i, d in enumerate(pair)
        if d[0] >= 10000000
    ]
    return {
        "rows": rows,
        "primary": contrasts,
        "calibration": probes,
        "observer_cost": costs,
        "unmodified_clock_windows": len(baseline) * 12,
        "unmodified_above_10ms": flags,
        "clock_conflicts": [r["ticket"] for r in observed if not r["clock_feasible"]],
        "decision": learn(contrasts, probes),
    }
