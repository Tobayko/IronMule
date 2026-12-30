"""Conservative CPU-clock diagnostics on the fixed V113 pair archive only."""

from collections import Counter
from itertools import pairwise
from statistics import median

from . import dream_residual116_graph as history
from .dream_match import need

PHASES = ("node", "boundary", "transition")
STATES = (
    "two_nodes",
    "two_boundaries",
    "node_boundary",
    "transition",
    "bracket",
    "outside",
)
PHASE_COUNT = 57


def bound(samples):
    """Bound uncharged duration, assuming monotonic wall minus per-thread CPU.

    The unknown wall timestamp at a CPU read is bracketed. Subtract the
    corresponding CPU read from each endpoint. A running maximum of lower
    endpoints is the earliest feasible nondecreasing trajectory. The lowest
    upper endpoint limits the initial value for the minimum possible change.
    """
    need(len(samples) >= 2, "missing clock pair")
    first = highest = limit = None
    previous = charge = 0
    for sample in samples:
        need(
            len(sample) == 3 and all(type(t) is int and t > 0 for t in sample),
            "invalid stamps",
        )
        left, cpu, right = sample
        need(previous <= left <= right and charge <= cpu, "reversed clocks")
        lo, hi = left - cpu, right - cpu
        if first is None:
            first = highest = lo
            limit = hi
        highest = max(highest, lo)
        limit = min(limit, hi)
        need(highest <= hi, "inconsistent CPU charge")
        charge, previous = cpu, right
    return [max(0, highest - limit), hi - first]


def stamps(lane):
    return [t[k : k + 3] for t in lane for k in (0, 3, 6)]


def intervals(lane, left, right):
    """Disjoint, certain wall interiors. Retain all bracketed and unobserved edges."""
    previous = left
    status = "outside"
    result = []
    for t in lane:
        need(len(t) == 9 and previous <= t[0] and t[8] <= right, "out of window")
        result.append((previous, t[0], status))
        for k, phase in ((0, "node"), (3, "boundary"), (6, "transition")):
            result.append((t[k], t[k + 2], "bracket"))
            if k != 6:
                result.append((t[k + 2], t[k + 3], phase))
        previous = t[8]
        status = "transition"
    result.append((previous, right, "outside"))
    need(all(a <= b for a, b, _ in result), "inverted window")
    return result


def joint(lanes, left, right):
    """A two-way merge counts elapsed wall time once, never summing workers."""
    first, second = (intervals(lane, left, right) for lane in lanes)
    totals = Counter(dict.fromkeys(STATES, 0))
    i = j = 0
    while i < len(first) and j < len(second):
        a, b, u = first[i]
        c, d, v = second[j]
        size = min(b, d) - max(a, c)
        if size > 0:
            if "outside" in (u, v):
                label = "outside"
            elif "bracket" in (u, v):
                label = "bracket"
            elif "transition" in (u, v):
                label = "transition"
            elif u == v:
                label = "two_nodes" if u == "node" else "two_boundaries"
            else:
                label = "node_boundary"
            totals[label] += size
        i += int(b <= d)
        j += int(d <= b)
    need(totals.total() == right - left, "lost wall time")
    return dict(totals)


def worker(lane, width):
    samples = stamps(lane)
    uncharged = bound(samples)
    cpu = Counter(dict.fromkeys(PHASES, 0))
    for j, (x, y) in enumerate(pairwise(samples)):
        cpu[PHASES[j % 3]] += y[1] - x[1]
    total = samples[-1][1] - samples[0][1]
    need(
        total == cpu.total() and 0 <= uncharged[0] <= uncharged[1] <= width - total,
        "clock partition",
    )
    return {
        "cpu_ns": dict(cpu),
        "charge_ns": total,
        "uncharged_ns": uncharged,
        "including_edges_upper_ns": width - total,
    }


def account(row, known):
    for lane in zip(*(node[1:] for node in row["graph"]), strict=True):
        bound(stamps(lane))
    gaps = []
    for prev, nxt in pairwise(row["ops"]):
        left = max(lane[0][3] for lane in prev)
        right = min(lane[0][2] for lane in nxt)
        full = [
            (x, y)
            for _, x, y in row["graph"]
            if left <= min(x[0], y[0]) and max(x[8], y[8]) <= right
        ]
        lanes = [list(lane) for lane in zip(*full, strict=True)] if full else [[], []]
        totals = joint(lanes, left, right)
        gaps.append(
            {
                "ns": right - left,
                "nodes": len(full),
                "joint_ns": totals,
                "threads": [worker(lane, right - left) for lane in lanes]
                if full
                else [],
            }
        )
    need(
        [g["nodes"] for g in gaps] == [0, PHASE_COUNT, 0, PHASE_COUNT, 0]
        and sum(g["ns"] for g in gaps) == known["interval_ns"]
        and all(
            g["ns"] == sum(k.values())
            for g, k in zip(gaps, known["gaps_ns"], strict=True)
        ),
        "changed window census",
    )
    joint_ns = {k: sum(g["joint_ns"][k] for g in gaps) for k in STATES}
    charge = [
        sum(g["threads"][i]["charge_ns"] for g in gaps if g["threads"])
        for i in range(2)
    ]
    width = known["interval_ns"]
    return {
        "case": row["case"],
        "mode": row["mode"],
        "gaps": gaps,
        "ns": width,
        "joint_ns": joint_ns,
        "charge_ns": charge,
        "uncharged_upper_ns": [width - v for v in charge],
    }


def direction(a, b, c):
    return int(b > max(a, c)) - int(b < min(a, c))


def compare(rows):
    need(len(rows) == 30, "missing order")
    contrasts = []
    for base in range(0, len(rows), 6):
        for i, j, k in ((0, 1, 2), (4, 3, 5)):
            a, b, c = (rows[base + t] for t in (i, j, k))
            need(
                a["case"] == b["case"] == c["case"]
                and [a["mode"], b["mode"], c["mode"]] == [5, 3, 5],
                "mismatched order",
            )
            total = [r["ns"] for r in (a, b, c)]
            differences = []
            for ref in (a, c):
                delta = {
                    key: b["joint_ns"][key] - ref["joint_ns"][key] for key in STATES
                }
                need(
                    sum(delta.values()) == b["ns"] - ref["ns"], "incomplete comparison"
                )
                differences.append(delta)
            contrasts.append(
                {
                    "case": a["case"],
                    "direction": int(i > j),
                    "interval_ns": total,
                    "sign": direction(*total),
                    "joint_delta_ns": differences,
                }
            )
    return contrasts


def audit(raw, lesson):
    archive = history.audit(raw, lesson)
    panel = history.archive.source.PARSE(raw)
    rows = [
        account(row, known)
        for row, known in zip(panel["records"], archive["rows"], strict=True)
    ]
    contrasts = compare(rows)
    groups = {}
    for mode in (3, 5):
        group = [r for r in rows if r["mode"] == mode]
        intervals = [g for r in group for g in r["gaps"] if g["threads"]]
        threads = [w for g in intervals for w in g["threads"]]
        groups[str(mode)] = {
            "rows": len(group),
            "thread_spans": len(threads),
            "median_window_fraction": {
                k: median(r["joint_ns"][k] / r["ns"] for r in group) for k in STATES
            },
            "median_charge_fraction": median(
                w["charge_ns"] / g["ns"] for g in intervals for w in g["threads"]
            ),
            "median_cpu_fraction": {
                k: median(w["cpu_ns"][k] / w["charge_ns"] for w in threads)
                for k in PHASES
            },
            "max_interior_uncharged_ns": max(w["uncharged_ns"][1] for w in threads),
            "median_interior_uncharged_ns": [
                median(w["uncharged_ns"][i] for w in threads) for i in (0, 1)
            ],
            "max_all_gaps_uncharged_fraction": max(
                max(r["uncharged_upper_ns"]) / r["ns"] for r in group
            ),
        }
    return {
        "groups": groups,
        "source": archive["source"],
        "rows": rows,
        "contrasts": contrasts,
        "order_reversals": sum(
            a["sign"] * b["sign"] == -1
            for a, b in zip(contrasts[::2], contrasts[1::2], strict=True)
        ),
        "measured_version": 113,
        "transfer": None,
        "cause_confirmed": False,
        "next": "pause",
        **history.archive.p.plan.DENY,
    }
