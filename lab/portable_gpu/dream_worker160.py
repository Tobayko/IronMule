"""Reconcile observer windows, then test CPU clocks on model-free controls.

Thread CPU counters describe a worker. Durations from two workers are not
a partition of elapsed time. The scheduler channel is read outside the
timed interval and must never be subtracted from the wall clock.
"""

from ironmule._experience_store import encode, sha

from . import dream_factor115_memory as old
from .dream_match import need

TARGET = 40000000
MODES = ("empty", "separate", "sleep", "shared")


def partition(a, b):
    need(
        all(type(v) is int and v >= 0 for v in (*a, *b))
        and len(a) == len(b) == 2
        and a[0] < a[1]
        and b[0] < b[1],
        "invalid worker interval",
    )
    span = max(a[1], b[1]) - min(a[0], b[0])
    diff = min(a[1], b[1]) - max(a[0], b[0])
    both = max(0, diff)
    result = {
        "both": both,
        "only0": a[1] - a[0] - both,
        "only1": b[1] - b[0] - both,
        "neither": max(0, -diff),
    }
    need(
        min(result.values()) >= 0 and sum(result.values()) == span, "overlap accounting"
    )
    return result


def before_head(row):
    ns = old.gate.measure(row)
    ops = [partition(a[2:4], b[2:4]) for (a,), (b,) in row["ops"]]
    need(len(ops) == 6, "missing expert")
    report = {k: sum(op[k] for op in ops) for k in ops[0]}
    need(sum(report.values()) == ns["expert"], "expert envelope changed")
    report["other"] = ns["before_head"] - ns["expert"]
    need(report["other"] >= 0, "out of bounds")
    return report


def recheck(files):
    keys = ("stock115.json", "timed115.json", "summary115.json")
    need(all(sha(files[k]) == old.PINS[k] for k in keys), "unverified V115 material")
    stock, panel, report = [old.source.PARSE(files[k]) for k in keys]
    full = old.gate.assess(panel, stock["identity"], stock)
    need(encode(full) == encode(report) and full["next"] == "pause", "changed decision")
    records = panel["records"]
    claims = []
    for i, c in enumerate(report["contrasts"]):
        for slot in (0, 3, 6):
            trio = records[9 * i + slot : 9 * i + slot + 3]
            if i % 2:
                trio[0], trio[1] = trio[1], trio[0]
            m = trio[1]["mask"]
            prefix = c["arms"][m]["ns"]["before_head"]
            parts = [before_head(r) for r in trio]
            need(
                [x["mask"] for x in trio] == ["00", m, "00"]
                and all(x["case"] == c["case"] for x in trio)
                and [sum(x.values()) for x in parts] == prefix,
                "mismatched ordering",
            )
            diff = old.gate.bounds(prefix)
            cost = parts[1]["only0"] + parts[1]["only1"]
            claims.append(
                {
                    "case": c["case"],
                    "order": i % 2,
                    "mask": m,
                    "same_before_head": m == "01",
                    "ns": parts,
                    "difference": diff,
                    "after_removing_solo": [d - cost for d in diff],
                }
            )
    controls = [x for x in claims if x["same_before_head"]]
    need(len(controls) == 12, "negative control missing")
    return {
        "rows": claims,
        "runs": len(records),
        "operations": len(records) * 6,
        "negative_controls": len(controls),
        "behind_both": sum(x["difference"][0] > 0 for x in controls),
        "still_behind_both": sum(x["after_removing_solo"][0] > 0 for x in controls),
        "worker_cpu_measured": False,
        "intervention": "arithmetic_only_all_other_spans_fixed",
        "cause_confirmed": False,
        "training_labels": 0,
        "next": "pause",
    }


def decode(start, stop):
    need(
        len(start) == len(stop) == 8
        and all(type(v) is int for v in start + stop)
        and min(start[:7] + stop[:7]) >= 0
        and start[0] <= start[2] <= stop[0] <= stop[2],
        "invalid reading",
    )
    cpu = stop[1] - start[1]
    wall = [stop[0] - start[2], stop[2] - start[0]]
    aux = [y - x for x, y in zip(start[3:7], stop[3:7], strict=True)]
    queued = None if -1 in (start[7], stop[7]) else stop[7] - start[7]
    need(
        cpu >= 0
        and min(aux) >= 0
        and min(start[7], stop[7]) >= -1
        and (queued is None or queued >= 0),
        "nonmonotonic worker",
    )
    return {
        "wall_ns": wall,
        "cpu_ns": cpu,
        "voluntary": aux[0],
        "involuntary": aux[1],
        "minor": aux[2],
        "major": aux[3],
        "queued_ns": queued,
        "outer": [start[0], stop[2]],
        "cpu_excess_ns": max(0, cpu - wall[1]),
    }


def interval(pair):
    (l0, r0), (l1, r1) = [x["outer"] for x in pair]
    total = max(r0, r1) - min(l0, l1)
    cpus = [x["cpu_ns"] for x in pair]
    lower = max(0, sum(cpus) - total)
    upper = min(*cpus, max(0, min(r0, r1) - max(l0, l1)))
    ok = lower <= upper and all(x["cpu_excess_ns"] == 0 for x in pair)
    return {
        "workers": pair,
        "outer_span_ns": total,
        "sum_cpu_ns": sum(cpus),
        "wall_overlap_ns": max(0, min(r0, r1) - max(l0, l1)),
        "cpu_overlap_if_exact_ns": [lower, upper] if ok else None,
    }


def calibration(data):
    lines = [list(map(int, row.split())) for row in data.decode("ascii").splitlines()]
    need(len(lines) == 8 and all(len(r) == 20 for r in lines), "incomplete calibration")
    cores = [lines[i][2] for i in (0, 1)]
    need(0 <= cores[0] < cores[1], "no independent CPUs")
    results = {}
    cursor = 0
    for k, name in enumerate(MODES):
        pair = []
        for i in (0, 1):
            row = lines[2 * k + i]
            need(row[:3] == [k, i, cores[0 if k == 3 else i]], "test affinity")
            obs = decode(row[4:12], row[12:])
            busy = k > 0 and (k, i) != (2, 1)
            need(
                obs["outer"][0] >= cursor
                and 0 <= row[3] < 2**64
                and (busy and obs["cpu_ns"] >= TARGET or not busy and row[3] == 0),
                "bad trial",
            )
            pair.append(obs)
        cursor = max(r["outer"][1] for r in pair)
        results[name] = interval(pair)

    def queue(name):
        values = [obs["queued_ns"] for obs in results[name]["workers"]]
        return sum(values) if None not in values else None

    separate, shared = queue("separate"), queue("shared")
    sleep = results["sleep"]["workers"][1]
    lower = results["separate"]["cpu_overlap_if_exact_ns"]
    return {
        "controls": results,
        "both_compute_supported": bool(lower and lower[0] > 0),
        "sleep_detected": sleep["voluntary"] > 0
        and sleep["cpu_ns"] < TARGET // 10
        and sleep["wall_ns"][1] >= TARGET,
        "runnable_channel_supported": shared is not None
        and separate is not None
        and shared > max(separate, TARGET // 2)
        and all(x["involuntary"] > 0 for x in results["shared"]["workers"]),
        "serialized_clock_excess_ns": max(
            0, results["shared"]["sum_cpu_ns"] - results["shared"]["outer_span_ns"]
        ),
        "trial": "isolated_linux_workers",
        "model": False,
        "cause_confirmed": False,
        "scheduler_reconciled": False,
        "service_transfer": None,
        "performance_gain": None,
    }
