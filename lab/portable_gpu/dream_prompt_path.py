"""Recover per-request and per-operation wall budgets from the earlier CPU traces.

There are two distinct partitions. Wall time belongs to each physical
call only once. Each request also has a critical path through the same
time line. Never sum those paths to measure engine work.
"""

from collections import Counter
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_census337 as nodes
from . import dream_census337_check as audit
from . import dream_census339_memory as source
from .dream_match import need

FILES = ("attest338.json", *(f"wave336-timed-{i}.z" for i in range(len(audit.SPLIT))))
same = nodes.same


def _partition(record, index, summary):
    """Split all native graph time by operation. Check every original category."""
    wall, overlap, cpu, counts = Counter(), Counter(), Counter(), Counter()
    enclosing = Counter()
    for pos in range(index * nodes.COUNT, (index + 1) * nodes.COUNT):
        a, b = [w["graph"][pos] for w in record["workers"]]
        key = nodes.category(a)
        label = key if key != "other" else "op/" + a[0]
        common = max(0, min(a[10], b[10]) - max(a[9], b[9]))
        union = a[10] - a[9] + b[10] - b[9] - common
        need(0 <= common <= union, "overlapping worker time")
        enclosing[key] += union
        wall[label] += union
        overlap[label] += common
        cpu[label] += a[12] - a[11] + b[12] - b[11]
        counts[label] += 1
    for k in ("native_other", "wrapper"):
        enclosing[k] = wall[k] = summary["elapsed"][k]
    same(dict(enclosing), summary["elapsed"])
    same(sum(cpu.values()), sum(summary["cpu"].values()))
    same(sum(overlap.values()), sum(summary["two"].values()))
    return dict(wall), dict(overlap), dict(cpu), dict(counts)


def paths(record, case):
    sizes = audit.CASES[case]
    value = audit.measure(record, sizes, True, 1)
    first, finish = record["first"], record["finish"]
    stats = value["ns"]
    start, stop = record["run"]
    order, slots = audit.check.layout(sizes)
    calls = record["calls"]
    need(
        len(calls) == len(slots) == len(value["trace"]) and len(calls) > 1,
        "missing prefill",
    )
    book, weights, threads = Counter(), Counter(), Counter()
    clients = [None] * len(order)
    totals = Counter()
    hist = []
    prompt_ns = 0
    decode = calls[-1]["marks"]
    for i, (call, trace) in enumerate(zip(calls, value["trace"], strict=True)):
        entry, a, b, _, end = call["marks"]
        mode = "prefill/" if call["prefill"] else "decode/"
        wall, overlap, cpu, counts = _partition(record, i, trace)
        hist.append(
            {
                "slots": call["slots"],
                "rows": call["rows"],
                "latency": b - a,
                "graph": wall,
                "parallel": overlap,
                "cpu": cpu,
                "counts": counts,
            }
        )
        need(sum(wall.values()) == b - a, "nonexclusive operator")
        book.update({mode + k: v for k, v in wall.items()})
        weights.update({mode + k: v for k, v in overlap.items()})
        threads.update({mode + k: v for k, v in cpu.items()})
        if not call["prefill"]:
            continue
        prompt_ns += b - a
        totals.update(wall)
        for slot in call["slots"]:
            j = order[slot]
            need(clients[j] is None, "second prefill")
            elapsed = first[j] - start
            parts = [
                entry - start,
                a - entry,
                b - a,
                end - b,
                first[j] - end,
                decode[0] - first[j],
                decode[1] - decode[0],
                decode[2] - decode[1],
                decode[4] - decode[2],
                finish[j] - decode[4],
                stop - finish[j],
            ]
            need(
                min(parts) >= 0
                and sum(parts) == stats["wall"]
                and sum(parts[:5]) == elapsed == stats[f"first{j}"]
                and sum(parts[:10]) == stats[f"finish{j}"],
                "client phases",
            )
            clients[j] = {
                "request": j,
                "tokens": sizes[j],
                "wave": i,
                "parts": parts,
                "ttft_ns": elapsed,
                "before_ns": entry - start,
                "own_including_partner_ns": end - entry,
                "elapsed_work_before_first": dict(totals),
            }
    book["outer"] = value["outer"]
    book["probes"] = value["checks"]
    need(
        None not in clients
        and prompt_ns == stats["prefill"]
        and sum(book.values()) == stats["wall"]
        and sum(threads.values()) <= value["cpu"],
        "unreconciled wave",
    )
    return {
        "case": case,
        "work": dict(book),
        "parallel": dict(weights),
        "thread": dict(threads),
        "calls": hist,
        "clients": clients,
        "wall_ns": stats["wall"],
        "process_ns": value["cpu"],
    }


def aggregate(traces, prior):
    book, cpu, parallel = Counter(), Counter(), Counter()
    previous = Counter()
    for item in traces:
        book.update(item["work"])
        cpu.update(item["thread"])
        parallel.update(item["parallel"])
    for key, amount in book.items():
        name = key.removeprefix("prefill/")
        if name.startswith("op/"):
            name = "other"
        if name.startswith("decode/"):
            name = "decode"
        previous[name] += amount
    total = sum(book.values())
    same(dict(previous), prior["partition"])
    same(total, prior["wall_ns"])
    same(sum(x["process_ns"] for x in traces), prior["process_ns"])
    clients = [c for t in traces for c in t["clients"]]
    options = {}
    for key, ns in sorted(book.items()):
        row = {"ns": ns, "fraction": ns / total, "half_time_fraction": ns / (2 * total)}
        if key.startswith("prefill/"):
            f = key.removeprefix("prefill/")
            fractions = [
                c["elapsed_work_before_first"].get(f, 0) / (2 * c["ttft_ns"])
                for c in clients
            ]
            need(max(fractions) < 0.5, "future credit")
            row["half_time_fraction_ttft"] = [
                min(fractions),
                median(fractions),
                max(fractions),
            ]
        options[key] = row
    prefix = [x["before_ns"] / x["ttft_ns"] for x in clients]
    latest = [max(x["clients"], key=lambda c: c["ttft_ns"]) for x in traces]
    return {
        "wall_ns": total,
        "physical_waves": len(traces),
        "requests": len(clients),
        "operator_ns": dict(book),
        "parallel_ns": dict(parallel),
        "thread_ns": dict(cpu),
        "before_fraction": [min(prefix), median(prefix), max(prefix)],
        "last_client_before_fraction": median(
            c["before_ns"] / c["ttft_ns"] for c in latest
        ),
        "frozen_other_time": options,
    }


def diagnose(raw):
    need(all(sha(raw[k]) == source.PINS[k] for k in FILES), "different historical wave")
    earlier = source.audit.load(raw, "attest338")
    all_traces = {}
    for j, key in enumerate(FILES[1:]):
        doc = audit.unpack(raw[key])
        same([doc["index"], doc["stage"]], [j, "timed"])
        for i, g in zip(audit.SPLIT[j], doc["groups"], strict=True):
            same(g["sizes"], audit.CASES[i])
            same([v["mode"] for v in g["records"]], audit.SCHEDULE["timed"])
            need(i not in all_traces, "duplicate call")
            all_traces[i] = [paths(g["records"][k], i) for k in (1, 3)]
    groups = {}
    for name, cases in source.profile.SPLITS.items():
        group = [x for c in cases for x in all_traces[c]]
        groups[name] = aggregate(group, earlier["groups"][name])
    rows = [x for i in sorted(all_traces) for x in all_traces[i]]
    return {
        "groups": groups,
        "evidence": sha(encode(rows)),
        "clock": "prepared ids to engine return",
        "requests": sum(len(x["clients"]) for x in rows),
        "traces": len(rows),
        "calls": sum(len(x["calls"]) for x in rows),
        "nodes": sum(len(x["calls"]) * nodes.COUNT for x in rows),
        "adopt": False,
        "cause_confirmed": False,
        "g2": False,
        "usd": 0,
    }, rows
