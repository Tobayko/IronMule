"""Prioritize the next compute intervention from nested, verified CPU spans."""

import math
from collections import Counter
from statistics import median

from . import dream_census337_archive as audit
from .dream_match import need

SPLITS = {
    "search": tuple(range(8)),
    "holdout": tuple(range(8, 14)),
    "all": tuple(range(14)),
    "55": (0, 4, 10),
    "149": (3, 11),
    "55_26": (2, 6),
    "new_lengths": (5, 7, 12),
    "four": (8,),
    "eight": (9,),
    "sixteen": (13,),
}
# Only independent time in small expert windows may be credited to that
# path. Do not rank it alongside its inclusive parent.
DIRECT = ("dense_2048_8192", "dense_2048_4096", "dense_4096_2048")
PROSPECTS = (
    *DIRECT,
    "dense_2048_512",
    "dense_2048_32",
    "dense_512_2048",
    "float",
    "head",
    "gate_up",
    "small",
    "tiled",
)


def distribution(values):
    ordered = sorted(values)
    need(bool(ordered) and all(math.isfinite(x) for x in ordered), "missing sample")
    return {
        "minimum": ordered[0],
        "median": median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "maximum": ordered[-1],
    }


def partition(measurement):
    """The elapsed ledger is an exact partition, including the final decode."""
    ns = measurement["ns"]
    trace = measurement["trace"]
    need(len(trace) >= 2, "missing prefill or decode")
    views = {}
    for k in ("elapsed", "one", "two", "cpu", "down", "routed"):
        values = Counter()
        for call in trace[:-1]:
            values.update(call[k])
        views[k] = dict(values)
    prompt = views["elapsed"]
    decode = trace[-1]["elapsed"]
    complete = {
        **prompt,
        "decode": sum(decode.values()),
        "probes": measurement["checks"],
        "outer": measurement["outer"],
    }
    need(
        sum(complete.values()) == ns["wall"]
        and sum(prompt.values()) == ns["prefill"]
        and sum(views["down"].values()) <= prompt["down"],
        "double attribution",
    )
    return complete, views


def potential(measurement, key):
    """Bound each client's savings at delivery by already finished work only."""
    ns = measurement["ns"]
    n = len(measurement["trace"][-1]["slots"])
    total = 0
    before = [None] * n
    for call in measurement["trace"][:-1]:
        if key in ("small", "tiled"):
            total += call["down"].get(key, 0)
        elif key == "large_dense":
            total += sum(call["elapsed"][shape] for shape in DIRECT)
        else:
            total += call["elapsed"][key]
        for s in call["slots"]:
            need(before[s] is None, "second delivery")
            before[s] = total
    need(None not in before and total < ns["first"] <= ns["wall"], "causal bound")
    return total, before


def statistics(data, parent, index):
    measured = []
    spread = []
    rows = []
    compare = []
    for i in index:
        values = data[i]
        need(len(values) == 6, "missing order")
        for a, b, aa in ((0, 1, 2), (4, 3, 5)):
            pair = [values[a]["ns"]["wall"], values[aa]["ns"]["wall"]]
            value = values[b]
            measured.append(value)
            spread.append(max(pair) / min(pair) - 1)
            compare.append(value["ns"]["wall"] / min(pair) - 1)
            rows.extend(pair)
    wall = sum(v["ns"]["wall"] for v in measured)
    prompt = sum(v["ns"]["prefill"] for v in measured)
    complete = Counter()
    child = Counter()
    routed = Counter()
    worker = Counter()
    plan = {}
    for v in measured:
        row, parts = partition(v)
        complete.update(row)
        child.update(parts["down"])
        routed.update(parts["routed"])
        worker.update({k: sum(parts[k].values()) for k in ("cpu", "one", "two")})
    need(sum(complete.values()) == wall, "summed wall")
    for key in (*PROSPECTS, "large_dense"):
        rank = []
        share = []
        for i in index:
            order, _ = audit.panel.check.layout(audit.panel.CASES[i])
            for v in (data[i][1], data[i][3]):
                total, amounts = potential(v, key)
                rank.append(total)
                for s, t in enumerate(amounts):
                    original = order[s]
                    latency = v["ns"]["first" + str(original)]
                    need(0 <= t < latency, "future work credited to client")
                    share.append(t / latency / 2)
        plan[key] = {
            "elapsed_ns": sum(rank),
            "max_wall_fraction": sum(rank) / wall,
            "if_twice_wall": sum(rank) / wall / 2,
            "if_twice_prompt": sum(rank) / prompt / 2,
            "if_twice_first": distribution(share),
        }
    order = sorted(PROSPECTS, key=lambda k: (-plan[k]["elapsed_ns"], k))
    need(sum(plan[k]["elapsed_ns"] for k in order) <= prompt, "candidate overlap")
    return {
        "traces": len(measured),
        "wall_ns": wall,
        "process_ns": sum(v["cpu"] for v in measured),
        "untraced_wall_ns": sum(rows),
        "parent_wall_ns": sum(parent[i][0]["ns"]["wall"] for i in index),
        "prefill_ns": prompt,
        "partition": dict(complete),
        "prefill_workers": dict(worker),
        "down_only": dict(child),
        "assignments": dict(routed),
        "clock_cost_against_faster_control": distribution(compare),
        "control_spread": distribution(spread),
        "scenario": plan,
        "rank": order,
    }


def diagnose(raw):
    q, parent, data, resources = audit.evidence(raw, True)
    groups = {k: statistics(data, parent, v) for k, v in SPLITS.items()}
    prediction = groups["search"]["rank"][0]
    corroborated = groups["holdout"]["rank"][0] == prediction
    gap = min(
        groups[group]["scenario"][prediction]["if_twice_wall"]
        for group in ("55", "sixteen")
    )
    resources.update(
        timed_wall_ns=sum(r["ns"]["wall"] for rows in data.values() for r in rows),
        timed_process_ns=sum(r["cpu"] for rows in data.values() for r in rows),
        prefill_nodes=sum(
            len(row["trace"][:-1]) * 227 for rows in data.values() for row in rows
        ),
        decode_nodes=groups["all"]["traces"] * 227,
    )
    return {
        "study": "census338",
        "qualification": q["checked"],
        "groups": groups,
        "prediction": prediction,
        "confirmed_on_other_workloads": corroborated,
        "minimum_half_time_effect_under_assumption": gap,
        "next": prediction if corroborated and gap > 0 else "pause",
        "resource": resources,
        "adopt": False,
        "cause_confirmed": False,
        "hardware_limit": False,
        "g2": False,
        "usd": 0,
    }
