"""Reduce paired graph clocks into exclusive elapsed intervals.

The CPU clock, per-thread work intervals and simultaneous child work are
separate views. No CPU time is subtracted from elapsed time.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_serving331_check as check
from .dream_match import need

SCHEMA = "fcfae79051146edf2ed0776cea3e0530e4f9b4f8e41bd27123202db490fcc2db"
COUNT = 227
TYPES = ("small", "tiled", "together")
same = check.same


def intervals(events):
    """Split the union of two ordered worker streams by live path membership."""
    active = [0, 0]
    totals = Counter()
    previous = None
    for at, tag, change in sorted(events):
        if previous is not None and any(active):
            key = "together" if all(active) else TYPES[int(bool(active[1]))]
            totals[key] += at - previous
        active[tag] += change
        need(min(active) >= 0 and sum(active) <= 2, "impossible concurrency")
        previous = at
    need(not any(active), "unclosed expert time")
    return totals


def experts(pair, workers):
    before, after = pair[0][13:15]
    need(0 <= before < after <= before + 256, "expert ledger window")
    cols = pair[0][5]
    events, signature = [], []
    work = Counter()
    last, seen, members = [n[9] for n in pair], -1, 0
    for i in range(before, after):
        pieces = [w["pieces"][i] for w in workers]
        for j, p in enumerate(pieces):
            need(
                type(p) is list
                and len(p) == 6
                and all(type(x) is int and 0 <= x < 2**63 for x in p)
                and last[j] <= p[4] < p[5] <= pair[j][10],
                "non-nested expert",
            )
            last[j] = p[5]
            events.extend(((p[4], p[2], 1), (p[5], p[2], -1)))
        a, b = pieces
        same(a[:3], b[:3])
        expert, n, tiled = a[:3]
        need(
            seen < expert < 256
            and 0 < n <= cols
            and tiled == int(n >= 8)
            and a[3] + b[3] == (0 if tiled else n * 2048),
            "assignment, tiled dispatch or fallback coverage",
        )
        work[TYPES[tiled]] += n
        seen = expert
        members += n
        signature.append([expert, n, tiled])
    need(members == 8 * cols, "missing or repeated expert row")
    return intervals(events), work, signature


def category(node):
    op, dtype, k, m, n, r, _, fused, route = node[:9]
    if op == "MUL_MAT_ID":
        need(n == 8 and not fused, "expert shape")
        if dtype == "q4_K":
            need((k, m, route) == (2048, 512, 1), "gate or up")
            return "gate_up"
        need(dtype == "q5_K" and (k, m, route) == (512, 2048, 0), "down")
        return "down"
    if op != "MUL_MAT":
        return "other"
    need(not fused and r == 1, "unexpected matrix layout")
    if dtype == "q8_0":
        need(route == (4 if n > 1 else 5), "unverified quantized SGEMM")
        return f"dense_{k}_{m}"
    if dtype == "q6_K":
        need((k, m) == (2048, 248320) and route in (2, 5), "head")
        return "head"
    need(
        dtype == "f32"
        and k == 2048
        and m in (1, 256)
        and route == (3 if m == 256 and n > 1 else 5),
        "unknown matrix",
    )
    return "float"


def expected_shapes(rows, outputs):
    shapes = Counter()
    for k, m, count in (
        (2048, 8192, 4),
        (4096, 2048, 4),
        (2048, 4096, 3),
        (2048, 512, 8),
        (2048, 32, 6),
        (512, 2048, 3),
    ):
        shapes[f"dense_{k}_{m}", rows] += count
    shapes["dense_2048_512", outputs] += 2
    shapes["dense_512_2048", outputs] += 1
    for size, count in ((rows, 3), (outputs, 1)):
        shapes["down", size] += count
        shapes["gate_up", size] += 2 * count
        shapes["float", size] += 2 * count
    shapes["head", outputs] += 1
    return shapes


def graph(workers, call, index, state):
    """Require the full graph and both workers for this model revision."""
    start, stop, cpu0, cpu1 = call["window"]
    first = index * COUNT
    same(call["fence"], [first + COUNT] * 2)
    previous = start
    clocks, cpu, shapes, routed, children = (Counter() for _ in range(5))
    overlap, solo = Counter(), Counter()
    paths, topology, assignment = [], [], []
    grouped_index = 0
    for pos in range(first, first + COUNT):
        pair = [w["graph"][pos] for w in workers]
        for j, node in enumerate(pair):
            need(
                type(node) is list
                and len(node) == 15
                and type(node[0]) is str
                and type(node[1]) is str
                and all(type(v) is int and 0 <= v < 2**63 for v in node[2:]),
                "graph record",
            )
            begin, end, a, b, offset, limit = node[9:]
            need(
                previous <= begin < end <= stop
                and state["cpu"][j] <= a < b
                and (j != 0 or cpu0 <= a < b <= cpu1)
                and state["cursor"][j] == offset <= limit <= len(workers[j]["pieces"]),
                "graph order, CPU or child cursor",
            )
            state["cpu"][j] = b
            state["cursor"][j] = limit
        x, y = pair
        same(x[:9], y[:9])
        same(x[13:], y[13:])
        key = category(x)
        if key != "other":
            shapes[key, x[5] if x[0] == "MUL_MAT_ID" else x[4]] += 1
        topology.append(x[:2] + x[6:8])
        paths.append(x[:9])
        previous = max(x[10], y[10])
        common = max(0, min(x[10], y[10]) - max(x[9], y[9]))
        work = x[10] - x[9] + y[10] - y[9]
        overlap[key] += common
        solo[key] += work - common * 2
        clocks[key] += work - common
        cpu[key] += x[12] - x[11] + y[12] - y[11]
        if key == "down":
            spans, loads, membership = experts(pair, workers)
            need(sum(spans.values()) <= work - common, "expert time exceeds parent")
            children.update(spans)
            routed.update(loads)
            assignment.append(membership)
        else:
            need(x[13] == x[14], "misplaced expert events")
        if key == "gate_up" and call["ops"] and grouped_index < 6:
            for j, op in enumerate(pair):
                trace = call["ops"][grouped_index][j][0]
                need(
                    op[9] <= trace[1] < trace[3] <= op[10]
                    and op[11] <= trace[11] < trace[12] <= op[12],
                    "grouped arithmetic outside graph node",
                )
            grouped_index += 1
    need(sha(encode(topology)) == SCHEMA, "graph topology changed")
    need(shapes == expected_shapes(call["rows"], len(call["slots"])), "matrix coverage")
    need(grouped_index == len(call["ops"]), "missing grouped projection")
    need(
        clocks == overlap + solo
        and sum(clocks.values()) <= stop - start
        and sum(children.values()) <= clocks["down"],
        "duplicated wall charge",
    )
    clocks["native_other"] = stop - start - sum(clocks.values())
    return {
        "elapsed": dict(clocks),
        "two": dict(overlap),
        "one": dict(solo),
        "cpu": dict(cpu),
        "down": dict(children),
        "routed": dict(routed),
        "pattern": sha(encode([paths, assignment])),
    }
