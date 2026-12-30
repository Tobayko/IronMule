"""Independent assignment of two GGML timelines to a validated engine wave.

The old operator clocks are retained at their original boundaries. Their
points of observation often lie strictly inside the enclosing graph node.
"""

from collections import Counter

from ironmule import native_timeline as ledger
from ironmule._experience_store import encode, sha

from . import dream_census337 as census
from .dream_match import need

same = census.same
WIDTH = census.COUNT
FAMILIES = ("first", "remaining", "down", "grouped")


def pair(label, rows):
    return ledger.Pair(label, tuple(ledger.Mark(*x) for x in rows))


def _work(node):
    name = census.category(node)
    if name == "other":
        return "op_" + node[0]
    if name == "float":
        return "float_" + str(node[3])
    return name


def _index(workers, calls):
    need(
        type(workers) is list and len(workers) == 2 and 2 <= len(calls) <= 17,
        "missing workers",
    )
    for item in workers:
        same(sorted(item), ["edges", "graph"])
        need(
            type(item["graph"]) is list
            and len(item["graph"]) == WIDTH * len(calls)
            and type(item["edges"]) is list
            and WIDTH * len(calls) <= len(item["edges"]) <= 65536,
            "graph capacity",
        )
    a, b = workers
    need(len(a["edges"]) == len(b["edges"]), "partial synchronization")
    by_graph = [[] for _ in calls]
    previous = -1
    terminal = False
    for u, v in zip(a["edges"], b["edges"], strict=True):
        need(
            all(
                type(row) is list
                and len(row) == 6
                and all(type(x) is int and 0 <= x < 2**63 for x in row)
                for row in (u, v)
            ),
            "edge fields",
        )
        same(u[:2], v[:2])
        cursor, phase = u[:2]
        slot, pos = divmod(cursor, WIDTH)
        need(
            previous <= cursor < len(calls) * WIDTH
            and phase in (0, 1, 2)
            and (not terminal or cursor > previous),
            "edge position",
        )
        need(phase == 0 or (phase == 2) == (pos == WIDTH - 1), "terminal position")
        by_graph[slot].append(
            ledger.Sync(
                pos,
                phase != 0,
                pair(("inner", "node", "terminal")[phase], (u[2:], v[2:])),
            )
        )
        terminal = phase == 2
        previous = cursor
    for group in by_graph:
        need(group and group[-1].waits.name == "terminal", "missing terminal")
    return by_graph


def _inner(node, call, grouped):
    """Count the original inner fences, independently of either trace.

    The custom Q4 path adds four fences. The V355 first-stage Q8
    projection adds two and its down path adds three, only in prefill.
    Both paths through flash attention execute one barrier.
    """
    category = census.category(node)
    if category == "other":
        return int(node[0] in ("GATED_DELTA_NET", "FLASH_ATTN_EXT"))
    if category == "float":
        return 2 if node[8] == 3 else 1
    if category == "head":
        need(
            node[8] == (2 if node[4] >= 8 else 5),
            "head route inconsistent with column count",
        )
    if not call["prefill"]:
        return 1
    if category == "dense_2048_8192":
        return 3
    if category == "down":
        return 4
    if category == "gate_up" and grouped < len(call["ops"]):
        return 5
    return 1


def _nodes(workers, call, index):
    i = index * WIDTH
    topology = []
    categories = []
    shape = Counter()
    nodes = []
    routes = []
    expected = []
    grouped = 0
    for j in range(i, i + WIDTH):
        pair_rows = [w["graph"][j] for w in workers]
        for x in pair_rows:
            need(
                type(x) is list
                and len(x) == 14
                and all(type(t) is str and t and t.isascii() for t in x[:2])
                and all(type(v) is int and 0 <= v < 2**63 for v in x[2:])
                and x[9] == index
                and x[8] <= 5,
                "operator fields",
            )
        x, y = pair_rows
        same(x[:10], y[:10])
        name = census.category(x)
        if name != "other":
            shape[name, x[5] if x[0] == "MUL_MAT_ID" else x[4]] += 1
        else:
            need(x[8] == 0, "unexpected extra route")
        expected.append(_inner(x, call, grouped))
        grouped += int(name == "gate_up")
        categories.append(name)
        routes.append(x[:9])
        topology.append(x[:2] + x[6:8])
        nodes.append(pair(_work(x), (x[10:], y[10:])))
    need(sha(encode(topology)) == census.SCHEMA, "graph topology")
    need(
        shape == census.expected_shapes(call["rows"], len(call["slots"])),
        "operator dimensions",
    )
    return tuple(nodes), categories, sha(encode(routes)), expected


def _covered(nodes, categories, call, dense, sparse):
    """Match both wall *and* CPU spans, by lane, to exactly one physical parent."""
    projected = []
    occupied = set()

    def assign(category, position, rows, name):
        parents = [j for j, k in enumerate(categories) if k == category]
        need(0 <= position < len(parents), "missing operator")
        j = parents[position]
        op = nodes[j]
        child = pair(name, rows)
        need(
            j not in occupied
            and all(p.contains(c) for p, c in zip(op.lanes, child.lanes, strict=True)),
            "child clock escaped physical operator",
        )
        occupied.add(j)
        projected.append((child.start, child.stop, j, name))

    for j in range(4):
        rows = [dense[k] for k in (j, j + 4)]
        assign(
            "dense_2048_8192",
            j,
            [(a[0], a[3], a[4], a[5]) for a in rows],
            "remaining" if j else "first",
        )
        rows = [sparse[k] for k in (j, j + 4)]
        assign("down", j, [(a[0], a[2], a[3], a[4]) for a in rows], "down")
    need(len(call["ops"]) == (6 if call["rows"] <= 128 else 0), "grouped coverage")
    for j, op in enumerate(call["ops"]):
        assign(
            "gate_up",
            j,
            [(r[0][1], r[0][3], r[0][11], r[0][12]) for r in op],
            "grouped",
        )
    return tuple(sorted(projected))


def account(trial, workers, metrics):
    """Consume only a trial already replayed by dream_equal428_verify."""
    need(trial["arm"] in ("both", "bundle"), "unmeasured nested paths")
    wave = trial["wave"]
    calls = wave["calls"]
    edges = _index(workers, calls)
    residual = Counter()
    records = []
    charged = 0
    last = [0, 0]
    for i, call in enumerate(calls):
        left, right, c0, c1 = call["window"]
        nodes, categories, signature, expected = _nodes(workers, call, i)
        fences = tuple(edges[i])
        for t in range(2):
            lo = nodes[0].lanes[t].cpu_in
            hi = fences[-1].waits.lanes[t].cpu_out
            need(
                last[t] <= lo < hi and (t != 0 or c0 <= lo < hi <= c1),
                "worker CPU order",
            )
            last[t] = hi
        covered = ()
        if call["prefill"]:
            covered = _covered(
                nodes,
                categories,
                call,
                trial["dense"][i]["ledger"],
                trial["sparse"][i]["ledger"],
            )
        evidence = ledger.analyze(left, right, nodes, fences, covered=covered)
        charged += sum(evidence["cpu_ns"].values())
        if call["prefill"]:
            residual.update(evidence["families_ns"])
        histogram = Counter(f.ordinal for f in fences if not f.between)
        counts = [histogram[j] for j in range(WIDTH)]
        need(counts == expected, "lost or added inner barriers")
        records.append(
            {
                **evidence,
                "routes": signature,
                "synchronization": sha(encode(counts)),
                "inner_by_operator": dict(
                    Counter(nodes[f.ordinal].name for f in fences if not f.between)
                ),
                "first_graph_ns": nodes[0].start - left,
                "after_join_ns": right - fences[-1].waits.stop,
                "prefill": call["prefill"],
                "rows": call["rows"],
                "slots": [wave["order"][s] for s in call["slots"]],
                "completed": right - wave["run"][0],
            }
        )
    costs = metrics["clocks"]
    same(
        [
            residual["first"] + residual["remaining"],
            residual["down"],
            residual["grouped"],
            residual["other"],
        ],
        [costs["dense"], costs["sparse"], costs.get("parent", 0), costs["residual"]],
    )
    need(0 < charged <= metrics["cpu"], "overcharged process")
    return records
