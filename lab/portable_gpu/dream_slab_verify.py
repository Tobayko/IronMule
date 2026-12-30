"""Audit both graphs, every continuation and every earlier release of a label."""

from collections import Counter
from itertools import pairwise, product

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_dense_verify as panel
from .dream_match import need

same = panel.same
check = panel.check
unpack = panel.delivery.unpack
WIDTHS = (29, 52, 55, 81, 110, 123, 166, 239, 31, 57, 79, 93, 107, 137, 202, 296)
SPLIT = ((0, 7), (1, 6), (2, 5), (3, 4), (8, 15), (9, 14), (10, 13), (11, 12))
SHAPES = ((128, 2048, 4), (64, 4096, 3))
EDGES = ((2, 0), (17, 1), (29, 0), (55, 0), (319, 0), (320, 0))
PROGRAMS = tuple(
    {"pairs": p, "preload": wide, "continued": split}
    for p, wide, split in product((2, 4), (True, False), (False, True))
)
TAGS = tuple(int(sha(encode(v))[:8], 16) for v in PROGRAMS)


def sizes(i):
    n = WIDTHS[i]
    return [n // 2, n // 2] if n % 2 == 0 else [n]


def schedule(stage, i, kind, layer):
    if stage != "timed":
        return list(range(9))
    arms = [
        1 + (3 * i + 2 * layer + kind + delta) % 8
        for delta in (0, 1, -1, 2, -2, 3, -3, 4)
    ]
    return [v for a in arms for v in (0, a, 0, a, 0, 0)]


def balanced(orders):
    need(
        len(orders) == 8 and all(sorted(p) == list(range(1, 9)) for p in orders),
        "unbalanced arms",
    )
    need(all(len(set(p)) == 8 for p in zip(*orders, strict=True)), "slot confounding")
    adjacent = Counter((k, v) for p in orders for k, v in pairwise(p))
    need(len(adjacent) == 56 and set(adjacent.values()) == {1}, "carryover confounding")


def workers(pair, start, end, n, arm, kind, *, wrap=0, capture=False):
    """The ABI tag is written inside each generated driver. The carry counter
    advances after a complete depth interval and before saving the vectors."""
    panel.vector(pair, 2)
    k, m, _ = SHAPES[kind]
    fallback = int(bool(arm) and wrap)
    rows = tiles = carry = tag = 0
    if arm and not fallback:
        key = PROGRAMS[arm - 1]
        rows = m // 2
        a = key["pairs"]
        b = 12 // a
        tiles = (rows // (2 * a)) * ((n + b - 1) // b)
        tag = TAGS[arm - 1]
        carry = tiles * (k // 16 - 1) if key["continued"] else 0
    expected = [
        arm,
        rows,
        tiles,
        fallback,
        0 if capture else n * m // 2,
        0,
        0,
        tag,
        carry,
    ]
    for w in pair:
        panel.vector(w, 15)
        need(
            all(type(x) is int and 0 <= x < 2**63 for x in w)
            and start <= w[0] <= w[1] <= w[2] < w[3] <= end
            and 0 < w[4] < w[5],
            "invalid worker interval",
        )
        same(w[6:], expected)
    x, y = pair
    need(max(x[0], y[0]) <= min(x[1], y[1]), "missing barrier")
    wall = max(x[3], y[3]) - min(x[0], y[0])
    cpu = x[5] - x[4] + y[5] - y[4]
    dual = max(0, min(x[3], y[3]) - max(x[1], y[1]))
    single = x[3] - x[1] + y[3] - y[1] - 2 * dual
    need(wall >= single + dual > 0 and single >= 0, "overlap accounting")
    return [arm, wall, cpu, dual, single, carry * 2]


def replay(samples, order, after, n, kind, wrap=0):
    panel.vector(samples, len(order))
    values = []
    for item, arm in zip(samples, order, strict=True):
        panel.vector(item, 6)
        start, end, cpu0, cpu1 = item[:4]
        check.vector(item[:4], 4)
        need(after < start < end and cpu0 < cpu1, "overlap or unordered sample")
        data = workers(item[4:], start, end, n, arm, kind, wrap=wrap)
        need(0 < data[2] <= cpu1 - cpu0 and data[1] <= end - start, "CPU accounting")
        values.append([*data, end - start, cpu1 - cpu0])
        after = end
    return values, after


def stress(blocks):
    panel.vector(blocks, 2)
    cursor = 0
    identities = []
    for k, edges in enumerate(blocks):
        panel.vector(edges, len(EDGES))
        for item, (n, wrap) in zip(edges, EDGES, strict=True):
            same(sorted(item), ["records", "width", "witness", "wrap"])
            same([item["width"], item["wrap"]], [n, wrap])
            panel.hashes(item["witness"])
            _, cursor = replay(item["records"], list(range(9)), cursor, n, k, wrap)
            identities.append(item["witness"])
    return identities, cursor


def capture(blocks, live, n):
    panel.vector(blocks, 2)
    start, stop = live["calls"][0]["window"][:2]
    intervals = []
    for k, group in enumerate(blocks):
        count = SHAPES[k][-1]
        panel.vector(group, 2 * count)
        for layer in range(count):
            x, y = group[layer], group[layer + count]
            workers([x, y], start, stop, n, 0, k, capture=True)
            intervals.append((min(x[0], y[0]), max(x[3], y[3])))
    cursor = start
    for a, b in sorted(intervals):
        need(cursor <= a < b <= stop, "overlapping graph operations")
        cursor = b


def inspect(doc, stage, index, binary, ref=None):
    same(sorted(doc), ["identity", "index", "panels", "rss_kib", "stage", "synthetic"])
    identity = check.identity("stock")
    identity["native"]["libggml-cpu"] = binary
    same([doc["stage"], doc["index"], doc["identity"]], [stage, index, identity])
    need(
        check.number(doc["rss_kib"]) and doc["rss_kib"] <= 12 * 1024 * 1024, "footprint"
    )
    tracked = stage in ("checked", "exact", "timed")
    cursor = 0
    edges = []
    if index == 0 and stage in ("checked", "exact"):
        edges, cursor = stress(doc["synthetic"])
    else:
        same(doc["synthetic"], [])
    panel.vector(doc["panels"], len(SPLIT[index]))
    groups = {}
    for entry, i in zip(doc["panels"], SPLIT[index], strict=True):
        shape = sizes(i)
        n = sum(shape)
        same(sorted(entry), ["case", "inputs", "live", "operations", "probes", "sizes"])
        same([entry["case"], entry["sizes"]], [i, shape])
        panel.vector(entry["inputs"], len(shape))
        for p, length in zip(entry["inputs"], shape, strict=True):
            need(
                set(p) == {"length", "prompt"}
                and type(p["prompt"]) is str
                and DIGEST.fullmatch(p["prompt"]),
                "prompt",
            )
            same(p["length"], length)
        live = entry["live"]
        analysis = panel.delivery.measure(live, shape, stage != "stock", 0)
        need(cursor < live["run"][0] and len(live["calls"]) == 2, "wrong arrival")
        cursor = live["run"][1]
        hashes = {key: live[key] for key in check.KEYS}
        if stage != "stock":
            same([entry["inputs"], hashes], [ref[i]["inputs"], ref[i]["hashes"]])
        witness = []
        measured = []
        if tracked:
            capture(entry["operations"], live, n)
            panel.vector(entry["probes"], 2)
            for k, items in enumerate(entry["probes"]):
                panel.vector(items, SHAPES[k][-1])
                layers = []
                for j, probe in enumerate(items):
                    same(sorted(probe), ["records", "witness"])
                    panel.hashes(probe["witness"])
                    target = schedule(stage, i, k, j)
                    values, cursor = replay(probe["records"], target, cursor, n, k)
                    witness.append(probe["witness"])
                    layers.append(values)
                measured.append(layers)
            need(
                all(len(set(column)) == 7 for column in zip(*witness, strict=True)),
                "repeated projection",
            )
        else:
            same([entry["operations"], entry["probes"]], [[], []])
        groups[i] = {
            "inputs": entry["inputs"],
            "hashes": hashes,
            "packets": analysis["packets"],
            "witnesses": witness,
            "values": measured,
        }
    return groups, edges


def qualify(sessions, binaries, used, parts):
    prompts = set()
    activations = set()
    weights = set()
    results = set()
    upstream = {}
    held = {}
    stress_ids = []
    for index in parts:
        stock, _ = inspect(sessions["stock", index], "stock", index, binaries["stock"])
        upstream.update(stock)
        parent, _ = inspect(
            sessions["parent", index], "parent", index, binaries["parent"], stock
        )
        checked, edge = inspect(
            sessions["checked", index], "checked", index, binaries["checked"], stock
        )
        exact, again = inspect(
            sessions["exact", index], "exact", index, binaries["exact"], stock
        )
        same(edge, again)
        stress_ids.extend(edge)
        for i in stock:
            for token in stock[i]["inputs"]:
                need(
                    token["prompt"] not in used and token["prompt"] not in prompts,
                    "shared prompt",
                )
                prompts.add(token["prompt"])
            same(checked[i]["packets"], parent[i]["packets"])
            same(checked[i], exact[i] | {"values": checked[i]["values"]})
            held[i] = [exact[i]["packets"], exact[i]["witnesses"]]
            weights.add(tuple(sample[0] for sample in held[i][1]))
            activations.update(sample[1] for sample in held[i][1])
            results.update(sample[2] for sample in held[i][1])
    ids = sorted(i for part in parts for i in SPLIT[part])
    need(
        len(ids) == len(held) == 8
        and len(weights) == 1
        and len(activations) == len(results) == 56
        and len(prompts) == sum(len(sizes(i)) for i in ids),
        "incomplete operand set",
    )
    return (
        {
            "checked_cases": ids,
            "prompts": len(prompts),
            "operands": sha(encode([held[i] for i in ids])),
            "weights": sha(encode(next(iter(weights)))),
            "checked_outputs_per_arm": sum(WIDTHS[i] for i in ids)
            * sum(m * c for _, m, c in SHAPES),
            "stress": sha(encode(stress_ids)) if stress_ids else None,
            "adopt": False,
        },
        upstream,
        held,
    )


def evaluate(sessions, binaries, upstream, held, parts):
    values = {}
    for index in parts:
        groups, _ = inspect(
            sessions["timed", index], "timed", index, binaries["timed"], upstream
        )
        for i, row in groups.items():
            same([row["packets"], row["witnesses"]], held[i])
            values[i] = row["values"]
    need(len(values) == 8, "wrong panel")
    for k, (_, _, count) in enumerate(SHAPES):
        for j in range(count):
            balanced([[r[0] for r in values[i][k][j][1::6]] for i in sorted(values)])
    return values
