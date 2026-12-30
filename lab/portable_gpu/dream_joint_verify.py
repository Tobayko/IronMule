"""Independent cold CPU trial reader. No optimizer, trainer or native library."""

from collections import Counter

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_dense_live_verify as dense
from . import dream_sparse_verify as sparse
from .dream_match import need

check = dense.check
same = check.same
vector = dense.matrix.vector
unpack = dense.serve.unpack
CASES = (
    (55, 55),
    (26, 26),
    (55, 26),
    (23, 23),
    (37, 84),
    (149, 149),
    (55, 55),
    (59, 59),
    (55, 55, 26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    (26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55),
    (26, 55),
    (71, 71),
    (36, 36),
    (55, 55),
    (33, 54, 27, 46, 61, 33, 54, 83, 27, 27, 35, 61, 27, 46, 54, 61),
)
PARTS = ((0, 1, 2, 3, 4), (5, 6, 7), (8, 9), (10,), (11, 12, 13, 14), (15,))
ROUNDS = 3
CHOICES = (5, 5, 5, 6)
BINARY = {
    "stock": check.STOCK,
    "parent": check.RELEASE,
    "checked": "aa4fd6ade44fbd1ddd792c20c723c98456108a49bf875b5c10b285f72ec82a4b",
    "exact": "b2012bf1faf8c5e113c3e28154c8e195b6af86cbe5f080a339ae7755903dc27a",
    "timed": "b2012bf1faf8c5e113c3e28154c8e195b6af86cbe5f080a339ae7755903dc27a",
}
SQUARE = (
    ("off", "dense", "shadow", "sparse"),
    ("dense", "sparse", "off", "shadow"),
    ("sparse", "shadow", "dense", "off"),
    ("shadow", "off", "sparse", "dense"),
)


def schedule(stage, case, cycle):
    if stage != "timed":
        return {
            "stock": ["off"],
            "parent": ["off"],
            "checked": ["capture", "dense", "sparse", "both"],
            "exact": ["capture", "off", "dense", "sparse", "shadow", "both"],
        }[stage]
    row = SQUARE[(cycle + case) % 4]
    return [mode for base in row for mode in (base, "both", base, "both", base, base)]


def interval(ledgers, stop):
    return min(r[0] for r in ledgers), max(r[stop] for r in ledgers)


def exclusive(spans, start, stop):
    """Sum worker envelopes only after proving disjointness."""
    totals = Counter()
    cursor = start
    for left, right, key in sorted(spans):
        need(
            start <= cursor <= left < right <= stop,
            "overlapping or escaped native call",
        )
        totals[key] += right - left
        cursor = right
    totals["residual"] = stop - start - sum(totals.values())
    need(totals["residual"] > 0, "no remaining graph work")
    return totals


def experts(row, call, mode, after):
    same(sorted(row), ["ledger", "outputs", "probes", "rows"])
    n, width = call["rows"], len(call["slots"])
    same([row["rows"], row["outputs"]], [n, width])
    data = row["ledger"]
    vector(data, 8)
    probes = row["probes"]
    vector(probes, 4 if mode == "capture" else 0)
    begin, stop = call["window"][:2]
    shapes, proof, spans = [], [], []
    cost = Counter()
    for layer, arm in enumerate(CHOICES):
        count = width if layer == 3 else n
        a, b = data[layer], data[4 + layer]
        vector(a, 14)
        vector(b, 14)
        shape = [count, *a[7:10]]
        need(
            all(type(v) is int and v >= 0 for v in shape)
            and shape[1] <= 256
            and (shape[3] + count - 1) // count <= min(shape[3] // 8, 256 - shape[1])
            and shape[2] <= min(7, count) * shape[1],
            "impossible group count",
        )
        actual = 0 if mode in ("capture", "shadow") else arm
        _, wall, cpu, dual, single = sparse.workers(
            [a, b], begin, stop, actual, shape, live=True
        )
        shapes.append(shape)
        spans.append((*interval([a, b], 2), "sparse"))
        begin = spans[-1][1]
        cost.update(
            sparse_thread=cpu,
            sparse_two=dual,
            sparse_one=single,
            sparse_barrier=wall - dual - single,
        )
        if probes:
            probe = probes[layer]
            same(sorted(probe), ["checks", "witness"])
            witness = probe["witness"]
            same(sparse.distribution(witness, count), shape)
            _, after = sparse.replay(probe["checks"], [0, arm], shape, after)
            need(after <= call["marks"][2], "late expert probe")
            proof.append(witness)
    return cost, spans, proof, shapes


def account(call, mode, matrices, routes):
    start, stop = call["window"][:2]
    after = stop
    costs = Counter()
    spans = []
    for node in call["ops"]:
        a, b = node[0][0], node[1][0]
        spans.append((min(a[1], b[1]), max(a[3], b[3]), "parent"))
        costs["parent_thread"] += a[12] - a[11] + b[12] - b[11]
    proof = {}
    shapes = []
    if matrices is not None:
        arm = {"capture": -1, "shadow": 0, "both": 3, "dense": 3}[mode]
        clocks, held = dense.projections(matrices, call, arm)
        costs.update(
            dense_thread=clocks["thread"],
            dense_two=clocks["dual"],
            dense_one=clocks["single"],
            dense_barrier=clocks["barrier"],
        )
        table = matrices["ledger"]
        for j in range(4):
            spans.append((*interval([table[j], table[j + 4]], 3), "dense"))
        if held:
            proof["dense"] = held
            after = matrices["probes"][-1]["checks"][-1][1]
    if routes is not None:
        extra, bounds, marks, shapes = experts(routes, call, mode, after)
        costs.update(extra)
        spans.extend(bounds)
        if marks:
            proof["sparse"] = marks
    costs.update(exclusive(spans, start, stop))
    costs["wrapper"] = call["marks"][2] - call["marks"][1] - (stop - start)
    for name in ("dense", "sparse"):
        need(
            costs[name]
            == sum(costs[name + "_" + tag] for tag in ("two", "one", "barrier")),
            "missing worker coverage",
        )
    return costs, proof, shapes


def measure(entry, sizes, stage, mode, ref, after):
    same(sorted(entry), ["arm", "dense", "sparse", "wave"])
    same(entry["arm"], mode)
    row = entry["wave"]
    parsed = dense.serve.measure(row, sizes, stage != "stock", 0)
    need(after < row["run"][0], "overlap or unordered trial")
    if ref is not None:
        for k in check.KEYS:
            same(row[k], ref[k])
    calls = row["calls"]
    count = len(calls) - 1
    matrix, routed = entry["dense"], entry["sparse"]
    vector(matrix, count if mode not in ("off", "sparse") else 0)
    vector(routed, count if mode not in ("off", "dense") else 0)
    costs = Counter()
    evidence = []
    shapes = []
    for j, c in enumerate(calls[:-1]):
        block, marks, group = account(
            c, mode, matrix[j] if matrix else None, routed[j] if routed else None
        )
        costs.update(block)
        if marks:
            evidence.append(marks)
        if group:
            shapes.append(group)
    ns = parsed["ns"]
    decode = calls[-1]["marks"][2] - calls[-1]["marks"][1]
    parts = ("dense", "sparse", "parent", "wrapper", "residual")
    need(
        parsed["outer"] + parsed["checks"] + ns["prefill"] + decode == ns["wall"]
        and ns["prefill"] == sum(costs[k] for k in parts)
        and min(costs.values()) >= 0
        and sum(costs[k + "_thread"] for k in parts[:3]) <= parsed["cpu"],
        "bad time partition",
    )
    metrics = {
        "ns": ns,
        "cpu": parsed["cpu"],
        "outer": parsed["outer"],
        "decode": decode,
        "checks": parsed["checks"],
        "packets": parsed["packets"],
        "clocks": dict(costs),
        "n": len(sizes),
        "shapes": shapes,
        "matrix_calls": 4 * len(matrix),
        "sparse_calls": 4 * len(routed),
    }
    return metrics, evidence, row["run"][1]


def inspect(doc, stage, index, ref=None):
    same(sorted(doc), ["identity", "index", "panels", "rss_kib", "stage"])
    identity = check.identity("stock")
    identity["native"]["libggml-cpu"] = BINARY[stage]
    same([doc["stage"], doc["index"], doc["identity"]], [stage, index, identity])
    need(
        check.number(doc["rss_kib"])
        and doc["rss_kib"] <= 12 * 1024 * 1024
        and type(index) is int
        and 0 <= index < len(PARTS) * (ROUNDS if stage == "timed" else 1),
        "bad footprint",
    )
    cycle, part = divmod(index, len(PARTS))
    vector(doc["panels"], len(PARTS[part]))
    groups = {}
    cursor = 0
    for panel, i in zip(doc["panels"], PARTS[part], strict=True):
        same(sorted(panel), ["case", "inputs", "records"])
        same(panel["case"], i)
        sizes = CASES[i]
        vector(panel["inputs"], len(sizes))
        for item, n in zip(panel["inputs"], sizes, strict=True):
            need(
                set(item) == {"prompt", "length"} and DIGEST.fullmatch(item["prompt"]),
                "prompt",
            )
            same(item["length"], n)
        expected = None
        if ref is not None:
            same(panel["inputs"], ref[i]["inputs"])
            expected = ref[i]["reference"]
        arms = schedule(stage, i, cycle)
        vector(panel["records"], len(arms))
        metrics = []
        witnesses = []
        for entry, arm in zip(panel["records"], arms, strict=True):
            costs, marks, cursor = measure(entry, sizes, stage, arm, expected, cursor)
            if expected is None:
                expected = {k: entry["wave"][k] for k in check.KEYS}
            if marks:
                witnesses.extend(marks)
            metrics.append(costs)
        groups[i] = {
            "inputs": panel["inputs"],
            "metrics": metrics,
            "reference": expected,
            "witnesses": witnesses,
        }
    return groups


def replayed(series, packets, shapes):
    for point in series:
        same(point["packets"], packets)
        if point["sparse_calls"]:
            same(point["shapes"], shapes)
        else:
            same(point["shapes"], [])


def qualify(sessions, used):
    upstream, guards = {}, {}
    seen = set()
    activations = set()
    weights = set()
    held = []
    assignments = 0
    tiled = 0
    for part in range(len(PARTS)):
        stock = inspect(sessions["stock", part], "stock", part)
        upstream.update(stock)
        parent = inspect(sessions["parent", part], "parent", part, stock)
        checked = inspect(sessions["checked", part], "checked", part, stock)
        exact = inspect(sessions["exact", part], "exact", part, stock)
        for i in PARTS[part]:
            for token in stock[i]["inputs"]:
                prompt = token["prompt"]
                need(
                    prompt not in used and prompt not in seen,
                    "training or reused prompt",
                )
                seen.add(prompt)
            packets = parent[i]["metrics"][0]["packets"]
            same(checked[i]["witnesses"], exact[i]["witnesses"])
            snapshots = exact[i]["witnesses"]
            vector(snapshots, len(check.layout(CASES[i])[1]) - 1)
            shapes = []
            for sample in snapshots:
                same(sorted(sample), ["dense", "sparse"])
                matrices = sample["dense"]
                routing = sample["sparse"]
                vector(matrices, 4)
                vector(routing, 4)
                weights.add(
                    (tuple(x[0] for x in matrices), tuple(v["x"] for v in routing))
                )
                for a in [*(x[1] for x in matrices), *(v["y"] for v in routing)]:
                    need(a not in activations, "recycled activation")
                    activations.add(a)
                cells = []
                for witness in routing:
                    n = sum(witness["assignments"]) // 8
                    v = sparse.distribution(witness, n)
                    assignments += v[2]
                    tiled += v[3]
                    cells.append(v)
                shapes.append(cells)
                held.append(sample)
            for batch in (checked[i], exact[i]):
                replayed(batch["metrics"], packets, shapes)
            guards[i] = [packets, shapes]
    need(
        len(seen) == 68
        and len(held) == 42
        and len(activations) == 8 * len(held)
        and len(weights) == 1
        and len(upstream) == 16
        and assignments + tiled == 8 * (3 * sum(map(sum, CASES)) + len(seen)),
        "incomplete joint witness",
    )
    matrix, experts = next(iter(weights))
    need(len({*matrix, *experts}) == 8, "aliased layers")
    return (
        {
            "cases": len(upstream),
            "prompts": len(seen),
            "prefills": len(held),
            "projection_calls": len(activations),
            "dense_weights": sha(encode(matrix)),
            "sparse_weights": sha(encode(experts)),
            "operands": sha(encode(held)),
            "input_tokens": sum(map(sum, CASES)),
            "dense_elements": sum(map(sum, CASES)) * 8192 * 4,
            "small_assignments": assignments,
            "tiled_excluded": tiled,
            "sparse_elements": assignments * 2048,
            "logits_per_live_arm": len(seen) * 2 * 248320,
            "reference": sha(encode([v["reference"] for v in upstream.values()])),
            "routing": sha(encode(list(guards.values()))),
            "adopt": False,
        },
        upstream,
        guards,
    )


def evaluate(sessions, upstream, guards):
    result = []
    counts = Counter()
    for index in range(len(PARTS) * ROUNDS):
        panels = inspect(sessions["timed", index], "timed", index, upstream)
        for i, panel in panels.items():
            costs = panel["metrics"]
            replayed(costs, *guards[i])
            cycle = index // len(PARTS)
            result.append({"cycle": cycle, "case": i, "records": costs})
            for slot, leg in enumerate(schedule("timed", i, cycle)[::6]):
                counts[slot, leg] += 1
    same(
        [[r["cycle"], r["case"]] for r in result],
        [[i, j] for i in range(3) for j in range(16)],
    )
    need(len(counts) == 16 and set(counts.values()) == {12}, "unbalanced intervention")
    return result
