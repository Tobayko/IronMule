"""Independently verify sparse expert receipts, control order and output coverage."""

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_dense_verify as dense
from .dream_match import need

same = dense.same
check = dense.check
delivery = dense.delivery
CASES = ((55, 55), (26, 26), (55,), (26,), (41, 41), (149, 149))
SPLIT = ((0, 1, 2), (3, 4, 5))
BINARY = {
    "stock": check.STOCK,
    "parent": check.RELEASE,
    "checked": "0af531d4297f7b05bab16687385f35c0d7ba9a1af2a8f49603a6bce312adf4b6",
    "exact": "0e3362ab27953676dc6d66aad364eb1a1758ed23b89f8521bfe3a11cec3fe907",
    "timed": "0e3362ab27953676dc6d66aad364eb1a1758ed23b89f8521bfe3a11cec3fe907",
}
vector = dense.vector


def distribution(witness, n, *, synthetic=False):
    same(sorted(witness), ["assignments", "output", "routing", "x", "y"])
    ids = [witness[k] for k in ("x", "y", "output", "routing")]
    need(
        all(DIGEST.fullmatch(k) for k in ids) and len(set(ids)) == 4, "unknown operands"
    )
    counts = witness["assignments"]
    vector(counts, 256)
    need(
        all(type(v) is int and 0 <= v <= n for v in counts) and sum(counts) == 8 * n,
        "expert count",
    )
    if synthetic:
        same(counts, [n] * 8 + [0] * 248)
    groups = [v for v in counts if 1 <= v <= 7]
    need(bool(groups), "empty small assignment")
    small = sum(groups)
    return [n, len(groups), small, 8 * n - small]


def workers(pair, start, end, arm, shape, *, live=False):
    vector(pair, 2)
    n, groups, small, other = shape
    need(
        small + other == 8 * n and groups <= small <= groups * 7 and groups > 0,
        "invalid assignments",
    )
    for record in pair:
        vector(record, 14)
        need(
            all(type(v) is int and 0 <= v < 2**63 for v in record)
            and start <= record[0] <= record[1] < record[2] <= end
            and 0 < record[3] < record[4],
            "worker bounds",
        )
        same(record[5:10], [arm, *shape])
        same(record[11:], [0 if live else 1024 * small, 0, 0])
        if not live or arm:
            same(record[10], 1024 * small)
    a, b = pair
    need(
        a[10] + b[10] == 2048 * small and max(a[0], b[0]) <= min(a[1], b[1]),
        "missing assignment or barrier",
    )
    wall = max(a[2], b[2]) - min(a[0], b[0])
    cpu = a[4] - a[3] + b[4] - b[3]
    dual = max(0, min(a[2], b[2]) - max(a[1], b[1]))
    single = a[2] - a[1] + b[2] - b[1] - 2 * dual
    need(wall >= single + dual > 0 and single >= 0, "clock overlap")
    return [arm, wall, cpu, dual, single]


def replay(samples, arms, shape, after):
    vector(samples, len(arms))
    rows = []
    for item, arm in zip(samples, arms, strict=True):
        vector(item, 6)
        start, end, cpu0, cpu1 = item[:4]
        check.vector(item[:4], 4)
        need(after < start < end and cpu0 < cpu1, "overlap or unordered sample")
        clocks = workers(item[4:], start, end, arm, shape)
        need(
            0 < clocks[2] <= cpu1 - cpu0 and clocks[1] <= end - start, "CPU accounting"
        )
        rows.append(clocks)
        after = end
    return rows, after


def stress(samples):
    vector(samples, 7)
    witnesses = []
    previous = 0
    for i, probe in enumerate(samples, 1):
        same(sorted(probe), ["records", "witness"])
        shape = distribution(probe["witness"], i, synthetic=True)
        _, previous = replay(probe["records"], list(range(9)), shape, previous)
        witnesses.append(probe["witness"])
    return witnesses, previous


def capture(probes, operations, wave, index, stage):
    vector(operations, 1)
    vector(operations[0], 8)
    vector(probes, 4)
    ledgers = operations[0]
    call = wave["calls"][0]
    start, stop = call["window"][:2]
    cursor = wave["run"][1]
    shapes = []
    values = []
    hashes = []
    for layer, probe in enumerate(probes):
        n = sum(CASES[index]) if layer < 3 else len(CASES[index])
        same(sorted(probe), ["records", "witness"])
        shape = distribution(probe["witness"], n)
        shapes.append(shape)
        a, b = ledgers[layer], ledgers[layer + 4]
        workers([a, b], start, stop, 0, shape, live=True)
        start = max(a[2], b[2])
        schedule = (
            dense.order(index, layer, 8, 342) if stage == "timed" else list(range(9))
        )
        records, cursor = replay(probe["records"], schedule, shape, cursor)
        values.append(records)
        hashes.append(probe["witness"])
    for k in ("x", "y", "output"):
        need(len({v[k] for v in hashes}) == 4, "duplicated layer")
    return shapes, values, hashes, cursor


def inspect(doc, stage, index, ref):
    same(sorted(doc), ["identity", "index", "panels", "rss_kib", "stage", "synthetic"])
    identity = check.identity("stock")
    identity["native"]["libggml-cpu"] = BINARY[stage]
    same([doc["stage"], doc["index"], doc["identity"]], [stage, index, identity])
    need(
        check.number(doc["rss_kib"])
        and doc["rss_kib"] <= 12 * 1024 * 1024
        and type(index) is int
        and index in (0, 1),
        "invalid footprint",
    )
    vector(doc["panels"], 3)
    groups = {}
    edge = []
    cursor = 0
    if stage in ("exact", "checked") and index == 0:
        edge, cursor = stress(doc["synthetic"])
    else:
        same(doc["synthetic"], [])
    for group, i in zip(doc["panels"], SPLIT[index], strict=True):
        same(sorted(group), ["case", "inputs", "live", "operations", "probes"])
        same(group["case"], i)
        sizes = CASES[i]
        vector(group["inputs"], len(sizes))
        for item, expected in zip(group["inputs"], sizes, strict=True):
            need(
                set(item) == {"prompt", "length"} and DIGEST.fullmatch(item["prompt"]),
                "prompt",
            )
            same(item["length"], expected)
        live = group["live"]
        analysis = delivery.measure(live, sizes, stage != "stock", 0)
        need(cursor < live["run"][0] and len(live["calls"]) == 2, "wrong arrival")
        cursor = live["run"][1]
        hashes = {k: live[k] for k in check.KEYS}
        if stage != "stock":
            same([group["inputs"], hashes], [ref[i]["inputs"], ref[i]["hashes"]])
        blocks = []
        witnesses = []
        shapes = []
        if stage in ("exact", "checked", "timed"):
            shapes, blocks, witnesses, cursor = capture(
                group["probes"], group["operations"], live, i, stage
            )
        else:
            same([group["operations"], group["probes"]], [[], []])
        groups[i] = {
            "inputs": group["inputs"],
            "hashes": hashes,
            "packets": analysis["packets"],
            "witnesses": witnesses,
            "values": blocks,
            "shapes": shapes,
        }
    return groups, edge


def qualify(sessions):
    upstream = {}
    held = {}
    prompts = set()
    activations = set()
    weights = set()
    edge = []
    for part in range(2):
        stock, _ = inspect(sessions["stock", part], "stock", part, None)
        upstream.update(stock)
        parent, _ = inspect(sessions["parent", part], "parent", part, stock)
        checked, left = inspect(sessions["checked", part], "checked", part, stock)
        exact, right = inspect(sessions["exact", part], "exact", part, stock)
        same(left, right)
        edge.extend(left)
        for i in stock:
            prompts.update(v["prompt"] for v in stock[i]["inputs"])
            same(checked[i]["packets"], parent[i]["packets"])
            same(checked[i], exact[i] | {"values": checked[i]["values"]})
            held[i] = [exact[i]["packets"], exact[i]["witnesses"]]
            weights.add(tuple(sample["x"] for sample in held[i][1]))
            activations.update(sample["y"] for sample in held[i][1])
    need(
        len(weights) == 1
        and len(activations) == 24
        and len(held) == 6
        and len(prompts) == 10
        and len(edge) == 7,
        "unexpected held-out set",
    )
    shapes = [
        distribution(record, sum(CASES[i]) if j < 3 else len(CASES[i]))
        for i in range(6)
        for j, record in enumerate(held[i][1])
    ]
    small = sum(group[2] for group in shapes)
    return (
        {
            "cases": 6,
            "distinct_prompts": 10,
            "weights": sha(encode(next(iter(weights)))),
            "synthetic": sha(encode(edge)),
            "operands": sha(encode([held[i] for i in range(6)])),
            "groups": sum(group[1] for group in shapes),
            "assignments": small,
            "tiled_excluded": sum(group[3] for group in shapes),
            "synthetic_per_program": 8 * 28 * 2048,
            "outputs_per_program": small * 2048,
            "logits_per_live_wave": 10 * 2 * 248320,
            "usd": 0,
            "adopt": False,
        },
        upstream,
        held,
    )


def evaluate(sessions, ref, held):
    rows = {}
    for i in range(2):
        results, _ = inspect(sessions["timed", i], "timed", i, ref)
        rows.update(results)
    roster = []
    for i in range(6):
        group = rows[i]
        same([group["packets"], group["witnesses"]], held[i])
        roster.extend([[row[0] for row in values[1::6]] for values in group["values"]])
    dense.balanced(roster, 342)
    return rows
