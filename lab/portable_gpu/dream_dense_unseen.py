"""Audit exact operands and reconstruct all purchases on unseen task widths."""

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_dense_study as observations
from . import dream_dense_tournament as tournament
from . import dream_dense_verify as panel
from .dream_match import need

same = panel.same
check = panel.check
unpack = panel.delivery.unpack
policy = tournament.prior
WIDTHS = (28, 34, 42, 49, 58, 66, 84, 96, 116, 138, 180, 236)
SPLIT = ((0, 4, 11), (1, 5, 10), (2, 6, 9), (3, 7, 8))


def width(i):
    n = WIDTHS[i]
    return (n,) if i == 3 else (n // 2,) * 2


def inspect(doc, stage, index, ref):
    same(sorted(doc), ["identity", "index", "panels", "rss_kib", "stage"])
    identity = check.identity("stock")
    identity["native"]["libggml-cpu"] = panel.BINARY[stage]
    same([doc["stage"], doc["index"], doc["identity"]], [stage, index, identity])
    need(
        check.number(doc["rss_kib"])
        and doc["rss_kib"] <= 12 * 1024 * 1024
        and type(index) is int
        and 0 <= index < len(SPLIT),
        "invalid footprint",
    )
    panel.vector(doc["panels"], 3)
    groups = {}
    cursor = 0
    tracked = stage in ("exact", "checked", "timed")
    for group, i in zip(doc["panels"], SPLIT[index], strict=True):
        same(sorted(group), ["case", "inputs", "live", "operations", "probes"])
        same(group["case"], i)
        n = WIDTHS[i]
        sizes = width(i)
        panel.vector(group["inputs"], len(sizes))
        for item, expected in zip(group["inputs"], sizes, strict=True):
            need(
                set(item) == {"prompt", "length"} and DIGEST.fullmatch(item["prompt"]),
                "prompt",
            )
            same(item["length"], expected)
        live = group["live"]
        analysis = panel.delivery.measure(live, sizes, stage != "stock", 0)
        need(cursor < live["run"][0] and len(live["calls"]) == 2, "wrong arrival")
        cursor = live["run"][1]
        hashes = {k: live[k] for k in check.KEYS}
        if stage != "stock":
            same([group["inputs"], hashes], [ref[i]["inputs"], ref[i]["hashes"]])
        blocks = []
        witnesses = []
        if tracked:
            panel.capture(group["operations"], live, n)
            panel.vector(group["probes"], 4)
            for layer, probe in enumerate(group["probes"]):
                same(sorted(probe), ["records", "witness"])
                panel.hashes(probe["witness"])
                target = (
                    panel.order(i % 6, layer, 8, 342)
                    if stage == "timed"
                    else list(range(9))
                )
                values, cursor = panel.replay(probe["records"], target, n, cursor)
                witnesses.append(probe["witness"])
                blocks.append(values)
            need(
                all(len(set(row)) == 4 for row in zip(*witnesses, strict=True)),
                "copied layer",
            )
        else:
            same([group["operations"], group["probes"]], [[], []])
        groups[i] = {
            "inputs": group["inputs"],
            "hashes": hashes,
            "packets": analysis["packets"],
            "witnesses": witnesses,
            "values": blocks,
        }
    return groups


def qualify(sessions, used):
    upstream = {}
    held = {}
    prompts = set()
    activations = set()
    weights = set()
    for part in range(4):
        stock = inspect(sessions["stock", part], "stock", part, None)
        upstream.update(stock)
        parent = inspect(sessions["parent", part], "parent", part, stock)
        checked = inspect(sessions["checked", part], "checked", part, stock)
        exact = inspect(sessions["exact", part], "exact", part, stock)
        for i in stock:
            for t in stock[i]["inputs"]:
                need(
                    t["prompt"] not in used and t["prompt"] not in prompts,
                    "shared prompt",
                )
                prompts.add(t["prompt"])
            same(checked[i]["packets"], parent[i]["packets"])
            same(checked[i], exact[i] | {"values": checked[i]["values"]})
            held[i] = [exact[i]["packets"], exact[i]["witnesses"]]
            weights.add(tuple(sample[0] for sample in held[i][1]))
            activations.update(sample[1] for sample in held[i][1])
    need(
        len(weights) == 1
        and len(activations) == 48
        and len(held) == 12
        and len(prompts) == 23,
        "unexpected held-out set",
    )
    return (
        {
            "tasks": 12,
            "operands": sha(encode([held[i] for i in range(12)])),
            "weights": sha(encode(next(iter(weights)))),
            "distinct": 23,
            "layers": 48,
            "outputs_per_program": sum(WIDTHS) * 8192 * 4,
            "logits_per_live_wave": 23 * 2 * 248320,
            "usd": 0,
            "adopt": False,
        },
        upstream,
        held,
    )


def evaluate(sessions, ref, held):
    rows = {}
    for i in range(4):
        rows.update(inspect(sessions["timed", i], "timed", i, ref))
    catalog = []
    order = []
    results = {}
    for i in range(12):
        data = rows[i]
        same([data["packets"], data["witnesses"]], held[i])
        current = []
        for layer, values in enumerate(data["values"]):
            order.append([row[0] for row in values[1::6]])
            for slot in range(8):
                a, b, aa, other, control, second = values[6 * slot : 6 * slot + 6]
                need(b[0] == other[0], "confounded direction")
                current.append(
                    {
                        "task": i,
                        "program": b[0],
                        "layer": layer,
                        "slot": slot,
                        "directions": [
                            observations.row((a, b, aa)),
                            observations.row((control, other, second)),
                        ],
                    }
                )
        for arm in range(1, 9):
            chosen = [v for v in current if v["program"] == arm]
            same([v["layer"] for v in chosen], list(range(4)))
            block = observations.aggregate(chosen)
            results[i, arm] = policy.Result(
                block["saved"]["median"],
                block["saved"]["minimum"],
                block["passed"] == 8,
                sum(block["total"]),
            )
        catalog.extend(current)
    for k in (0, 24):
        panel.balanced(order[k : k + 24], 342)
    need(len(results) == 96 and len(catalog) == 384, "missing actions")
    return catalog, results
