"""Independent design oracle for the CPU partition experiment.

This module reads pinned stock traces. It does not import the task
generator, the execution worker, a model, or a scheduler.
"""

from ironmule._experience_store import sha

from . import dream_offset_archive as panels
from .dream_match import need

same = panels.same
WORKER = "lab.portable_gpu.dream_partition_worker"
BINARY = panels.BINARY["stock"]
ORIGINALS = {
    "wave398-stock-2.z": "f21b197b929c849a4cab389c77533d31462f4f1f29952416f101a20148a1da7e",
    "wave398-stock-4.z": "844c86a61a17a34a65b88274bd7b3f9d41b402635f09de7ada512c424aae537c",
    "wave398-stock-6.z": "bfeb55eb05b84d90feaca943b7138b6cd9bc15936ec48a0dd86a1de17c0aa805",
    "wave398-stock-9.z": "c59ad501371fa1857ea50c970bdd45e919a4d508e5c9d0d2938ddc55608d07b9",
}
DENY = dict.fromkeys(
    (
        "train",
        "throughput_claim",
        "g2",
        "activate",
        "rent",
        "device_transfer",
        "change_thresholds",
    ),
    False,
)
COVERAGE = (7, 9, 11, 14)


def anchors(raw):
    out = {}
    for name, pin in ORIGINALS.items():
        need(sha(raw[name]) == pin, "changed anchor")
        doc = panels.archive.unpack(raw[name])
        j = int(name.split("-")[-1][:-2])
        same(
            [doc["stage"], doc["index"], doc["identity"]],
            ["stock", j, panels.check.identity("stock")],
        )
        same([g["case"] for g in doc["groups"]], panels.PARTS[j])
        g = doc["groups"][0]
        case = g["case"]
        sizes, initial, lag, _ = panels.CASES[case]
        (record,) = g["records"]
        panels.ledger.account(record, sizes, initial, lag * 10**6, False)
        order = record["order"]
        cursor = iter(record["distributions"])
        distributions = [[] for _ in sizes]
        for c in record["calls"]:
            for slot in c["slots"]:
                distributions[order[slot]].append(next(cursor))
        need(
            next(cursor, None) is None and all(len(x) == 2 for x in distributions),
            "anchor coverage",
        )
        out[case] = {
            "text_digest": g["text_digest"],
            "inputs": g["inputs"],
            "answers": record["answers"],
            "logits": distributions,
            "responses": [
                {"input": p["prompt"], "tokens": a, "logits": v}
                for p, a, v in zip(
                    g["inputs"], record["answers"], distributions, strict=True
                )
            ],
        }
    same(list(out), COVERAGE)
    same(out[7]["inputs"], out[9]["inputs"])
    different = [
        (i, k)
        for i, (a, b) in enumerate(
            zip(out[7]["answers"], out[9]["answers"], strict=True)
        )
        for k, (x, y) in enumerate(zip(a, b, strict=True))
        if x != y
    ]
    same(different, [[9, 1]])
    return out


def _conditions(case):
    sizes, first, _, _ = panels.CASES[case]
    order, calls = panels.ledger.audit.layout(sizes, first)
    focus = {7: 9, 9: 9, 11: 2, 14: 0}[case]
    slots = {7: [13, 14], 9: [8, 9], 11: [13, 14], 14: [2, 3]}[case]
    need(
        order.index(focus) in slots
        and sizes[order[slots[0]]] == sizes[order[slots[1]]],
        "not siblings",
    )
    actual = [s for p, s in calls if p]
    full = [list(range(len(sizes)))]
    split = [list(range(10)), list(range(10, 16))]
    shape = [s for p, s in calls if not p]
    other = full if case == 9 else split

    def output(label, waves, decode):
        return case, {
            "role": label,
            "order": order,
            "target": focus,
            "pair": slots,
            "prefill": waves,
            "decode": decode,
        }

    if case == 9:
        same(shape, split)
        # Re-locate slot 8 from its former pair. Slots 8 and 9 stay
        # adjacent in entry order for both levels of the intervention.
        stable = [
            [2, 3],
            [4, 5],
            [7],
            [1],
            [6],
            [8],
            [9],
            [0],
            [14, 15],
            [10],
            [11],
            [12],
            [13],
        ]
        toggle = stable[:5] + [slots] + stable[7:]
        yield output("original", actual, shape)
        yield output("decode_only", actual, other)
        yield output("original", actual, shape)
    else:
        same(shape, full)
        pos = actual.index(slots)
        stable = actual
        toggle = actual[:pos] + [[slots[0]], [slots[1]]] + actual[pos + 1 :]
    for decode in [shape, other] if case in (7, 9) else [shape]:
        for role in ("A", "B", "AA", "B", "A", "AA"):
            yield output(role, toggle if role == "B" else stable, decode)
    if case == 9:
        yield output("original", actual, shape)


def planned():
    return [condition for case in COVERAGE for condition in _conditions(case)]
