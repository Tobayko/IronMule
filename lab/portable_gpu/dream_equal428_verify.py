"""Independent eligibility and timing receipts for the cold first-layer intervention."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_equal426_verify as probe
from . import dream_joint_study as prior
from .dream_match import need

live = prior.live
same = live.same
vector = live.vector
check = probe.check
CASES = (
    (55, 55),
    (26, 26),
    (55, 26),
    (25, 25),
    (57, 88),
    (149, 149),
    (55, 55),
    (55, 55),
    (55, 55, 26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    live.CASES[10],
    (26, 55),
    (33, 33),
    (39, 107),
    (55, 55),
    (38, 27, 42, 59, 32, 38, 27, 75, 32, 59, 33, 42, 39, 42, 39, 33),
)
PARTS = ((0, 1, 2, 3, 4), (5, 6, 7), (8, 9), (10,), (11, 12, 13, 14), (15,))
CONTROLS = ("off", "dense", "sparse", "shadow", "both", "sham")
ARM = 1
RELABEL = (
    (4, 3, 5, 1, 2, 0),
    (0, 3, 5, 2, 4, 1),
    (2, 3, 4, 5, 1, 0),
    (2, 3, 0, 4, 5, 1),
    (4, 1, 0, 5, 2, 3),
    (5, 1, 2, 0, 4, 3),
    (2, 1, 4, 0, 5, 3),
    (3, 4, 5, 1, 0, 2),
)
BINARY = {
    **probe.BINARY,
    "parent": live.BINARY["parent"],
    "prior": live.BINARY["exact"],
}


def schedule(stage, i, cycle, half):
    if stage != "timed":
        return {
            "stock": ["off"],
            "parent": ["off"],
            "prior": ["off", "dense", "sparse", "shadow", "both"],
            "checked": ["capture", "bundle", "sham"],
            "exact": [
                "capture",
                "off",
                "dense",
                "sparse",
                "shadow",
                "both",
                "sham",
                "bundle",
            ],
        }[stage]
    start = (i + cycle * 2) % 6
    row = [CONTROLS[RELABEL[i // 2][(start + j) % 6]] for j in (0, 1, 5, 2, 4, 3)]
    order = []
    for control in row[half * 3 : half * 3 + 3]:
        order.extend([control, "bundle", control, "bundle", control, control])
    return order


def _extra(record, sizes):
    entry = record["trial"]
    wave = entry["wave"]
    vector(record["extra"], len(wave["calls"]) - 1)
    captures = []
    for operation, call, dense, sparse in zip(
        record["extra"],
        wave["calls"][:-1],
        entry["dense"],
        entry["sparse"],
        strict=True,
    ):
        lengths = tuple(sorted(sizes)[j] for j in call["slots"])
        start = dense["probes"][-1]["checks"][-1][1]
        end = sparse["probes"][0]["checks"][0][0]
        _, finish = probe.replay(operation, lengths, [0, ARM, 8 + ARM], start)
        need(start < finish < end, "overlapping preflight probes")
        snapshot = operation["identity"]
        same(snapshot["witness"], dense["probes"][0]["witness"])
        captures.append(snapshot)
    return captures


def partition(snapshot, sizes, slots):
    lengths = tuple(sorted(sizes)[j] for j in slots)
    return probe.mapping(snapshot, lengths)


def _joint(call, layer, observer, detail, sizes, reference, arm):
    start, end = call["window"][:2]
    offsets = []
    counts = Counter()
    for node in call["ops"]:
        a, b = node[0][0], node[1][0]
        offsets.append((min(a[1], b[1]), max(a[3], b[3]), "parent"))
        counts["parent_thread"] += a[12] - a[11] + b[12] - b[11]
    same(sorted(layer), ["ledger", "probes", "rows"])
    same(layer["probes"], [])
    same(layer["rows"], call["rows"])
    m = layer["ledger"]
    vector(m, 8)
    cursor = start
    plan = partition(reference, sizes, call["slots"])
    need(len(plan.source) == call["rows"], "packing boundaries")
    truth = probe.expected(plan, reference, arm)
    info, tiles = truth
    programmed = None
    for j in range(4):
        pair = [m[j], m[j + 4]]
        if j == 0:
            timing = probe.work(pair, detail, truth, cursor, end, probe=False)
            a, b = live.interval(pair, 3)
            programmed = {
                "left": a,
                "right": b,
                "elapsed_ns": timing[0],
                "cpu_ns": timing[1],
                "path": info[3],
                "width": info[2],
                "unique": info[4],
                "comparisons": info[5],
                "copies": info[6],
                "tiles": tiles,
                "before": plan.tiles(6)[0],
                "header": info[7],
            }
        else:
            timing = probe.matrix.workers(
                pair, cursor, end, call["rows"], 3, reference=True
            )
            a, b = live.interval(pair, 3)
        need(b - a == timing[0], "lost worker duration")
        counts.update(
            dense_thread=timing[1],
            dense_two=timing[2],
            dense_one=timing[3],
            dense_barrier=timing[0] - timing[2] - timing[3],
        )
        offsets.append((a, b, "dense"))
        cursor = b
    extra, regions, proof, shapes = live.experts(observer, call, "both", end)
    need(not proof, "probe contamination")
    counts.update(extra)
    offsets.extend(regions)
    counts.update(live.exclusive(offsets, start, end))
    for op in ("dense", "sparse"):
        need(
            counts[op] == sum(counts[f"{op}_{k}"] for k in ("two", "one", "barrier")),
            "worker union",
        )
    counts["wrapper"] = call["marks"][2] - call["marks"][1] - (end - start)
    return counts, shapes, programmed


def intervention(record, mode, sizes, gold):
    entry = record["trial"]
    same(sorted(entry), ["arm", "dense", "sparse", "wave"])
    same(entry["arm"], mode)
    wave = entry["wave"]
    parsed = probe.matrix.delivery.measure(wave, sizes, True, 0)
    calls = wave["calls"]
    items = record["extra"]
    count = len(calls) - 1
    groups = gold["captures"]
    for seq in (groups, entry["dense"], entry["sparse"], items):
        vector(seq, count)
    counts = Counter()
    masks = []
    activations = []
    for call, layer, routes, detail, ref in zip(
        calls[:-1], entry["dense"], entry["sparse"], items, groups, strict=True
    ):
        part, shape, proof = _joint(
            call,
            layer,
            routes,
            detail,
            sizes,
            ref,
            ARM if mode == "bundle" else ARM + 8,
        )
        counts.update(part)
        masks.append(shape)
        activations.append(proof)
    ns = parsed["ns"]
    decode = calls[-1]["marks"][2] - calls[-1]["marks"][1]
    billed = parsed["outer"] + parsed["checks"] + ns["prefill"] + decode
    need(
        billed == ns["wall"]
        and ns["prefill"]
        == sum(counts[k] for k in ("parent", "dense", "sparse", "residual", "wrapper"))
        and min(counts.values()) >= 0
        and sum(counts[k + "_thread"] for k in ("parent", "dense", "sparse"))
        <= parsed["cpu"],
        "invalid compute, worker or wall volume",
    )
    return {
        "ns": ns,
        "cpu": parsed["cpu"],
        "outer": parsed["outer"],
        "decode": decode,
        "checks": parsed["checks"],
        "packets": parsed["packets"],
        "clocks": dict(counts),
        "n": len(sizes),
        "shapes": masks,
        "matrix_calls": 4 * count,
        "sparse_calls": 4 * count,
    }, activations


def validate(record, sizes, stage, mode, gold, after):
    same(sorted(record), ["extra", "span", "trial"])
    item = record["trial"]
    wave = item["wave"]
    span = record["span"]
    check.vector(span, 2)
    need(
        after < span[0] < wave["run"][0] < wave["run"][1] < span[1],
        "incomplete service window",
    )
    answer = {k: wave[k] for k in check.KEYS}
    if stage != "stock":
        same(answer, gold["answer"])
    else:
        gold["answer"] = answer
    evidence = []
    if mode in ("sham", "bundle"):
        metrics, evidence = intervention(record, mode, sizes, gold)
    else:
        metrics, proof, _ = live.measure(item, sizes, stage, mode, None, span[0])
        if mode == "capture":
            captures = _extra(record, sizes)
            witness = {"operators": sha(encode(proof)), "captures": captures}
            if "captures" in gold:
                same(witness, {k: gold[k] for k in witness})
            else:
                gold.update(witness)
        else:
            same(record["extra"], [])
            need(not proof, "uncalled probe")
    if stage != "stock":
        if "packets" in gold:
            same(metrics["packets"], gold["packets"])
        else:
            gold["packets"] = metrics["packets"]
        if metrics["shapes"]:
            if "shapes" in gold:
                same(metrics["shapes"], gold["shapes"])
            else:
                gold["shapes"] = metrics["shapes"]
    prior.partition(metrics)
    metrics["instrumented_ns"] = span[1] - span[0]
    metrics["first_layer"] = evidence
    return metrics, span[1]
