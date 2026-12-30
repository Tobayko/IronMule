"""Independent correctness, dispatch and time accounting for the dense trial."""

from collections import Counter

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_dense_verify as matrix
from .dream_match import need

serve = matrix.delivery
check = serve.check
same = check.same
CASES = (
    (55, 55),
    (26, 26),
    (55, 26),
    (19, 19),
    (43, 72),
    (149, 149),
    (55, 55),
    (61, 61),
    (55, 55, 26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    (26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55),
    (26, 55),
    (75, 75),
    (34, 34),
    (55, 55),
    (63, 34, 41, 20, 39, 34, 74, 63, 29, 25, 74, 39, 44, 28, 47, 63),
)
PARTS = ((0, 1, 2, 3, 4), (5, 6, 7), (8, 9), (10,), (11, 12, 13, 14), (15,))
ROUNDS = 3
MISMATCH = "unsupported release"
ARM = 3


def schedule(stage, case, cycle):
    if stage != "timed":
        return {
            "stock": [-2],
            "checked": [-1, ARM],
            "parent": [-2],
            "exact": [-1, -2, 0, ARM],
        }[stage]
    a = [-2, ARM, -2, ARM, -2, -2]
    b = [0, ARM, 0, ARM, 0, 0]
    return a + b if case % 2 == cycle % 2 else b + a


def projections(row, c, mode):
    """Charge the union of whole calls, excluding no worker waits or packing."""
    n = c["rows"]
    same(sorted(row), ["ledger", "probes", "rows"])
    same(row["rows"], n)
    records = row["ledger"]
    matrix.vector(records, 8)
    before, after = c["window"][:2]
    bounds = []
    parts = Counter()
    for j in range(4):
        x, y = records[j], records[j + 4]
        wall, cpu, dual, single = matrix.workers(
            [x, y], before, after, n, max(mode, 0), reference=True
        )
        bounds.append((min(x[0], y[0]), max(x[3], y[3])))
        before = bounds[-1][1]
        parts.update(
            dense=wall,
            dual=dual,
            single=single,
            barrier=wall - dual - single,
            thread=cpu,
        )
    need(
        parts["dense"] == parts["dual"] + parts["single"] + parts["barrier"],
        "double-counted wall",
    )
    for node in c["ops"]:
        # Shaped M gates use one record per worker and node.
        x, y = node[0][0], node[1][0]
        left, right = min(x[1], y[1]), max(x[3], y[3])
        need(
            all(right <= l or r <= left for l, r in bounds),
            "overlapping native operations",
        )
    evidence = []
    matrix.vector(row["probes"], 4 if mode == -1 else 0)
    for probe in row["probes"]:
        same(sorted(probe), ["checks", "witness"])
        matrix.hashes(probe["witness"])
        _, after = matrix.replay(probe["checks"], [0, ARM], n, after)
        need(after <= c["marks"][2], "probe outside capture")
        evidence.append(probe["witness"])
    if evidence:
        need(
            all(len(set(column)) == 4 for column in zip(*evidence, strict=True)),
            "reused layer",
        )
    return parts, evidence


def measure(entry, sizes, stage, mode, ref, after):
    same(sorted(entry), ["arm", "dense", "wave"])
    same(entry["arm"], mode)
    row = entry["wave"]
    parsed = serve.measure(row, sizes, stage != "stock", 0)
    need(after < row["run"][0], "overlap or unordered trial")
    if ref is not None:
        for k in check.KEYS:
            same(row[k], ref[k])
    calls = row["calls"]
    matrix.vector(entry["dense"], 0 if mode == -2 else len(calls) - 1)
    totals = Counter()
    marks = []
    for j, record in enumerate(entry["dense"]):
        tally, hashes = projections(record, calls[j], mode)
        totals.update(tally)
        if hashes:
            marks.append(hashes)
    ns = parsed["ns"]
    decode = calls[-1]["marks"][2] - calls[-1]["marks"][1]
    billed = parsed["outer"] + parsed["checks"] + ns["prefill"] + decode
    need(
        billed == ns["wall"]
        and ns["prefill"] > totals["dense"]
        and totals["thread"] <= parsed["cpu"],
        "time ledger",
    )
    metrics = {
        "ns": ns,
        "cpu": parsed["cpu"],
        "outer": parsed["outer"],
        "decode": decode,
        "checks": parsed["checks"],
        "packets": parsed["packets"],
        "projections": len(entry["dense"]) * 4,
        "clocks": dict(totals),
        "n": len(sizes),
    }
    return metrics, marks, row["run"][1]


def inspect(doc, stage, index, ref=None):
    same(sorted(doc), ["identity", "index", "panels", "rss_kib", "stage"])
    identity = check.identity("stock")
    identity["native"]["libggml-cpu"] = matrix.BINARY[stage]
    same([doc["stage"], doc["index"], doc["identity"]], [stage, index, identity])
    need(
        check.number(doc["rss_kib"])
        and doc["rss_kib"] <= 12 * 1024 * 1024
        and type(index) is int
        and 0 <= index < len(PARTS) * (ROUNDS if stage == "timed" else 1),
        MISMATCH,
    )
    cycle, part = divmod(index, len(PARTS))
    matrix.vector(doc["panels"], len(PARTS[part]))
    groups = {}
    cursor = 0
    for panel, i in zip(doc["panels"], PARTS[part], strict=True):
        same(sorted(panel), ["case", "inputs", "records"])
        same(panel["case"], i)
        sizes = CASES[i]
        matrix.vector(panel["inputs"], len(sizes))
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
        matrix.vector(panel["records"], len(arms))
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


def qualify(sessions, used):
    upstream = {}
    packets = {}
    seen = set()
    activations = set()
    weights = set()
    held = []
    for part in range(len(PARTS)):
        stock = inspect(sessions["stock", part], "stock", part)
        upstream.update(stock)
        parent = inspect(sessions["parent", part], "parent", part, stock)
        checked = inspect(sessions["checked", part], "checked", part, stock)
        exact = inspect(sessions["exact", part], "exact", part, stock)
        for i in PARTS[part]:
            for token in stock[i]["inputs"]:
                prompt = token["prompt"]
                need(prompt not in seen and prompt not in used, "recycled prompt")
                seen.add(prompt)
            packets[i] = parent[i]["metrics"][0]["packets"]
            for group in (checked[i], exact[i]):
                for v in group["metrics"]:
                    same(v["packets"], packets[i])
            same(checked[i]["witnesses"], exact[i]["witnesses"])
            snapshots = exact[i]["witnesses"]
            matrix.vector(snapshots, len(check.layout(CASES[i])[1]) - 1)
            for batch in snapshots:
                weights.add(tuple(sample[0] for sample in batch))
                for sample in batch:
                    need(sample[1] not in activations, "recycled activation")
                    activations.add(sample[1])
                held.append(batch)
    need(
        len(seen) == 68
        and len(weights) == 1
        and len(activations) == 4 * len(held)
        and len(upstream) == 16,
        "unexpected coverage",
    )
    return (
        {
            "cases": 16,
            "prompts": 68,
            "prefills": len(held),
            "projection_calls": len(activations),
            "weights": sha(encode(next(iter(weights)))),
            "operands": sha(encode(held)),
            "input_tokens": sum(map(sum, CASES)),
            "outputs_per_build": sum(map(sum, CASES)) * 8192 * 4,
            "logits_per_live_arm": len(seen) * 2 * 248320,
            "reference": sha(encode([v["reference"] for v in upstream.values()])),
            "routing": sha(encode(list(packets.values()))),
            "adopt": False,
        },
        upstream,
        packets,
    )


def evaluate(sessions, upstream, packets):
    result = []
    for index in range(len(PARTS) * ROUNDS):
        panels = inspect(sessions["timed", index], "timed", index, upstream)
        for i, panel in panels.items():
            for record in panel["metrics"]:
                same(record["packets"], packets[i])
            result.append(
                {"cycle": index // len(PARTS), "case": i, "records": panel["metrics"]}
            )
    same(
        [[r["cycle"], r["case"]] for r in result],
        [[i, j] for i in range(3) for j in range(16)],
    )
    return result
