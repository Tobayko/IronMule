"""Verify independent timing and correctness receipts for a Q8_0 factorial."""

from collections import Counter

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_census337_check as delivery
from .dream_match import need

same = delivery.same
check = delivery.check
CASES = ((55, 55), (26, 26), (55,), (26,), (38, 38), (149, 149))
SHAPES = ((2, 0), (17, 1), (29, 0), (319, 0), (320, 0))
ARMS = ((2, 6),) * 4 + ((4, 3),) * 4
BINARY = {
    "stock": check.STOCK,
    "parent": check.RELEASE,
    "checked": "8c80754c81764a0aa25cb3f70383bf9f9047e154a9f1597b3a9969baf157de75",
    "exact": "1f9d597fe6352b90e36eb34f83b11723150817d01566fa98e8b1c5797f56a904",
    "timed": "1f9d597fe6352b90e36eb34f83b11723150817d01566fa98e8b1c5797f56a904",
}


def vector(data, n):
    need(type(data) is list and len(data) == n, "incomplete sequence")


def workers(pair, start, end, n, arm, *, programs=ARMS, wrap=False, reference=False):
    """Check barrier, dispatch and coverage before returning any clock."""
    vector(pair, 2)
    for w in pair:
        vector(w, 13)
        need(
            all(type(v) is int and 0 <= v < 2**63 for v in w)
            and start <= w[0] <= w[1] <= w[2] < w[3] <= end
            and 0 < w[4] < w[5]
            and w[6] == arm,
            "invalid worker clock or arm",
        )
        fallback = int(bool(arm) and bool(wrap))
        rows = tiles = 0
        if arm and not fallback:
            p, c = programs[arm - 1]
            rows = 4096
            tiles = (rows // (2 * p)) * ((n + c - 1) // c)
        same(w[7:], [rows, tiles, fallback, 0 if reference else 4096 * n, 0, 0])
    x, y = pair
    need(max(x[0], y[0]) <= min(x[1], y[1]), "missing launch barrier")
    wall = max(x[3], y[3]) - min(x[0], y[0])
    cpu = x[5] - x[4] + y[5] - y[4]
    # The per-thread preparation subtotal excludes weight conversion
    # inside the depth scan. Everything is charged to wall and CPU.
    dual = max(0, min(x[3], y[3]) - max(x[1], y[1]))
    single = x[3] - x[1] + y[3] - y[1] - 2 * dual
    need(wall >= single + dual > 0 and single >= 0, "overlap accounting")
    return [wall, cpu, dual, single]


def replay(samples, arms, n, after, *, programs=ARMS, wrap=False):
    vector(samples, len(arms))
    rows = []
    for item, arm in zip(samples, arms, strict=True):
        vector(item, 6)
        start, end, cpu0, cpu1 = item[:4]
        check.vector(item[:4], 4)
        need(after < start < end and cpu0 < cpu1, "overlap or unordered sample")
        clocks = workers(item[4:], start, end, n, arm, programs=programs, wrap=wrap)
        need(
            0 < clocks[1] <= cpu1 - cpu0 and clocks[0] <= end - start, "CPU accounting"
        )
        rows.append([arm, *clocks])
        after = end
    return rows, after


def hashes(w):
    vector(w, 3)
    need(
        all(type(v) is str and DIGEST.fullmatch(v) for v in w) and len(set(w)) == 3,
        "missing or aliased operands",
    )


def order(case, node, count, revision=340):
    need(revision in (340, 342) and count == 8, "unknown dense design")
    if revision == 342:
        shift = (3 * (case // 2) + 4 * (case % 2) + node) % 8
        arms = [1 + (v + shift) % 8 for v in (0, 1, 7, 2, 6, 3, 5, 4)]
        return [v for k in arms for v in (0, k, 0, k, 0, 0)]
    panel = 4 * case + node
    base = list(range(1, count + 1))
    if panel % 2:
        base.reverse()
    rotate = (panel // 2) % count
    shifted = base[rotate:] + base[:rotate]
    return [j for i in shifted for j in (0, i, 0, i, 0, 0)]


def capture(row, live, n):
    vector(row, 8)
    start, stop = live["calls"][0]["window"][:2]
    for j in range(4):
        x, y = row[j], row[j + 4]
        workers([x, y], start, stop, n, 0, reference=True)
        start = max(x[3], y[3])


def stress(records, arm_count, programs):
    vector(records, len(SHAPES))
    signature = []
    past = 0
    for (n, wrap), test in zip(SHAPES, records, strict=True):
        same(sorted(test), ["records", "width", "witness", "wrap"])
        same([test["width"], test["wrap"]], [n, wrap])
        hashes(test["witness"])
        _, past = replay(
            test["records"],
            list(range(arm_count + 1)),
            n,
            past,
            programs=programs,
            wrap=wrap,
        )
        signature.append(test["witness"])
    return signature, past


def validate(doc, stage, index, ref=None, *, arms=ARMS, binaries=BINARY, revision=340):
    same(sorted(doc), ["identity", "index", "panels", "rss_kib", "stage", "synthetic"])
    identity = check.identity("stock")
    identity["native"]["libggml-cpu"] = binaries[stage]
    same([doc["stage"], doc["index"], doc["identity"]], [stage, index, identity])
    need(
        check.number(doc["rss_kib"]) and doc["rss_kib"] <= 12 * 1024 * 1024, "footprint"
    )
    tracked = stage in ("checked", "exact", "timed")
    weight_ids = set()
    synthetic = []
    cursor = 0
    if index == 0 and stage in ("checked", "exact"):
        synthetic, cursor = stress(doc["synthetic"], len(arms), arms)
    else:
        same(doc["synthetic"], [])
    vector(doc["panels"], 3)
    panels = []
    for pos, panel in enumerate(doc["panels"]):
        idx = index * 3 + pos
        sizes = CASES[idx]
        n = sum(sizes)
        same(
            sorted(panel),
            ["case", "inputs", "live", "operations", "probes", "seed", "sizes"],
        )
        same(
            [panel["case"], panel["seed"], panel["sizes"]],
            [idx, 100 * revision + 1 + 2 * idx, list(sizes)],
        )
        vector(panel["inputs"], len(sizes))
        for prompt, count in zip(panel["inputs"], sizes, strict=True):
            need(
                set(prompt) == {"length", "prompt"}
                and DIGEST.fullmatch(prompt["prompt"]),
                "prompt",
            )
            same(prompt["length"], count)
        live = panel["live"]
        analysis = delivery.measure(live, sizes, stage != "stock", 0)
        need(len(live["calls"]) == 2 and cursor < live["run"][0], "unexpected work")
        cursor = live["run"][1]
        if stage != "stock":
            base = ref["panels"][pos]
            same(panel["inputs"], base["inputs"])
            for key in check.KEYS:
                same(live[key], base["live"][key])
        measures = []
        fingerprints = []
        if tracked:
            capture(panel["operations"], live, n)
            vector(panel["probes"], 4)
            for node, probe in enumerate(panel["probes"]):
                same(sorted(probe), ["records", "witness"])
                hashes(probe["witness"])
                fingerprints.append(probe["witness"])
                geometry = (
                    order(idx, node, len(arms), revision)
                    if stage == "timed"
                    else list(range(len(arms) + 1))
                )
                values, cursor = replay(
                    probe["records"], geometry, n, cursor, programs=arms
                )
                measures.append(values)
            weight_ids.add(tuple(entry[0] for entry in fingerprints))
            need(
                all(len(set(row)) == 4 for row in zip(*fingerprints, strict=True)),
                "missing layer",
            )
        else:
            same([panel["operations"], panel["probes"]], [[], []])
        panels.append(
            {"live": analysis["packets"], "hashes": fingerprints, "values": measures}
        )
    need(len(weight_ids) == int(tracked), "inconsistent weights")
    return panels, synthetic, cursor


def qualify(data, *, arms=ARMS, binaries=BINARY, revision=340):
    prompts = set()
    weights = set()
    held = {}
    inputs = set()
    synthetic = []
    for index in range(2):
        stock = data["stock", index]
        validate(stock, "stock", index, arms=arms, binaries=binaries, revision=revision)
        for group in stock["panels"]:
            for token in group["inputs"]:
                need(token["prompt"] not in prompts, "repeated prompt")
                prompts.add(token["prompt"])
        checks = {}
        for stage in ("checked", "parent", "exact"):
            cases, edge, _ = validate(
                data[stage, index],
                stage,
                index,
                stock,
                arms=arms,
                binaries=binaries,
                revision=revision,
            )
            if stage != "parent":
                if stage == "checked":
                    synthetic.extend(edge)
                else:
                    same(edge, synthetic if index == 0 else [])
            checks[stage] = cases
        for offset in range(3):
            checked = checks["checked"][offset]
            release = checks["exact"][offset]
            same(checked["live"], checks["parent"][offset]["live"])
            same(release, checked | {"values": release["values"]})
            idx = 3 * index + offset
            held[idx] = [release["live"], release["hashes"]]
            weights.add(tuple(v[0] for v in release["hashes"]))
            for sample in release["hashes"]:
                need(sample[1] not in inputs, "duplicate input activation")
                inputs.add(sample[1])
    need(len(weights) == 1 and len(inputs) == 24, "projection identity")
    return {
        "cases": 6,
        "distinct_prompts": len(prompts),
        "logits_per_arm": len(prompts) * 2 * 248320,
        "operands": sha(encode(list(held.values()))),
        "weights": sha(encode(next(iter(weights)))),
        "synthetic": sha(encode(synthetic)),
        "real_outputs_per_program": sum(map(sum, CASES)) * 8192 * 4,
        "synthetic_outputs_per_program": sum(n for n, _ in SHAPES) * 8192,
        "fallback_per_program": 17 * 8192,
        "adopt": False,
    }, held


def _panels(data, held, *, arms=ARMS, binaries=BINARY, revision=340):
    results = {}
    roster = []
    for i in range(2):
        panels, _, _ = validate(
            data["timed", i],
            "timed",
            i,
            data["stock", i],
            arms=arms,
            binaries=binaries,
            revision=revision,
        )
        for pos, group in enumerate(panels):
            idx = 3 * i + pos
            same([group["live"], group["hashes"]], held[idx])
            results[idx] = group["values"]
            for values in group["values"]:
                roster.append([entry[0] for entry in values[1::6]])
    need(len(results) == 6 and len(roster) == 24, "incomplete schedule")
    return results, roster


def census(roster):
    vector(roster, 24)
    positions = [Counter() for _ in ARMS]
    for row in roster:
        same(sorted(row), list(range(1, 9)))
        for k, arm in enumerate(row):
            positions[arm - 1][k] += 1
    return [[v[k] for k in range(8)] for v in positions]


def balanced(roster, revision):
    need(revision in (340, 342), "unknown schedule")
    counts = census(roster)
    need(all(count == 3 for arm in counts for count in arm), "imbalanced schedule")
    if revision == 342:
        for i in range(0, 24, 8):
            square = roster[i : i + 8]
            need(
                all(
                    sorted(column) == list(range(1, 9))
                    for column in zip(*square, strict=True)
                ),
                "imbalanced square",
            )
            edges = {(row[k], row[k + 1]) for row in square for k in range(7)}
            need(len(edges) == 56, "repeated ordered neighbour")
    return counts


def evaluate(data, held, *, arms=ARMS, binaries=BINARY, revision=340):
    results, roster = _panels(
        data, held, arms=arms, binaries=binaries, revision=revision
    )
    balanced(roster, revision)
    return results
