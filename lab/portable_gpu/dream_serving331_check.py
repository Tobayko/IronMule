"""Independent receipt checks for cold CPU waves, without loading experiment code."""

from collections import Counter

from ironmule._experience_store import DIGEST, encode

from .dream_match import need

LIBS = {
    "libggml": "caeab2987c3d842c9c72dbbab74ddc730ddc78f2c9ef2772df75591bf859f676",
    "libggml-base": "cea3dfe637eced64511bbc504c4642d70e2971946d123814e433936ae659eb94",
    "libllama": "813534889f057fcce275134570a442b615168311e9bc9c874a59184b764bcbd1",
}
STOCK = "639ca2fdabdfa57088a4bd0f3cd23f1ad1e2be864142ae53c979b7b4a2bda72a"
CHECKED = "6148c33a90c6545e32c5b4503c3541501eaf4a7da017c3df17db7f8cda62578d"
RELEASE = "7dd77efa3ee94fe9895f3cd7a91c77a5b04ee8145bc41e4d60f49b880e3fbda6"
BINARY = {"stock": STOCK, "checked": CHECKED, "exact": RELEASE, "timed": RELEASE}
CPU = "c5b52603cb85c128c860e784883451a4f7044ff97df1dee49ba135366c1e1bfa"
MODEL = "9034de286327d78fdb1c2e9c94d623443549b7ca12e967f361900c903ddfa11c"
BINDING = "c7b8198ab2967476058c8b87f56fcf9be7ac20aab04fa58cd4917f72d64353d1"
CASES = (
    (55, 55),
    (26, 26),
    (55, 26),
    (26, 55),
    (37, 37),
    (55, 26, 55, 26),
    (55, 55),
    (47, 47),
    (32, 63),
    (26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    (55, 26),
    (55, 55),
    (64, 64),
    (59, 23),
    (26, 55),
    (43, 43),
    (55, 55),
    (63, 63),
    (26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55),
)
KEYS = ("logits", "events", "tokens")
PARTS = ("matrix_dual", "matrix_single", "prefill_other", "decode", "probes", "outer")
ROUNDS = 3


def identity(stage):
    return {
        "backend": "ggml_cpu",
        "model": MODEL,
        "binding": BINDING,
        "cpu": CPU,
        "affinity": [0, 1],
        "threads": 2,
        "blocks": 4,
        "gpu": False,
        "flash": True,
        "sequences": 16,
        "native": {**LIBS, "libggml-cpu": BINARY[stage]},
    }


def number(x):
    return type(x) is int and 0 < x < 2**63


def vector(line, length):
    need(
        type(line) is list and len(line) == length and all(number(v) for v in line),
        "clock",
    )


def same(x, y):
    need(encode(x) == encode(y), "receipt mismatch")


def layout(sizes):
    """Stable shortest-first admission, paired calls then remaining singletons."""
    order = sorted(range(len(sizes)), key=lambda i: (sizes[i], i))
    pairs, singles = [], []
    i = 0
    while i < len(order):
        if i + 1 < len(order) and sizes[order[i]] == sizes[order[i + 1]]:
            pairs.append([i, i + 1])
            i += 2
        else:
            singles.append([i])
            i += 1
    return order, pairs + singles[1:] + singles[:1] + [list(range(len(order)))]


def schedule(stage, case, cycle):
    if stage != "timed":
        return {"stock": [0], "checked": [1], "exact": [5, 2, 3]}[stage]
    ref = [5, 3, 5, 3, 5, 5]
    old = [2, 3, 2, 3, 2, 2]
    return (old + ref) if (case + cycle) % 2 else (ref + old)


def operations(nodes, rows, mode, start, stop):
    """Account for wall intervals by union. CPU time is a separate ledger."""
    parts = Counter()
    packets = []
    if not mode:
        same(nodes, [])
        return parts, packets
    arms = {1: [2, 3], 2: [2], 3: [3], 5: [1]}[mode]
    need(type(nodes) is list and len(nodes) == 6, "missing projection")
    previous = start
    for node in nodes:
        need(type(node) is list and len(node) == 2, "missing worker")
        widths = None
        for arm, a, b in zip(arms, *node, strict=True):
            for line in (a, b):
                need(
                    type(line) is list
                    and len(line) == 13
                    and all(type(v) is int for v in line)
                    and line[0] == arm
                    and previous <= line[1] <= line[2] < line[3] <= stop
                    and 0 < line[11] < line[12] < 2**63,
                    "worker identity or clock",
                )
                x, y, z = line[4:7]
                need(
                    min(x, y, z) >= 0
                    and x + 2 * y + 3 * z == (0 if arm == 1 else 8 * rows)
                    and line[7:11]
                    == [
                        2048 * rows if mode == 1 else 0,
                        0,
                        0,
                        8 * rows if arm == 3 else 0,
                    ],
                    "incomplete packet, differing or nonfinite output",
                )
                parts["worker_ns"] += line[12] - line[11]
            need(
                a[4:11] == b[4:11] and max(a[1], b[1]) <= min(a[2], b[2]),
                "barrier disagreement",
            )
            if arm != 1:
                if widths is not None:
                    same(widths, a[4:7])
                widths = a[4:7]
            dual = max(0, min(a[3], b[3]) - max(a[2], b[2]))
            active = a[3] - a[2] + b[3] - b[2]
            parts["matrix_dual"] += dual
            parts["matrix_single"] += active - 2 * dual
            parts["verified"] += a[7] + b[7]
            previous = max(a[3], b[3])
        if widths is not None:
            packets.append(widths)
    need(parts["matrix_dual"] + parts["matrix_single"] > 0, "empty intervention")
    return parts, packets


def measure(row, sizes, mode):
    need(
        set(row)
        == {"mode", "order", "calls", "run", "process", "first", "finish", *KEYS},
        "unknown result fields",
    )
    same(row["mode"], mode)
    need(all(DIGEST.fullmatch(row[k]) for k in KEYS), "missing hashes")
    n = len(sizes)
    for k in ("first", "finish", "process", "run"):
        vector(row[k], n if k in ("first", "finish") else 2)
    order, slots = layout(sizes)
    same(row["order"], order)
    start, stop = row["run"]
    cpu0, cpu1 = row["process"]
    need(stop > start and cpu1 > cpu0, "empty request")
    ttft = row["first"]
    finish = row["finish"]
    calls = row["calls"]
    need(type(calls) is list and len(calls) == len(slots), "dropped call")
    prev = start
    phases = Counter(dict.fromkeys(PARTS, 0))
    packet_trace = []
    detail = []
    for i, (call, expected) in enumerate(zip(calls, slots, strict=True)):
        prefill = i + 1 < len(slots)
        count = sum(sizes[order[s]] for s in expected) if prefill else n
        need(set(call) == {"prefill", "rows", "slots", "marks", "ops"}, "call fields")
        same([call["prefill"], call["rows"], call["slots"]], [prefill, count, expected])
        marks = call["marks"]
        vector(marks, 5)
        entry, a, b, c, d = marks
        need(prev <= entry <= a < b <= c < d <= stop, "noncausal call clocks")
        phases["outer"] += entry - prev
        phases["probes"] += a - entry + d - b
        prev = d
        if prefill:
            need(
                all(d <= ttft[order[s]] <= calls[i + 1]["marks"][0] for s in expected),
                "wrong first token time",
            )
            stats, packets = operations(call["ops"], count, mode, a, b)
            dot = stats["matrix_dual"] + stats["matrix_single"]
            need(dot < b - a, "projection outside prefill")
            phases.update(stats)
            phases["prefill_other"] += b - a - dot
            packet_trace.append(packets)
            detail.append([count, b - a, dot, stats["worker_ns"]])
        else:
            same(call["ops"], [])
            need(
                max(ttft) <= entry and d <= min(finish) <= max(finish) <= stop,
                "delivery order",
            )
            phases["decode"] += b - a
    phases["outer"] += stop - prev
    wall = stop - start
    need(
        sum(phases[k] for k in PARTS) == wall and min(phases.values()) >= 0,
        "wall double-counted",
    )
    need(phases["worker_ns"] <= cpu1 - cpu0, "worker exceeds process")
    matrix = phases["matrix_dual"] + phases["matrix_single"]
    values = {
        "wall": wall,
        "first": max(ttft) - start,
        "finish": max(finish) - start,
        "prefill": matrix + phases["prefill_other"],
        **{f"first{i}": v - start for i, v in enumerate(ttft)},
        **{f"finish{i}": v - start for i, v in enumerate(finish)},
    }
    return {
        "ns": values,
        "phases": dict(phases),
        "cpu": cpu1 - cpu0,
        "matrix": matrix,
        "packets": packet_trace,
        "ops": detail,
    }


def panel(doc, stage, index, stock=None, checked=None):
    need(
        type(index) is int and 0 <= index < 4 * (ROUNDS if stage == "timed" else 1),
        "part",
    )
    cycle, part = divmod(index, 4)
    need(
        set(doc) == {"groups", "identity", "stage", "index", "rss_kib"}
        and number(doc["rss_kib"])
        and doc["rss_kib"] <= 12 * 1024 * 1024,
        "worker footprint",
    )
    same([doc["stage"], doc["index"], doc["identity"]], [stage, index, identity(stage)])
    groups = doc["groups"]
    need(type(groups) is list and len(groups) == 5, "incomplete panel")
    prev = 0
    prev_cpu = 0
    results = {}
    for offset, group in enumerate(groups):
        k = 5 * part + (offset + 2 * cycle) % 5
        sizes = CASES[k]
        need(
            set(group) == {"seed", "sizes", "inputs", "preparation", "records"},
            "unknown wave",
        )
        same([group["seed"], group["sizes"]], [33001 + 2 * k, list(sizes)])
        vector(group["preparation"], 2)
        left, right = group["preparation"]
        need(prev < left < right, "overlap preparation")
        prev = right
        inputs = group["inputs"]
        for n, token in zip(sizes, inputs, strict=True):
            need(
                set(token) == {"length", "prompt"}
                and DIGEST.fullmatch(token["prompt"]),
                "prompt receipt",
            )
            same(token["length"], n)
        need(len({v["prompt"] for v in inputs}) == len(sizes), "reused input")
        if stage != "stock":
            known = stock["groups"][k % 5]
            same([group["seed"], inputs], [known["seed"], known["inputs"]])
        runs = []
        for mode, item in zip(schedule(stage, k, cycle), group["records"], strict=True):
            record = measure(item, sizes, mode)
            need(
                prev < item["run"][0] and prev_cpu < item["process"][0], "overlap runs"
            )
            prev = item["run"][1]
            prev_cpu = item["process"][1]
            if stage != "stock":
                for field in KEYS:
                    same(item[field], known["records"][0][field])
            if mode in (2, 3):
                same(record["packets"], checked[k][0]["packets"])
            runs.append(record)
        results[k] = runs
    return results


def correctness(stock, checked, exact):
    for series in (stock, checked, exact):
        need(type(series) is list and len(series) == 4, "expected four parts")
    verified = values = 0
    seen = set()
    traces = {}
    for part in range(4):
        ref = stock[part]
        panel(ref, "stock", part)
        clean = panel(checked[part], "checked", part, ref)
        panel(exact[part], "exact", part, ref, clean)
        for group in ref["groups"]:
            for prompt in group["inputs"]:
                need(prompt["prompt"] not in seen, "repeated input")
                seen.add(prompt["prompt"])
        for k, runs in clean.items():
            n = sum(CASES[k])
            count = runs[0]["phases"]["verified"]
            need(count == 2 * 6 * 4096 * n, "not all candidate values checked")
            verified += count
            values += len(CASES[k]) * 2 * 248320
            traces[k] = runs
    return {
        "cases": len(traces),
        "prompts": len(seen),
        "expert_values_each": verified // 2,
        "logits_each": values,
        "timing_only": True,
        "adopt": False,
    }, traces
