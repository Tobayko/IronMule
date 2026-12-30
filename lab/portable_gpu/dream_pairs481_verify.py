"""Reconcile native-call receipts, segment sizes, repeats and both controls."""

import json

from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_matrix413_verify as original
from .dream_match import need

PLAN = "0f764e7f1a70691b151b5d693e200ffbc62679e0324039a8511796f04e758815"
WORKER = "d6043e19d6cff629bb30f332ba2cb267db45fc09db688e214f51fa1a514f451d"
ROOT = "6a19043cd043e0d12249cceca0535ce615a68736"
LENGTHS = (
    [55, 55],
    [55, 55],
    [55, 55],
    [26, 26],
    [55, 26],
    [26, 55],
    [37, 94],
    [53, 53],
    [19, 91],
    [71, 33],
    [69, 69],
    [109, 109],
    [41, 73],
    [55],
    [26],
    [31],
    [26, 55],
    [55],
    [26],
    [55, 55],
    [55],
    [55],
)
# Constrain these independently of the observer and prompt generator.
WIDTHS = (
    [110],
    [110],
    [110],
    [52],
    [52, 29],
    [52, 29],
    [74, 57],
    [106],
    [38, 72],
    [66, 38],
    [138],
    [218],
    [82, 32],
    [55],
    [26],
    [31],
    [52, 29],
    [55],
    [26],
    [110],
    [55],
    [55],
)
REPEATS = ((4, (1, 0)), (4, (0,)), (4, (1,)), (0, (1, 0)), (0, (0,)), (0, (1,)))
ORDERS = ("A", "B", "AA", "B", "A", "AA")
index = original.index
digest = original.digest


def same(a, b):
    need(encode(a) == encode(b), "unequal evidence")


def _worker(item, i, role, spec, prev, workers):
    need(
        set(item) == {"begin", "doc", "end", "monitor", "stderr"},
        "untracked worker data",
    )
    start, doc, end = item["begin"], item["doc"], item["end"]
    cmd = [
        "/venv/bin/python",
        "-B",
        "-m",
        "lab.portable_gpu.dream_pairs481_capture",
        str(i),
    ]
    argv = sha(encode(cmd))
    same(
        start,
        {
            "source": sha(encode(spec)),
            "argv": argv,
            "i": i,
            "role": role,
            "start": start["start"],
        },
    )
    monitor = item["monitor"].encode("ascii")
    need(
        monitor.count(b"\n") == 2 and monitor.endswith(b"\n") and len(monitor) <= 4096,
        "monitor size",
    )

    def unique(items):
        need(len(dict(items)) == len(items), "duplicate monitor field")
        return dict(items)

    child, stop = (
        json.loads(line, object_pairs_hook=unique) for line in monitor.splitlines()
    )
    same(stop, {"exit-code": 0})
    need(
        set(child) == {"child-pid", *(k + "-namespace" for k in original.NS)}
        and all(index(n) for n in child.values())
        and len(set(child.values())) == 7
        and child["child-pid"] not in workers,
        "reused worker or namespace",
    )
    workers.add(child["child-pid"])
    elapsed = end["monitor"]["elapsed_ns"]
    same(
        end,
        {
            "stamp": end["stamp"],
            "monitor": {
                "tag": f"capture481-{i}",
                "argv": argv,
                "elapsed_ns": elapsed,
                "status": 0,
                "children": [],
                "monitor": sha(monitor),
                "stdout": sha(encode(doc) + b"\n"),
                "stderr": item["stderr"],
            },
        },
    )
    need(
        digest(item["stderr"])
        and index(elapsed)
        and index(start["start"])
        and index(end["stamp"])
        and prev < start["start"]
        and elapsed <= end["stamp"] - start["start"] <= 240_000_000_000,
        "unbounded worker",
    )
    same(
        doc,
        {
            "index": i,
            "role": role,
            "plan": PLAN,
            "model": spec["model"],
            "records": doc["records"],
            "private_sha": doc["private_sha"],
            "peak_kib": doc["peak_kib"],
        },
    )
    need(
        index(doc["peak_kib"]) and doc["peak_kib"] <= 12 * 1024 * 1024, "capture memory"
    )
    return elapsed


def _frames(row, role, k):
    blocks = row["frames"]
    expected = WIDTHS[k] if role == "B" else []
    need(
        type(blocks) is list and len(blocks) == len(expected),
        "missing or unexpected graph",
    )
    for item, n in zip(blocks, expected, strict=True):
        same(sorted(item), ["columns", "layers"])
        same(item["columns"], n)
        need(
            type(item["layers"]) is list and len(item["layers"]) == 3,
            "incomplete layers",
        )
        for stage in item["layers"]:
            need(
                set(stage) == {"routes", "values", "gate", "up"}
                and all(digest(x) for x in stage.values()),
                "missing activation",
            )
            yield [n, stage]


def _receipts(item, role, limit):
    rows = item["doc"]["records"]
    need(type(rows) is list and len(rows) == len(LENGTHS), "missing call")
    prev = item["begin"]["start"]
    refs = []
    frames = []
    inputs = set()
    for k, (row, shape) in enumerate(zip(rows, LENGTHS, strict=True)):
        same(sorted(row), ["calls", "frames", "inputs", "lengths", "output"])
        same(row["lengths"], shape)
        need(
            type(row["calls"]) is list
            and len(row["calls"]) == 2
            and all(map(index, row["calls"])),
            "wrong clock",
        )
        lo, hi = row["calls"]
        need(prev < lo < hi < item["end"]["stamp"] and hi - lo <= limit, "overlap")
        prev = hi
        need(
            type(row["inputs"]) is list
            and type(row["output"]) is list
            and len(row["inputs"]) == len(row["output"]) == len(shape)
            and all(map(digest, row["inputs"]))
            and all(
                type(v) is list and len(v) == 2 and all(map(digest, v))
                for v in row["output"]
            ),
            "wrong outputs",
        )
        if k < 16:
            inputs.update(row["inputs"])
        else:
            base, slots = REPEATS[k - 16]
            same(row["inputs"], [rows[base]["inputs"][j] for j in slots])
        refs.append([row["inputs"], row["output"]])
        frames.extend(_frames(row, role, k))
    need(len(inputs) == 29, "reused discovery input")
    return refs, frames


def inspect(runs, source, source_sha):
    need(
        type(runs) is list and len(runs) == 6 and sha(source) == source_sha,
        "unbound capture",
    )
    spec = json.loads(source)
    need(
        encode(spec) + b"\n" == source
        and spec["study"] == PLAN
        and spec["worker"] == WORKER
        and spec["source"] == ROOT
        and spec["execution"] is False
        and digest(spec["model"]),
        "wrong source",
    )
    same(spec["orders"], list(ORDERS))
    same(spec["sizes"], list(LENGTHS))
    same(spec["graphs"], list(WIDTHS))
    seen = set()
    refs = []
    frames = []
    inputs = []
    elapsed = peak = end = 0
    for i, role in enumerate(ORDERS):
        item = runs[i]
        value = _worker(item, i, role, spec, end, seen)
        receipts, entry = _receipts(item, role, value)
        refs.append(receipts)
        if role == "B":
            need(digest(item["doc"]["private_sha"]), "no private binding")
            frames.append(entry)
            inputs.append(item["doc"]["private_sha"])
        else:
            need(item["doc"]["private_sha"] is None, "instrumented control")
        elapsed += value
        peak = max(peak, item["doc"]["peak_kib"])
        end = item["end"]["stamp"]
    for entry in refs[1:]:
        same(refs[0], entry)
    same(inputs[0], inputs[1])
    same(frames[0], frames[1])
    return {
        "control": sha(encode(refs[0])),
        "input": inputs[0],
        "groups": len(LENGTHS),
        "graphs": sum(map(len, WIDTHS)),
        "layers": len(frames[0]),
        "unique_inputs": 29,
        "outputs": 6 * sum(map(len, LENGTHS)),
        "elapsed_ns": elapsed,
        "rss_kib": peak,
        "end": end,
        "measurement": "CPU_tensor_source_only",
        "gpu": False,
        "adopt": False,
    }, frames[0]


def private(frames, digest_, raw):
    import numpy as np

    widths = [n for seq in WIDTHS for n in seq for _ in range(3)]
    need(
        type(raw) is bytes and sha(raw) == digest_ and len(frames) == len(widths),
        "unbound private input",
    )
    items = []
    off = 0
    for k, (width, meta) in enumerate(frames):
        same(width, widths[k])
        ids = raw[off : off + width * 8]
        off += width * 8
        data = raw[off : off + 8192 * width]
        off += width * 8192
        need(
            sha(ids) == meta["routes"]
            and sha(data) == meta["values"]
            and len(data) == 8192 * width
            and len(ids) == 8 * width
            and expert_tiles.size(expert_tiles.from_ranks(ids)) == width,
            "unbound routes",
        )
        matrix = np.frombuffer(data, "<f4").reshape(width, 2048)
        need(np.isfinite(matrix).all(), "nonfinite input")
        items.append((["forward", k // 3], k % 3, ids, None, matrix))
    need(off == len(raw), "unused inputs")
    return items
