"""Independently verify every admission, output, segment and collected operand."""

import json

from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_matrix413_verify as original
from . import dream_pairs481_verify as previous
from .dream_match import need

PLAN = "35e591e842d3757a1fffb95bdbb0a6e6068b4e3e42a7a5711599540fd4e4a298"
WORKER = "24cc701018bf2418b290a7a8c5564cb5c1fa273c9636112ec992150b5579da3b"
ROOT = "85ed96d394f2f4037182a71ba4b3b507215bf550"
MODEL = "9034de286327d78fdb1c2e9c94d623443549b7ca12e967f361900c903ddfa11c"
LENGTHS = (
    [55, 55],
    [55, 26],
    [63, 41],
    [81, 58],
    [27, 27],
    [93, 127],
    [43, 43, 43, 43],
    [46, 26, 38, 21],
    [29, 29, 29, 29, 29, 29, 29, 29],
    [19, 12, 16, 24, 17, 14, 26, 31],
    [15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15],
    [8, 14, 10, 16, 18, 14, 10, 14, 12, 20, 16, 12, 8, 16, 12, 14],
    [19, 19, 19, 19, 19, 19, 19],
    [1, 1, 1, 1, 1, 1, 1, 13, 13, 13, 13, 13, 13, 13, 13, 13],
    [18, 18, 18, 18, 18, 18, 18, 18, 18, 18],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 23, 23, 23, 23, 23, 23],
    [48, 48],
    [1, 1, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
    [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
    [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
)
WIDTHS = (
    [110],
    [52, 29],
    [82, 22],
    [116, 23],
    [54],
    [186, 34],
    [172],
    [84, 15, 20, 12],
    [232],
    [96, 7, 12, 6, 2, 7, 24, 5],
    [240],
    [128, 22, 4, 12, 4, 2, 10, 2, 8, 4, 12, 4, 2],
    [133],
    [16, 108],
    [180],
    [16, 132],
    [96],
    [16, 196],
    [16],
    [128],
    [256],
    [16],
    [128],
    [256],
)
ARRIVING = {13: 7, 15: 10, 17: 2}
ORDERS = ("A", "B", "AA", "B", "A", "AA")
index = original.index
digest = original.digest


same = previous.same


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
        "lab.portable_gpu.dream_frontier571_capture",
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
                "tag": f"capture571-{i}",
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
    stamps = set()
    for k, (row, shape) in enumerate(zip(rows, LENGTHS, strict=True)):
        same(sorted(row), ["calls", "frames", "inputs", "lengths", "offsets", "output"])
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
        old = ARRIVING.get(k, 0)
        expected = (LENGTHS[k - 1] if old else []) + [0] * (len(shape) - old)
        same(row["offsets"], expected)
        if old:
            same(row["inputs"][:old], [v[1] for v in rows[k - 1]["output"]])
            need(
                len(rows[k - 1]["output"]) == old and shape[:old] == [1] * old,
                "unlinked continuation",
            )
        incoming = row["inputs"][old:]
        need(
            len(set(incoming)) == (1 if k >= 21 else len(incoming))
            and not inputs.intersection(incoming),
            "unplanned duplicate input",
        )
        inputs.update(incoming)
        stamps.add((lo, hi))
        refs.append([row["inputs"], row["output"]])
        frames.extend(_frames(row, role, k))
    need(len(inputs) == 167 and len(stamps) == 24, "incomplete held inputs")
    return refs, frames, inputs


def inspect(runs, source, source_sha, old_inputs):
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
        and spec["model"] == MODEL,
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
        receipts, entry, unique = _receipts(item, role, value)
        need(
            type(old_inputs) is frozenset
            and len(old_inputs) == 29
            and all(map(digest, old_inputs))
            and unique.isdisjoint(old_inputs),
            "reused calibration inputs",
        )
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
    need(len(frames[0]) == 159 and sum(map(len, LENGTHS)) == 231, "wrong held set")
    return {
        "control": sha(encode(refs[0])),
        "history": sha(encode(sorted(old_inputs))),
        "input": inputs[0],
        "groups": len(LENGTHS),
        "graphs": sum(map(len, WIDTHS)),
        "layers": len(frames[0]),
        "unique_inputs": 167,
        "cases": 21,
        "fresh": True,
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
    need(off == len(raw) == 87305400, "unused inputs")
    return items
