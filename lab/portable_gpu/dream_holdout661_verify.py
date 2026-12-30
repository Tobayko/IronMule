"""Independently bind a new CPU cohort to complete input and output controls."""

import json

from ironmule import expert_tiles, host_phases
from ironmule._experience_store import encode, sha

from . import dream_matrix413_verify as original
from . import dream_pairs481_verify as previous
from .dream_match import need

PLAN = "e707bbcf9ad188f120a785dcb0769c075972628fda657271159be67dc16c55b1"
POLICY = "0154c8c0b2d86c956fd9a17fceb865f60d0a4c9ffd4dd2e3ff6e2bb5acc58b0b"
WORKER = "ee4dc438d3ffff8f72d09d135bba4ab31a1517c594642337c100a2d4e9d3a57a"
ROOT = "7ced0b2e6460a0ca41f5c6cead85a548b7a4c9de"
MODEL = "9034de286327d78fdb1c2e9c94d623443549b7ca12e967f361900c903ddfa11c"
LENGTHS = (
    [55, 55],
    [55, 26],
    [88, 57],
    [34, 67],
    [49, 49, 49, 49],
    [35, 43, 23, 29],
    [21, 21, 21, 21, 21, 21, 21, 21],
    [14, 14, 26, 26, 18, 18, 10, 10],
    [11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11],
    [7, 7, 7, 7, 15, 15, 15, 15, 11, 11, 11, 11, 19, 19, 19, 19],
    [23, 23, 23, 23, 23, 23, 23],
    [1, 1, 1, 1, 1, 1, 1, 9, 9, 9, 9, 9, 9, 9, 9, 9],
    [12, 12, 12, 12, 12, 12, 12, 12, 12, 12],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 19, 19, 19, 19, 19, 19],
    [61, 61],
    [1, 1, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11],
    [27, 27, 27, 27, 27],
    [1, 1, 1, 1, 1, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17],
    [14, 14, 14, 14, 14, 14, 14, 14, 14],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 21, 21, 21, 21, 21, 21, 21],
)
WIDTHS = (
    [110],
    [52, 29],
    [114, 31],
    [68, 33],
    [196],
    [92, 24, 8, 6],
    [168],
    [80, 24, 16, 16],
    [176],
    [112, 48, 16, 32],
    [161],
    [16, 72],
    [120],
    [16, 108],
    [122],
    [16, 140],
    [135],
    [16, 176],
    [126],
    [16, 140],
)
ARRIVING = {11: 7, 13: 10, 15: 2, 17: 5, 19: 9}
PHASES = ("prepare", "fill", "verify_batch", "native", "select", "record")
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
        "lab.portable_gpu.dream_holdout661_capture",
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
                "tag": f"capture661-{i}",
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
            "tokenization": doc["tokenization"],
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


def clock(item):
    records = item["doc"]["records"]
    traces = [row["marks"] for row in records]
    token = item["doc"]["tokenization"]
    encoding = host_phases.ledger(("tokenize",), token)
    ledger = host_phases.combine(PHASES, traces)
    need(
        item["begin"]["start"] < token[0][0]
        and token[-1][4] <= traces[0][0][0]
        and traces[-1][-1][4] < item["end"]["stamp"]
        and token[-1][2] <= traces[0][0][2]
        and token[-1][3] <= traces[0][0][1]
        and traces[-1][-1][4] - token[0][0] <= item["end"]["monitor"]["elapsed_ns"],
        "clock outside worker",
    )
    for row, mark, budget in zip(records, traces, ledger["records"], strict=True):
        same(row["calls"], [mark[3][4], mark[4][0]])
        need(
            budget["phases"]["native"]["wall_ns"] == row["calls"][1] - row["calls"][0],
            "double charge",
        )
    return {"prompt_encoding": encoding, "observed_calls": ledger}


def _receipts(item, role, limit):
    rows = item["doc"]["records"]
    need(type(rows) is list and len(rows) == len(LENGTHS), "missing call")
    prev = item["begin"]["start"]
    refs = []
    frames = []
    inputs = set()
    stamps = set()
    for k, (row, shape) in enumerate(zip(rows, LENGTHS, strict=True)):
        same(
            sorted(row),
            ["calls", "frames", "inputs", "lengths", "marks", "offsets", "output"],
        )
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
            len(set(incoming)) == len(incoming) and not inputs.intersection(incoming),
            "unplanned duplicate input",
        )
        inputs.update(incoming)
        stamps.add((lo, hi))
        refs.append([row["inputs"], row["output"]])
        frames.extend(_frames(row, role, k))
    need(len(inputs) == 144 and len(stamps) == 20, "incomplete held inputs")
    return refs, frames, inputs, clock(item)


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
        and spec["policy"] == POLICY
        and spec["history"] == sha(encode(sorted(old_inputs)))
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
    profiles = []
    elapsed = peak = end = 0
    for i, role in enumerate(ORDERS):
        item = runs[i]
        value = _worker(item, i, role, spec, end, seen)
        receipts, entry, unique, profile = _receipts(item, role, value)
        profiles.append(profile)
        need(
            type(old_inputs) is frozenset
            and len(old_inputs) == 196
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
    need(len(frames[0]) == 111 and sum(map(len, LENGTHS)) == 177, "wrong held set")
    return {
        "control": sha(encode(refs[0])),
        "clocks": sha(encode(profiles)),
        "policy": POLICY,
        "history": sha(encode(sorted(old_inputs))),
        "input": inputs[0],
        "groups": len(LENGTHS),
        "graphs": sum(map(len, WIDTHS)),
        "layers": len(frames[0]),
        "unique_inputs": 144,
        "cases": 15,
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
    need(off == len(raw) == 69642600, "unused inputs")
    return items
