"""Independent acceptance rules for the two private input snapshots."""

import json

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_bank278 as oracle
from . import dream_partition_check as gate
from .dream_match import need

SOURCE = "c9c88e52540ac305174b63f283440f64c21ebeb2d004ae64b717527c54708b61"
PLAN = "5ead59e5f5074c6e7171fad1acca5a9a37244747c8d6bc697d0f9f43a4477a44"
ORDERS = ("A", "B", "AA", "B", "A", "AA")
BATCHES = ([55, 55], [26, 26], [37, 37], [61, 61], [29, 29], [57, 57], [55], [26])
NS = ("cgroup", "ipc", "mnt", "net", "pid", "uts")
same = gate.same


def index(v):
    return type(v) is int and v > 0


def digest(v):
    return type(v) is str and DIGEST.fullmatch(v) is not None


def inspect(runs, source):
    need(sha(source) == SOURCE and len(runs) == 6, "partial study")
    spec = json.loads(source)
    need(spec["anchor"] == PLAN and spec["execution"] is False, "different recipe")
    prior = 0
    workers = set()
    times = []
    rss = []
    controls = []
    observed = []
    frames = []
    for i, (item, role) in enumerate(zip(runs, ORDERS, strict=True)):
        start, doc, end = item["begin"], item["doc"], item["end"]
        name = f"capture413-{i}"
        argv = sha(
            encode(
                [
                    "/venv/bin/python",
                    "-B",
                    "-m",
                    "lab.portable_gpu.dream_matrix413_capture",
                    str(i),
                ]
            )
        )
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
        same(sorted(end), ["monitor", "stamp"])
        monitor = item["monitor"].encode("ascii")
        need(
            len(monitor) <= 4096
            and monitor.count(b"\n") == 2
            and monitor.endswith(b"\n"),
            "monitor size",
        )

        def fields(items):
            need(len(items) == len(dict(items)), "duplicate namespace field")
            return dict(items)

        child, exit_doc = [
            json.loads(line, object_pairs_hook=fields) for line in monitor.splitlines()
        ]
        same(exit_doc, {"exit-code": 0})
        need(
            set(child) == {"child-pid", *(k + "-namespace" for k in NS)}
            and all(index(n) for n in child.values())
            and len(set(child.values())) == 7
            and child["child-pid"] not in workers,
            "reused worker",
        )
        workers.add(child["child-pid"])
        result = end["monitor"]
        elapsed = result["elapsed_ns"]
        same(
            result,
            {
                "tag": name,
                "argv": argv,
                "elapsed_ns": elapsed,
                "status": 0,
                "children": [],
                "monitor": sha(monitor),
                "stdout": sha(encode(doc) + b"\n"),
                "stderr": item["stderr"],
            },
        )
        need(
            digest(item["stderr"])
            and index(elapsed)
            and index(start["start"])
            and index(end["stamp"])
            and prior < start["start"]
            and 0 < elapsed <= end["stamp"] - start["start"] <= 240_000_000_000,
            "overlapping or incomplete observation",
        )
        need(
            index(doc["peak_kib"]) and doc["peak_kib"] <= 12 * 1024 * 1024,
            "capture memory",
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
        prior = start["start"]
        times.append(elapsed)
        rss.append(doc["peak_kib"])
        need(
            type(doc["records"]) is list and len(doc["records"]) == len(BATCHES),
            "missing group",
        )
        reference = []
        snapshot = []
        inputs = set()
        for row, lengths in zip(doc["records"], BATCHES, strict=True):
            same(sorted(row), ["calls", "frames", "inputs", "lengths", "output"])
            same(row["lengths"], lengths)
            lo, hi = row["calls"]
            need(
                index(lo)
                and index(hi)
                and prior < lo < hi < end["stamp"]
                and hi - lo <= elapsed,
                "unordered native call",
            )
            prior = hi
            need(
                len(row["inputs"]) == len(row["output"]) == len(lengths)
                and all(digest(x) for x in row["inputs"])
                and all(
                    type(xs) is list and len(xs) == 2 and all(digest(x) for x in xs)
                    for xs in row["output"]
                ),
                "missing output identity",
            )
            inputs.update(row["inputs"])
            reference.append([row["inputs"], row["output"]])
            stages = row["frames"]
            need(
                type(stages) is list and len(stages) == (3 if role == "B" else 0),
                "wrong instrumentation",
            )
            for stage in stages:
                need(
                    set(stage) == {"routes", "values", "gate", "up"}
                    and all(digest(x) for x in stage.values()),
                    "missing activation",
                )
                snapshot.append((sum(lengths), stage))
        prior = end["stamp"]
        need(len(inputs) == 14, "reused prompt")
        controls.append(reference)
        if role == "B":
            need(digest(doc["private_sha"]), "no private binding")
            observed.append(doc["private_sha"])
            frames.append(snapshot)
        else:
            need(doc["private_sha"] is None, "instrumented control")
    for run in controls[1:]:
        same(run, controls[0])
    same(observed[0], observed[1])
    same(frames[0], frames[1])
    return {
        "control": sha(encode(controls[0])),
        "input": observed[0],
        "groups": len(BATCHES),
        "trajectories": 14,
        "layers": len(frames[0]),
        "outputs": len(controls) * 14,
        "elapsed_ns": sum(times),
        "rss_kib": max(rss),
        "end": prior,
        "measurement": "CPU_tensor_source_only",
        "gpu": False,
        "adopt": False,
    }, frames[0]


def private(frames, digest_, raw):
    """Match the private binary stream to the decoded public receipt."""
    import numpy as np

    need(
        type(raw) is bytes and sha(raw) == digest_ and len(frames) == 24,
        "wrong private capture",
    )
    items = []
    off = 0
    for i, (n, meta) in enumerate(frames):
        need(n == sum(BATCHES[i // 3]), "frame stride")
        ids = raw[off : off + 8 * n]
        off += 8 * n
        matrix = raw[off : off + 8192 * n]
        off += 8192 * n
        need(
            sha(ids) == meta["routes"] and sha(matrix) == meta["values"],
            "wrong private stage",
        )
        x = np.frombuffer(matrix, "<f4").reshape(n, oracle.DIM)
        need(
            np.isfinite(x).all()
            and all(len(set(ids[k : k + 8])) == 8 for k in range(0, len(ids), 8)),
            "invalid expert rows",
        )
        items.append((["blind", i // 3], i % 3, ids, None, x))
    need(off == len(raw), "unused inputs")
    return items
