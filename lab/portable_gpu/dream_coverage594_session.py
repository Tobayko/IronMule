"""Fail-closed inventory and supervisor checks for a finite isolated study.

No launch or deployment path. An incomplete invocation is terminal. A
new process may resume only from an already verified whole-layer prefix.
Keep failure diagnostics even if they prevent a result being credited.
"""

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_coverage591_routes as assignment
from . import dream_coverage591_signature as codes
from . import dream_coverage593_forecast as fore
from .dream_match import need
from .dream_pairs494_counters import digest, same

ARGS = sha(encode(["/bin198/host"]))
EMPTY = sha(b"")
LENGTHS = ("ctas", "words", "bytes", "size")
NAMESPACES = {"cgroup", "ipc", "mnt", "net", "pid", "uts"}


def tag(ordinal):
    need(type(ordinal) is int and 0 <= ordinal < 4104, "unknown trial")
    return f"cover594a{ordinal:04}"


def sizes(row):
    need(
        type(row) is dict
        and set(row)
        == {
            "index",
            "ordinal",
            "kind",
            "order",
            "widths",
            "vectors",
            "size",
            "ctas",
            "words",
            "bytes",
            "carries",
            "answers",
            "stdout",
        },
        "invalid prediction fields",
    )
    widths = row["widths"]
    kind = row["kind"]
    need(
        type(widths) is list
        and 0 < len(widths) <= assignment.BATCH
        and kind in assignment.KINDS
        and all(
            type(w) is int and 0 <= w <= 16 and (w > 8) == (kind == "pair")
            for w in widths
        ),
        "incorrect path",
    )
    ctas = len(widths) * (16 if kind == "pair" else 8)
    words = 1024 * sum(widths)
    need(
        row["ctas"] == ctas
        and row["words"] == words
        and row["bytes"]
        == ctas * (codes.HEADER + codes.SITES[kind] * codes.trace.SITE.size) + 4 * words
        and row["size"]
        == 8
        + len(widths) * fore.reader.DESCRIPTOR.size
        + sum(
            2 * fore.reader.direct.SLAB + fore.reader.QUANTIZED * w for w in widths if w
        )
        and 0 < row["bytes"] < 8 << 20
        and 0 < row["size"] < 16 << 20
        and all(type(row[k]) is int for k in (*LENGTHS, "ordinal", "index"))
        and 0 <= row["ordinal"] < 4104
        and 0 <= row["index"] < 159
        and all(
            digest(row[k]) for k in ("order", "vectors", "answers", "stdout", "carries")
        ),
        "invalid receipt geometry",
    )


def inventory(records, plans):
    expected = assignment.summary(records)
    need(
        type(plans) is list and len(plans) == len(records) == 159,
        "missing physical layer",
    )
    total = Counter()
    visited = 0
    for i, (doc, group) in enumerate(zip(records, plans, strict=True)):
        need(type(group) is list and len(group) == doc["batches"], "missing jobs")
        counts = Counter()
        ordered = []
        last = -1
        for row in group:
            sizes(row)
            path = assignment.KINDS.index(row["kind"])
            need(
                i == row["index"]
                and visited == row["ordinal"]
                and path >= last
                and (path != last or ordered[-1][1] == assignment.BATCH),
                "unexpected ordering or cut",
            )
            counts.update(row["widths"])
            ordered.append([row["kind"], len(row["widths"]), row["order"]])
            total.update({k: row[k] for k in LENGTHS})
            visited += 1
            last = path
        need(
            [counts[j] for j in range(17)] == doc["widths"]
            and sha(encode(ordered)) == doc["work"],
            "changed group order",
        )
    need(
        expected["batches"] == visited == 4104
        and expected["ctas"] == total["ctas"]
        and expected["assigned"] * 1024 == total["words"] == 87220224,
        "incomplete workload",
    )
    return {
        **expected,
        "out_bytes": total["bytes"],
        "in_bytes": total["size"],
        "words": total["words"],
    }


def permit(plan, seed, programs, binary, at):
    sizes(plan)
    need(
        type(at) is int
        and at > 0
        and digest(seed)
        and digest(binary)
        and programs == codes.trace.ir.PINS,
        "unknown worker",
    )
    return {
        "tag": tag(plan["ordinal"]),
        "start": at,
        "seed": seed,
        "plan": sha(encode(plan)),
        "program": programs[plan["kind"]],
        "binary": binary,
        "input": plan["vectors"],
        "device": False,
    }


def _monitor(data):
    need(
        type(data) is bytes
        and 0 < len(data) <= 4096
        and data.isascii()
        and data.endswith(b"\n")
        and data.count(b"\n") == 2,
        "unbound supervisor",
    )

    def unique(items):
        need(len(dict(items)) == len(items), "duplicate monitor key")
        return dict(items)

    first, exit_row = (
        json.loads(line, object_pairs_hook=unique) for line in data.splitlines()
    )
    need(
        type(first) is dict
        and set(first) == {"child-pid", *(k + "-namespace" for k in NAMESPACES)}
        and all(type(v) is int and v > 0 for v in first.values())
        and len(set(first.values())) == 7,
        "missing isolation",
    )
    same(exit_row, {"exit-code": 0})
    return first["child-pid"]


def verify(plan, session, claim, result, monitor, previous, workers):
    """Bind exact inputs, independent expected output and process status."""
    need(
        type(claim) is dict
        and "start" in claim
        and type(result) is dict
        and set(result)
        == {"step", "end", "ticket", "answers", "carries", "words", "device"}
        and type(result["step"]) is dict
        and "elapsed_ns" in result["step"]
        and type(result["words"]) is int
        and type(monitor) is bytes,
        "invalid response fields",
    )
    same(
        claim,
        permit(
            plan, session["seed"], session["views"], session["binary"], claim["start"]
        ),
    )
    need(
        type(previous) is int
        and previous < claim["start"]
        and type(result["end"]) is int
        and result["end"] > claim["start"],
        "overlap",
    )
    step = result["step"]
    observed = step["elapsed_ns"]
    need(
        type(observed) is int
        and 0 < observed <= result["end"] - claim["start"]
        and observed <= 120_000_000_000
        and result["ticket"] == sha(encode(claim))
        and result["answers"] == plan["answers"]
        and result["carries"] == plan["carries"]
        and result["words"] == plan["words"]
        and result["device"] is False,
        "unproven completion",
    )
    same(
        step,
        {
            "argv": ARGS,
            "tag": claim["tag"],
            "elapsed_ns": observed,
            "status": 0,
            "children": [],
            "stdout": plan["stdout"],
            "stderr": EMPTY,
            "monitor": sha(monitor),
        },
    )
    pid = _monitor(monitor)
    need(pid not in workers, "reused worker receipt")
    workers.add(pid)
    return result["end"]


def prefix(observed, groups):
    """Validate a filesystem inventory at restart, including incomplete steps."""
    need(type(observed) is set and len(groups) == 159, "invalid pending set")
    available = set(observed)
    length = 0
    for i, group in enumerate(groups):
        expected = {f"covered594-{i:03}.json"}
        for row in group:
            name = tag(row["ordinal"])
            expected.update(
                {
                    name + ".monitor",
                    "started-" + name + ".json",
                    "checked-" + name + ".json",
                }
            )
        if not available:
            break
        need(expected <= available, "unclosed invocation or partial layer")
        available.difference_update(expected)
        length += 1
    need(not available, "unknown receipt")
    return length
