"""Receipts for a one-shot, three-image CPU verification of recorded routes.

Code and data are identified separately. A verified layer is the smallest
resume point. The supervisor must independently close every invocation.
"""

from collections import Counter

from ironmule import expert_dispatch_batches as batches
from ironmule._experience_store import encode, sha

from . import dream_tensor639_forecast as fore
from .dream_match import need
from .dream_pairs494_counters import digest, same

# isort: split
from . import dream_coverage594_session as previous

LENGTHS = previous.LENGTHS
NAMESPACES = previous.NAMESPACES


def tag(ordinal):
    need(type(ordinal) is int and ordinal in range(fore.Q), "unknown trial")
    return f"trace640a{ordinal:04}"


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
        "unknown byte commitment",
    )
    widths = row["widths"]
    kind = row["kind"]
    need(
        type(widths) is list
        and 0 < len(widths) <= batches.LIMIT
        and kind in batches.IMAGES
        and all(batches.mode(w, False) == kind for w in widths),
        "different path",
    )
    ctas = len(widths) * (16 if kind == "pair" else 8)
    words = sum(widths) * 1024
    reader = fore.fore.reader
    src = (
        8
        + len(widths) * reader.DESCRIPTOR.size
        + sum(2 * reader.direct.SLAB + reader.QUANTIZED * w for w in widths if w)
    )
    out = (
        ctas * (fore.stats.HEADER.size + fore.ir.VIEW[kind] * fore.stats.SITE.size)
        + 4 * words
    )
    need(
        all(type(row[k]) is int for k in (*LENGTHS, "ordinal", "index"))
        and row["index"] in range(fore.N)
        and row["ordinal"] in range(fore.Q)
        and row["ctas"] == ctas
        and row["words"] == words
        and row["size"] == src < 16 << 20
        and row["bytes"] == out < 8 << 20
        and all(
            digest(row[k]) for k in ("order", "vectors", "answers", "stdout", "carries")
        ),
        "unrecognized command geometry",
    )


def inventory(records, plans, ordering):
    target = previous.assignment.summary(records)
    need(
        type(plans) is list
        and type(ordering) is list
        and len(plans) == len(ordering) == fore.N,
        "incomplete physical census",
    )
    visited = 0
    totals = Counter()
    by_mode = Counter()
    for i, (layer, data, key) in enumerate(zip(records, plans, ordering, strict=True)):
        expected = batches.expected(layer["widths"])
        need(type(data) is list and len(expected) == len(data), "changed cuts")
        hist = Counter()
        group = []
        for row, (kind, count) in zip(data, expected, strict=True):
            sizes(row)
            need(
                row["index"] == i
                and row["ordinal"] == visited
                and row["kind"] == kind
                and len(row["widths"]) == count,
                "lost command order",
            )
            visited += 1
            by_mode[kind] += 1
            hist.update(row["widths"])
            totals.update({k: row[k] for k in LENGTHS})
            group.append([kind, count, row["order"]])
        need(
            [hist[j] for j in range(17)] == layer["widths"]
            and sha(encode(group)) == key,
            "reordered descriptors",
        )
    need(
        totals["ctas"] == target["ctas"] == fore.SLICES
        and visited == fore.Q
        and target["assigned"] * 1024 == totals["words"] == fore.WORDS
        and by_mode == {"single": 3188, "fold": 663, "pair": 337},
        "changed work",
    )
    return target | {
        "prior_batches": target["batches"],
        "batches": visited,
        "images": dict(by_mode),
        "words": totals["words"],
        "in_bytes": totals["size"],
        "out_bytes": totals["bytes"],
    }


def permit(plan, seed, programs, binary, at):
    sizes(plan)
    need(
        type(at) is int
        and at > 0
        and digest(seed)
        and binary == fore.BINARY
        and programs == fore.ir.PINS,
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


def verify(plan, session, claim, result, monitor, last, workers):
    need(
        type(session) is dict
        and set(session)
        == {"seed", "views", "binary", "order", "start", "device", "grant", "service"}
        and all(session[k] is False for k in ("device", "grant", "service"))
        and digest(session["order"])
        and type(session["start"]) is int
        and type(last) is int
        and 0 < session["start"] <= last,
        "invalid authority",
    )
    need(
        type(claim) is dict
        and "start" in claim
        and type(result) is dict
        and set(result)
        == {"step", "end", "ticket", "answers", "carries", "words", "device"}
        and type(result["step"]) is dict
        and "elapsed_ns" in result["step"]
        and type(workers) is set,
        "bad completion record",
    )
    same(
        claim,
        permit(
            plan, session["seed"], session["views"], session["binary"], claim["start"]
        ),
    )
    step = result["step"]
    cost = step["elapsed_ns"]
    need(
        type(result["end"]) is int
        and last < claim["start"] < result["end"]
        and type(cost) is int
        and 0 < cost <= result["end"] - claim["start"]
        and cost <= 120_000_000_000
        and result["ticket"] == sha(encode(claim))
        and result["answers"] == plan["answers"]
        and result["carries"] == plan["carries"]
        and type(result["words"]) is int
        and result["words"] == plan["words"]
        and result["device"] is False
        and type(monitor) is bytes,
        "unproven completion",
    )
    same(
        step,
        {
            "argv": previous.ARGS,
            "tag": claim["tag"],
            "elapsed_ns": cost,
            "status": 0,
            "children": [],
            "stdout": plan["stdout"],
            "stderr": previous.EMPTY,
            "monitor": sha(monitor),
        },
    )
    pid = previous._monitor(monitor)
    need(pid not in workers, "reused supervisor report")
    workers.add(pid)
    return result["end"]


def prefix(observed, groups):
    """Only whole, ordered layers may be reused after full receipt verification."""
    need(type(observed) is set and len(groups) == fore.N, "invalid pending set")
    remaining = set(observed)
    size = 0
    ordinal = 0
    for i, group in enumerate(groups):
        need(group, "empty layer")
        expected = {f"covered640-{i:03}.json"}
        for row in group:
            need(row["ordinal"] == ordinal and row["index"] == i, "stale schedule")
            name = tag(ordinal)
            expected.update(
                {
                    name + ".monitor",
                    "started-" + name + ".json",
                    "checked-" + name + ".json",
                }
            )
            ordinal += 1
        if not remaining:
            break
        need(expected <= remaining, "unclosed invocation or partial layer")
        remaining.difference_update(expected)
        size += 1
    need(not remaining, "unknown receipt")
    return size
