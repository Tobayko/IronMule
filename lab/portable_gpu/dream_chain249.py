"""Reconcile factorial contrasts without assigning measured speed or token labels."""

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_chain246 as plan
from . import dream_chain248 as oracle
from .dream_match import need


def check_counts(record, n):
    limit = {
        "activation": n * 512,
        "q8": n * 512,
        "scale": n * 16,
        "sum": n * 16,
        "down": n * 2048,
    }
    need(
        type(n) is int
        and 1 <= n <= 16
        and set(record) == {"gate", "up", "arms", "stages"}
        and all(
            type(record[k]) is int and 0 <= record[k] <= n * 512 for k in ("gate", "up")
        ),
        "invalid Q4 counts",
    )
    arms = record["arms"]
    stages = record["stages"]
    need(
        set(arms) == set(map(str, range(8)))
        and len(stages) == 14
        and all(len(bytes.fromhex(h)) == 32 for h in stages),
        "missing arm",
    )
    for j in range(8):
        v = arms[str(j)]
        need(
            set(v) == set(limit)
            and all(type(v[k]) is int and 0 <= v[k] <= lim for k, lim in limit.items()),
            "contrast range",
        )
        same_activation = stages[2 + 3 * (j // 2)] == stages[2]
        same_ds = stages[3 + 3 * (j // 2)] == stages[3]
        same_projection = stages[4 + 3 * (j // 2)] == stages[4]
        need(
            same_activation == (v["activation"] == 0)
            and same_ds == (v["q8"] == v["scale"] == v["sum"] == 0)
            and (not same_activation or same_ds)
            and (not same_ds or same_projection)
            and (not same_projection or v["down"] == arms[str(j % 2)]["down"])
            and (j != 0 or v["down"] == 0),
            "stage disagreement",
        )
        if j % 2:
            need(
                all(v[k] == arms[str(j - 1)][k] for k in limit if k != "down"),
                "changed upstream",
            )
    return arms


def summarize(rows, reference):
    result = {}
    for r, record in zip(rows, reference["records"], strict=True):
        n = len(r["slots"])
        values = check_counts(record, n)
        tag = r["tag"]
        group = tag[0] if tag[0] != "decode" else str(tag[1])
        counters = result.setdefault(
            group,
            {
                "routes": 0,
                "gate": 0,
                "up": 0,
                "arms": {str(i): Counter() for i in range(8)},
            },
        )
        counters["routes"] += n
        for key in ("gate", "up"):
            counters[key] += record[key]
        for j, v in values.items():
            counters["arms"][j].update(v)
    need(
        {k: v["routes"] for k, v in result.items()}
        == {"equal": 96, "mixed": 80, "44021": 16, "44117": 16},
        "different sample",
    )
    for v in result.values():
        v["arms"] = {k: dict(u) for k, u in v["arms"].items()}
    merges = reference["weighted"]
    need(set(merges) == {"44021", "44117"}, "missing weighted output")
    for key, summary in merges.items():
        changes, hashes = summary["changes"], summary["sha"]
        need(
            len(changes) == len(hashes) == 8
            and all(
                len(bytes.fromhex(h)) == 32
                and type(c) is int
                and 0 <= c <= 4096
                and (c == 0) == (h == hashes[0])
                and (result[key]["arms"][str(j)]["down"] > 0 or c == 0)
                for j, (c, h) in enumerate(zip(changes, hashes, strict=True))
            ),
            "inconsistent merge",
        )
        result[key]["weighted"] = changes
    return result


def private_check(model, folder, raw):
    """No executable loading. Reconstruct the frozen oracle from private inputs."""
    data, rows, samples = plan.prepare(
        model, folder, raw["ranks201.bin"], raw["source201.json"], raw["directory.bin"]
    )
    need(
        sha(data) == json.loads(raw["start.json"])["menu"]
        and encode(rows) + b"\n" == raw["panels246.json"],
        "different private operands",
    )
    regenerated = oracle.reference(rows, samples)
    need(
        encode(regenerated) + b"\n" == raw["expected248.json"],
        "private oracle mismatch",
    )
    return summarize(rows, regenerated)
