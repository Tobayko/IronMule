"""Token-major reference evidence, independent of sorting, tiling and launches.

The raw CPU observer and weight banks stay private. Check the prior coverage,
complete layer signatures and hashes before interpreting any new replay. A
hash of an output is only a binding. The worker must compare all its bytes.
"""

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_holdout661_verify as capture
from . import dream_transcript671_benchmark as benchmark
from .dream_match import need
from .dream_pairs494_counters import digest, get, same, unpack

STUDY = "1186a863ffa9fe663c8e19c4e7e11f8860b6308907cf7c3f9b0e5210464bf596"
DEVICE_FREE = benchmark.RIGHTS
WORDS = 69574656
ASSIGNMENTS = 22648
LENGTHS = tuple(n for group in capture.WIDTHS for n in group)


def commitment(value):
    return sha(encode(value))


def coverage(counts, bank, previous, answer):
    """Classify previously unseen experts locally for this layer, never by id alone."""
    names = {str(i) for i in range(256)}
    need(
        type(counts) is list
        and len(counts) == 256
        and all(type(n) is int and n >= 0 for n in counts)
        and sum(counts) == ASSIGNMENTS,
        "wrong assignment coverage",
    )
    need(
        type(bank) is dict
        and bank.keys() == names
        and type(previous) is dict
        and bool(previous)
        and previous.keys() <= names
        and type(answer) is dict,
        "missing expert",
    )
    need(
        all(
            type(pair) is list and len(pair) == 2 and all(map(digest, pair))
            for pair in bank.values()
        ),
        "invalid weight plane",
    )
    selected = {str(i) for i, n in enumerate(counts) if n}
    same(previous, {k: bank[k] for k in previous})
    same(answer, {k: bank[k] for k in selected})
    extra = selected - previous.keys()
    return {
        "pairs": len(selected),
        "additional": len(extra),
        "assignments": sum(counts[int(k)] for k in extra),
    }


def progress(points, counts, duration):
    need(
        type(points) is list
        and len(points) == 16
        and type(duration) is int
        and duration > 0,
        "invalid reference progress",
    )
    last = 0
    for i, point in enumerate(points, 1):
        need(
            type(point) is list
            and len(point) == 3
            and type(point[2]) is int
            and last < point[2] <= duration,
            "stale progress clock",
        )
        same(point[:2], [i * 16, sum(counts[: i * 16])])
        last = point[2]


def check_layer(i, item, expected, fresh, seen, bank, start, end, trail):
    need(
        type(item) is dict
        and all(
            type(item[k]) is int and item[k] > 0
            for k in ("started", "elapsed", "cpu_ns", "peak_kib")
        )
        and item["layer"] == i
        and start < item["started"] < item["started"] + item["elapsed"] <= end,
        "wrong reference worker",
    )
    proof = item["proof"]
    signs = proof["inputs"]
    need(
        type(signs) is list
        and len(signs) == len(LENGTHS) == 37
        and len(expected) == len(fresh) == 37,
        "dropped graph",
    )
    hist = [0] * 256
    for graph, (row, n, meta, h) in enumerate(
        zip(signs, LENGTHS, expected, fresh, strict=True)
    ):
        need(
            type(h) is list
            and len(h) == 256
            and all(type(c) is int and 0 <= c <= n for c in h)
            and sum(h) == 8 * n
            and meta["index"] == graph * 3 + i
            and meta["map"] == commitment(h),
            "wrong layer",
        )
        hist = [a + b for a, b in zip(hist, h, strict=True)]
        same(
            row,
            {
                "ids": meta["ids"],
                "activation": meta["activation"],
                "n": n,
                "packed": row["packed"],
                "output": row["output"],
            },
        )
        need(
            all(digest(row[k]) for k in ("ids", "activation", "packed", "output")),
            "bad reference digest",
        )
    progress(trail, hist, item["elapsed"])
    extras = coverage(hist, bank, seen, proof["banks"])
    need(
        proof["experts"] == extras["pairs"]
        and proof["operators"] == commitment(proof["banks"])
        and digest(proof["direct"])
        and proof["assignments"] == ASSIGNMENTS
        and proof["fused_words"] == WORDS // 3,
        "misbound answer",
    )
    split = proof["split_fused_different"]
    need(
        type(split) is dict
        and set(split) == {"gate", "up"}
        and all(type(n) is int and 0 <= n <= WORDS // 6 for n in split.values()),
        "bad split count",
    )
    return extras | {"split_different": sum(split.values())}


def _layers(runs):
    flat = []
    for row in runs:
        for record in row["frames"]:
            flat.extend(record["layers"])
    return flat


def verify(raw):
    start = get(raw, "start676")
    proof = get(raw, "reference676")
    base = get(raw, "before592")
    old = get(raw, "reference592")
    banks = get(raw, "banks676")
    capture_record = get(raw, "accepted661")
    producer = get(raw, "response664")
    summary = get(raw, "decision663")
    benchmark.pins(raw, start["pins"])
    benchmark.no_rights(start, proof, summary, producer["proof"])
    need(
        sha(raw["plan676.md"]) == STUDY
        and start["model"] == capture.MODEL == base["model"]
        and start["rules"] == commitment(base) == old["seed"]
        and proof["source"] == start["reference"] == commitment(old)
        and start["operators"] == sha(raw["banks676.json"])
        and start["fresh"] == commitment(capture_record)
        and start["producer"] == commitment(producer)
        and commitment(start) == proof["seed"]
        and proof["fused_words"] == WORDS
        and proof["wall_ns"] == proof["end"] - proof["start"] > 0
        and start["size"] * 3 == 4 * WORDS
        and producer["end"] < start["t"] < proof["start"],
        "unbound reference",
    )
    same(summary["next"], "isolated_reader")
    same(summary["complete"]["volume"], start["submitted"])
    same(start["submitted"]["submitted_words"], WORDS)
    old_inputs = get(raw, "outcome661")
    layers = json.loads(unpack(raw["expected663.z"]))
    same(start["order"], commitment([row["layer"] for row in layers]))
    same([row["identity"] for row in layers], old_inputs)
    runs = get(raw, "groups661")
    frames = _layers(runs[1]["doc"]["records"])
    same(frames, _layers(runs[3]["doc"]["records"]))
    maps = [
        h for case in get(raw, "maps661") for block in case["blocks"] for h in block
    ]
    need(
        len(frames) == len(maps) == len(old_inputs) == 111
        and len(banks) == len(proof["receipts"]) == len(proof["progress"]) == 3,
        "missing execution",
    )
    ids = []
    for row, r in zip(old_inputs, frames, strict=True):
        same(row["ids"], r["routes"])
        ids.append(row | {"activation": r["values"]})
    cpus = 0
    headers = []
    evidence = []
    for i in range(3):
        current = get(raw, "layer676-" + str(i))
        before = get(raw, "layer592-" + str(i))
        need(
            commitment(before) == old["receipts"][i]
            and before["layer"] == i
            and commitment(current) == proof["receipts"][i],
            "replaced reference",
        )
        headers.append(
            check_layer(
                i,
                current,
                ids[i::3],
                maps[i::3],
                before["proof"]["banks"],
                banks[i],
                proof["start"],
                proof["end"],
                proof["progress"][i],
            )
        )
        cpus += current["cpu_ns"]
        evidence.append(current["proof"]["inputs"])
    same(proof["cpu_ns"], cpus)
    total = Counter()
    for header in headers:
        total.update(header)
    return dict(
        layers=headers,
        total=dict(total),
        words=WORDS,
        cpu_ns=cpus,
        wall_ns=proof["wall_ns"],
        reference=commitment(proof),
        **DEVICE_FREE,
    ), [evidence[i % 3][i // 3] for i in range(111)]
