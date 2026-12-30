"""Reconcile both processes and realign full row digests without re-running inference."""

import json
import struct
import zlib
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_segment_collect as study
from . import dream_sequence_audit as prev
from .dream_match import need

panel = study.panel
trace = study.worker.trace
LIMIT = 40 << 20


def unpack(raw):
    need(type(raw) is bytes and 0 < len(raw) < 16 << 20, "compressed size")
    stream = zlib.decompressobj()
    try:
        body = stream.decompress(raw, LIMIT + 1)
    except zlib.error as exc:
        raise ValueError("invalid trace") from exc
    need(
        stream.eof
        and len(body) <= LIMIT
        and not stream.unused_data
        and not stream.unconsumed_tail,
        "unbounded or trailing data",
    )
    obj = json.loads(body)
    need(
        type(obj) is dict and set(obj) == {"rows", "pool"} and encode(obj) == body,
        "noncanonical trace",
    )
    return obj


def stamps(data):
    return type(data) is list and len(data) == 2 and all(map(prev.digest, data))


def indices(a, n, pool, used):
    need(
        type(a) is list
        and len(a) == n
        and all(type(x) is int and 0 <= x < len(pool) for x in a),
        "invalid row digest",
    )
    used.update(a)


def layer(row, n, mask, b, pool, used):
    need(
        set(row) == {"ids", "workers", "stages", "conv", "state", "ranks"}
        and set(row["stages"]) == set(trace.ORDER)
        and len(row["ranks"]) == n,
        "missing stage",
    )
    for v in row["stages"].values():
        indices(v, n, pool, used)
    for k in ("conv", "state"):
        indices(row[k], 2, pool, used)
    for ranks in row["ranks"]:
        indices(ranks, 8, pool, used)
    ids = bytes.fromhex(row["ids"])
    need(ids.hex() == row["ids"] and len(ids) == 8 * n, "rank shape")
    for i, where in enumerate(row["stages"]["topk"]):
        ranks = ids[8 * i : 8 * (i + 1)]
        need(
            len(set(ranks)) == 8 and sha(struct.pack("<8i", *ranks)) == pool[where],
            "unbound expert order",
        )
    counts = Counter(ids)
    tiled = sum(1 << k for k, v in counts.items() if v >= 8 and mask & (1 << b))
    need(
        row["workers"] == [tiled.to_bytes(32, "little").hex()] * 2,
        "unexpected worker selection",
    )
    return bytes((tiled >> x) & 1 for x in ids)


def verify(key, row, pool, used):
    i, cut, mask, rep = key
    need(
        set(row) == {"key", "slot", "decode", "calls"}
        and encode([row["key"], row["slot"]]) == encode([key, int(rep == 1)])
        and len(row["decode"]) == 2
        and all(map(stamps, row["decode"])),
        "unexpected job or decode",
    )
    spans = panel.spans(i, cut)
    need(len(spans) == len(row["calls"]), "incomplete segments")
    choices = [bytearray() for _ in range(3)]
    before = None
    for (start, n), call in zip(spans, row["calls"], strict=True):
        expected = {"span", "output"} | ({"trace"} if pool is not None else set())
        need(
            set(call) == expected
            and encode(call["span"]) == encode([start, n])
            and stamps(call["output"]),
            "wrong segment",
        )
        if pool is None:
            continue
        t = call["trace"]
        need(
            set(t) == {"layers", "edge"}
            and set(t["edge"]) == set(trace.BOUND)
            and len(t["layers"]) == 3,
            "incomplete trace",
        )
        for idx in t["edge"].values():
            indices(idx, n, pool, used)
        for b, values in enumerate(t["layers"]):
            choices[b].extend(layer(values, n, mask, b, pool, used))
            if before is not None:
                need(
                    all(values[k][0] == before[b][k][1] for k in ("conv", "state")),
                    "lost recurrent state",
                )
        before = t["layers"]
    return b"".join(choices)


def align(row):
    calls = row["calls"]
    tr = [x["trace"] for x in calls]
    layers = []
    for b in range(3):
        group = [q["layers"][b] for q in tr]
        layers.append(
            {
                "stages": {
                    k: [x for v in group for x in v["stages"][k]] for k in trace.ORDER
                },
                "ranks": [x for v in group for x in v["ranks"]],
                "ids": "".join(v["ids"] for v in group),
                **{k: [group[0][k][0], group[-1][k][1]] for k in ("state", "conv")},
            }
        )
    return {
        "layers": layers,
        "edge": {k: [x for q in tr for x in q["edge"][k]] for k in trace.BOUND},
        "ends": [calls[-1]["output"], *row["decode"]],
    }


def reconcile(observed, stock):
    pool = observed["pool"]
    need(
        type(pool) is list
        and pool
        and all(map(prev.digest, pool))
        and len(pool) == len(set(pool)),
        "invalid digest pool",
    )
    records = {}
    used = set()
    for probe, rows in ((True, observed["rows"]), (False, stock)):
        keys = list(panel.jobs(probe))
        need(len(keys) == len(rows), "incomplete controls")
        for key, row in zip(keys, rows, strict=True):
            flags = verify(key, row, pool if probe else None, used)
            if not probe:
                control = records[(*key[:3], 0)]
                need(
                    row["decode"] == control["decode"]
                    and [c["output"] for c in row["calls"]]
                    == [c["output"] for c in control["calls"]],
                    "stock control drift",
                )
            elif key[-1]:
                ref = records[(*key[:3], 0)]
                need(
                    row["calls"] == ref["calls"] and row["decode"] == ref["decode"],
                    "slot or reverse drift",
                )
            else:
                records[key] = {**row, "flags": flags}
    need(len(used) == len(pool), "unreferenced observations")
    return {k[:3]: (align(v), v["flags"]) for k, v in records.items()}
