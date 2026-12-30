"""Audit concrete SM86 shared and shuffle routes, separate from visit counts."""

from __future__ import annotations

import struct
import zlib
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_fragments475_trace as tr
from . import dream_pipeline447_operands as data
from .dream_match import need

ROW = struct.Struct("<HH256H")
SIZE = struct.Struct("<I")
MAX = 4 + 1024 * ROW.size
KEYS = frozenset(("Matrix", "Shared4", "Scalar", "Shuffle"))
PLAN = "2b9ffc7e658f69fadcf071f9834a3fe34be2636586c2a0b28a4dbba8870e32fd"


def vectors(trace):
    need(type(trace) is bytes and 4 < len(trace) <= MAX, "witness bound")
    n = SIZE.unpack_from(trace)[0]
    need(len(trace) == 4 + n * ROW.size, "route span")
    return ROW.iter_unpack(trace[4:])


def dynamic(p):
    """The verified inner body runs twice. The second exit skips its branch."""
    frames = tr.loops(p)
    if len(frames) == 1:
        return tuple(range(p.begin, p.leave))
    (a, b), _ = frames
    return (*range(p.begin, b + 2), *range(a, b + 1), *range(b + 2, p.leave))


def check(trace, p, k, extra):
    path = tr.gen.path(k)
    sequence = [i for i in dynamic(p) if p.entries[i] in KEYS]
    need(len(sequence) * 8 <= 1024 and len(sequence) > 16, "window extent")
    cells = [data.target(path.local, i) for i in range(path.local.slots)]
    records = list(vectors(trace))
    need(len(records) == len(sequence) * 8, "omitted route")
    order = []
    all_repeated = []
    for step in range(8):
        start = step * len(sequence)
        expected = cells[step % len(cells)]
        seen = Counter()
        repeats = []
        trace_slice = []
        for i, (site, group, *base) in zip(
            sequence, records[start : start + len(sequence)], strict=True
        ):
            need(i == site and group == step + 1, "unknown producer or epoch")
            op = p.entries[i]
            if op == "Shuffle":
                need(max(base) < 32, "unknown shuffle")
                trace_slice.append([i, op, sha(bytes(base))])
                continue
            if op == "Matrix":
                tag = expected.get(tuple(base))
                need(
                    tag is not None and tag[0] in ("A", "B") and tag not in seen,
                    "wrong matrix fragment",
                )
                seen[tag] += 1
                trace_slice.append([i, op, list(tag)])
                continue
            width = 1 if op == "Scalar" else 4
            need(all(a % (width * 4) == 0 for a in base), "misaligned scale")
            for j in range(width):
                label = expected.get(tuple(a + 4 * j for a in base))
                need(label is not None and label[0] == "ds", "unknown shared operand")
                if seen[label]:
                    repeats.append([i, list(label)])
                seen[label] += 1
                trace_slice.append([i, op, list(label)])
        need(
            set(seen) == set(expected.values()) and len(seen) == 44,
            "dropped shared operands",
        )
        all_repeated.append(repeats)
        order.append(sha(encode(trace_slice)))
    need(256 * sum(map(len, all_repeated)) == extra, "uncounted duplicate")
    return {
        "digest": sha(trace),
        "vectors": len(records),
        "pass": order,
        "repeated": all_repeated,
        "surplus_per_block": extra,
        "unique_symbols_per_k": 44,
    }


def pack(table):
    need(
        type(table) is dict
        and 1 <= len(table) <= 44
        and all(sha(v) == d for d, v in table.items()),
        "unbound vectors",
    )
    chunks = []
    for key in sorted(table):
        slot = table[key]
        list(vectors(slot))
        chunks.append(slot)
    return zlib.compress(b"".join(chunks), 9)


def unpack(blob, steps):
    lengths = {}
    for job in steps:
        if "diagnostic" in job:
            continue
        pin, n = job["routes"], job["route_bytes"]
        need(
            tr.proof.digest(pin)
            and type(n) is int
            and 4 < n <= MAX
            and lengths.setdefault(pin, n) == n,
            "unbound size",
        )
    need(1 <= len(lengths) <= 44, "wrong view count")
    stream = tr.contract.inflate(blob, sum(lengths.values()))
    pos = 0
    table = {}
    for key in sorted(lengths):
        v = stream[pos : pos + lengths[key]]
        need(sha(v) == key, "route changed")
        list(vectors(v))
        table[key] = v
        pos += len(v)
    need(pos == len(stream), "unconsumed record")
    return table
