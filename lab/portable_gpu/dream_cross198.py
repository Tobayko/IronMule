"""Audit the bounded C++20 stimulus builder against independent rank oracles."""

import struct
from itertools import product

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_cross197 as cross
from . import dream_store186 as back
from .dream_match import need

vectors = cross.vectors


def prepare(reference):
    rows = []
    prefix = bytearray()
    for held, sizes in enumerate(cross.shapes(reference)):
        for n, j in sizes:
            groups, summary = cross.design(n, j)
            for cell in groups:
                prefix.extend(struct.pack("<ii", n, j))
                prefix.extend(b"".join(cell))
            rows.append({"n": n, "width": j, "extra": bool(held), "arms": summary})
    return struct.pack("<i", len(rows) * len(cross.MODES)) + prefix, rows


def prediction(cell, tables):
    out = []
    for a, b in product(range(4), repeat=2):
        touched = {
            item
            for k, v in zip(cell[a], cell[b], strict=True)
            if k != v
            for item in (k, v)
        }
        # The affected experts partition the same interval. Count both
        # empty and occupied overflow records, plus every affected seam.
        ids = [t for t, (e, *_) in enumerate(tables[a]) if e in touched]
        need(
            ids == [t for t, (e, *_) in enumerate(tables[b]) if e in touched],
            "changing seam span",
        )
        need(
            all(
                t in ids or before == after
                for t, (before, after) in enumerate(
                    zip(tables[a], tables[b], strict=True)
                )
            ),
            "foreign descriptor",
        )
        out.append(ids)
    return out


def expected(designs):
    wire = bytearray()
    details = []
    for item in designs:
        n, j = item["n"], item["width"]
        for mode, summary in zip(cross.MODES, item["arms"], strict=True):
            group = cross.quartet(n, j, mode)
            need(cross.validate(group, n, j) == summary, "different assignment")
            tables = []
            for picks in group:
                table, dst = vectors.arrays(picks, j)
                if (n, j) in ((110, 8), (298, 16)):
                    back.bind(picks, j, table, dst)
                inv = np.empty_like(dst)
                inv[dst] = np.arange(len(dst))
                tables.append(table.tolist())
                wire.extend(table.tobytes() + dst.tobytes() + inv.tobytes())
            indices = prediction(group, tables)
            counts = list(map(len, indices))
            for ids in indices:
                wire.extend(struct.pack(f"<{1 + len(ids)}i", len(ids), *ids))
            details.append(
                {
                    "n": n,
                    "width": j,
                    "mode": mode,
                    "full_records": len(tables[0]),
                    "writes": counts,
                }
            )
    return bytes(wire), details


def decode(raw, designs, reference):
    """Treat the scalar worker as untrusted. Also verify the dense down direction."""
    need(
        encode(prepare(reference)[1]) == encode(designs), "incomplete design inventory"
    )
    return check_maps(raw, designs)


def check_maps(raw, designs):
    """Check individual maps. Only decode verifies complete input coverage."""
    target, records = expected(designs)
    transitions = iter(records)
    need(type(raw) is bytes and target == raw, "native mapper mismatch")
    offset = 0
    for item in designs:
        n, j = item["n"], item["width"]
        size = 8 * n
        tiles = (size + j - 1) // j + 256
        slots = tiles * 4 + size * 2
        for mode in cross.MODES:
            for ranks in cross.quartet(n, j, mode):
                words = np.frombuffer(raw, "<i4", slots, offset)
                offset += 4 * slots
                ids, inv = words[-size * 2 : -size], words[-size:]
                direct = np.argsort(np.frombuffer(ranks, "u1"), kind="stable")
                need(
                    np.array_equal(ids, direct)
                    and np.array_equal(inv[ids], np.arange(size))
                    and np.array_equal(vectors.dual.forward(direct, 8), ids),
                    "incorrect mover",
                )
            offset += 64 + 4 * sum(next(transitions)["writes"])
    need(offset == len(raw), "uncovered bytes")
    active = [v for r in records for v in r["writes"] if v]
    primary = [r for r in records if r["n"] == 110]
    need(
        len(active) == 12 * len(records)
        and len(primary) == 3
        and all(r["writes"] == primary[0]["writes"] for r in primary),
        "incomplete transitions",
    )
    return {
        "actual": sha(raw),
        "bytes": len(raw),
        "records": records,
        "groups": len(records),
        "checks": 16 * len(records),
        "changes": len(active),
        "writes": [min(active), max(active)],
        "negative_checks": 12 * len(records),
        "primary": primary[0],
        "table": sha(encode(designs)),
        "gpu": False,
        "service": False,
        "timing_gain": None,
    }
