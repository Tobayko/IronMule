"""Independent exact cover checks for every allowed J8 column count."""

from collections import Counter
from hashlib import shake_256
from struct import pack

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_tail259 as rules
from .dream_match import need


def synthetic(n, image):
    """Shape-only, wave-like stress cases. No timing or actual arrival claims."""
    need(
        type(n) is int and 2 <= n <= 256 and DIGEST.fullmatch(image),
        "bad stress parameters",
    )
    data = shake_256(bytes.fromhex(image) + pack("<I", n)).digest(64 * n + 32)
    common = bytes(data[0] + i * 13 & 255 for i in range(8))
    # Saturate one run at every possible terminal distance.
    yield "same", common * n
    # Change active experts at a seed-dependent point in the compact prompt.
    split = 1 + int.from_bytes(data[:2], "little") % (n - 1)
    first, second = (data[2], data[3])
    yield (
        "change",
        bytes(
            (19 * j + (first if i < split else second) + i // 7) & 255
            for i in range(n)
            for j in range(8)
        ),
    )
    # Each token has distinct choices, with no restriction on expert multiplicity.
    buf = bytearray()
    for i in range(n):
        values = list(dict.fromkeys(data[32 + i * 64 : 32 + (i + 1) * 64]))
        need(len(values) >= 8, "insufficient random data")
        buf += bytes(values[:8])
    yield "diverse", bytes(buf)


def inputs(raw, image):
    for held in (False, True):
        for tag, values in rules.inputs(raw, held=held):
            group = tag.split("-")[0] + ("_reserved" if held else "_fit")
            yield group, values
    for n in range(2, 257):
        yield from synthetic(n, image)


def prepare(raw, image):
    rows = []
    output = bytearray()
    vectors = bytearray()
    totals = {}
    fits, held = set(), set()
    for group, ids in inputs(raw, image):
        n = len(ids) // 8
        packet, plan, info = rules.oracle(ids)
        if group.endswith("_fit"):
            fits.add(sha(ids))
        elif group.endswith("_reserved"):
            held.add(sha(ids))
        # Compare with the predecessor's separate, forward sorting algorithm.
        forward = rules.reference.group(packet[1])
        need(len(forward) == info["active"] - info["pairs"], "nonmaximal matching")
        stats = totals.setdefault(group, Counter())
        stats.update(info)
        stats["examples"] += 1
        stats["empty_opportunity"] += int(not info["pairs"])
        vectors += pack("<i", n) + ids
        words = b"".join(pack("<3i", *job) for job in plan)
        output += words
        rows.append((group, n, sha(ids), sha(words)))
    need(not fits & held and len(held) > 0, "overlap in archived input partitions")
    vectors = pack("<i", len(rows)) + vectors
    need(len(vectors) <= 4 << 20 and len(output) <= 8 << 20, "unbounded stress worker")
    summary = {
        "policy": sha(encode(rules.plan(raw))),
        "image": image,
        "source": sha(raw["ranks201.bin"]),
        "menu": sha(vectors),
        "pages": sha(output),
        "panels": sha(encode(rows)),
        "bytes": len(output),
        "cases": len(rows),
        "independent_clock_labels": 0,
        "summaries": {k: dict(v) for k, v in totals.items()},
    }
    return bytes(vectors), bytes(output), summary
