"""Independent post-run address audit on public histograms.

Do not use the ordered private routes or V591 carry formulas here. Build
slot pairs from the right edge, then count the byte offsets reaching each
low-word boundary. Normalizing a positive expert to expert 1 is exact:
one complete expert already exceeds both weight pointer distances.
"""

from collections import Counter
from functools import lru_cache
from struct import Struct

from ironmule import expert_table, expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_coverage594_session as series
from .dream_match import need
from .dream_pairs494_counters import same

WRAPS = Struct("<5Q")


@lru_cache(maxsize=32)
def _load(later, paired, side, block):
    # Every block reads both banks. Count their replicated headers
    # separately from the eight 16-byte payloads in each K slab.
    span = 64 if paired else 128
    total = 0
    for row in range(span):
        y = 512 * later + 64 * block + 32 * side + 8 * (row // 16) + row % 8
        threshold = (16, 256)[(row >> 3) & 1]
        for k in range(8):
            addr = 144 * (8 * y + k)
            total += (256 // span) * int(addr >= threshold)
            total += sum(addr + 16 * i >= threshold for i in range(1, 9))
    return total


@lru_cache(maxsize=64)
def _activation(initial, width):
    # With at least two tokens even the second slab starts after the
    # boundary. For the first slab, masked requests select the base.
    padded = 16 if width > 8 else 8
    first = sum(
        144 * initial + (144 * i + 16 * v if i < width else 0) >= 272
        for i in range(padded)
        for v in range(9)
    )
    return first + 15 * padded * 9


@lru_cache(maxsize=256)
def _write(last, width, side, block):
    # A row index is local to one of the two output planes. Only the
    # final normalized rank can point into the first 1024 bytes.
    return sum(
        2048 * (width - int(last) - i) + 4 * (64 * block + 32 * side + j) >= 1024
        for i in range(width)
        for j in range(32 if width > 8 else 64)
    )


def _wraps(n, expert, low, width, slots):
    need(
        (width > 8) == (len(slots) == 2)
        and 0 <= width <= min(n, 16)
        and 0 <= low <= 8 * n - width,
        "invalid physical range",
    )
    addresses = bytearray()
    for side, slot in enumerate(slots):
        offsets = (4, 8, 12) if width else (4, 8)
        descriptor = 256 * sum(16 * slot + off >= 32 for off in offsets)
        for block in range(8):
            if width:
                counters = (
                    _load(int(expert > 0), width > 8, side, block),
                    _activation(min(2, low), width),
                    sum(4 * (low + i) >= 16 for i in range(width)),
                    descriptor,
                    _write(low + width == 8 * n, width, side, block),
                )
            else:
                counters = (0, 0, 0, descriptor, 0)
            addresses.extend(WRAPS.pack(*counters))
    return bytes(addresses)


def design(counts):
    """Derive both ordered, bounded job lists with no private column IDs."""
    n = expert_tiles.size(counts)
    descriptors = expert_table.reference(counts)
    raw = bytearray()
    pairs = {}
    for i, (e, low, hi, tag) in enumerate(descriptors):
        code = expert_table.word(series.assignment.producer.LAYOUT, e, max(0, tag))
        raw.extend(expert_table.ROW.pack(e, low, hi, code))
        if tag > 8:
            pairs[e, low] = i
    workers = {k: [] for k in series.assignment.KINDS}
    used = set()
    for i, (e, low, hi, tag) in enumerate(descriptors):
        if tag > 8:
            continue
        slots = (i,)
        width = hi - low
        if tag > 0:
            partner = pairs.pop((e, hi), None)
            need(
                partner is not None
                and descriptors[partner] == (e, hi, hi + tag, tag + 8),
                "unmatched right half",
            )
            slots += (partner,)
            width += tag
        need(used.isdisjoint(slots), "reused descriptor")
        used.update(slots)
        workers["pair" if tag > 0 else "single"].append(
            (width, _wraps(n, e, low, width, slots))
        )
    need(not pairs and used == set(range(n + 256)), "missing descriptor")
    groups = []
    for kind, body in workers.items():
        for i in range(0, len(body), series.assignment.BATCH):
            rows = body[i : i + series.assignment.BATCH]
            groups.append(
                {
                    "kind": kind,
                    "widths": [v for v, _ in rows],
                    "carries": sha(b"".join(w for _, w in rows)),
                }
            )
    return sha(raw), groups


def validate(counts, producer, identity, layout, plans):
    n = expert_tiles.size(counts)
    table, jobs = design(counts)
    need(
        n == producer["n"] == identity["n"]
        and 8 * n == layout["assigned"]
        and table == producer["table"]
        and sha(encode(list(counts))) == identity["map"] == producer["map"]
        and identity["ids"] == producer["ids"]
        and identity["index"] == layout["index"]
        and identity["layer"] == layout["layer"]
        and producer["hardware"] is False,
        "switched graph",
    )
    same([{k: plan[k] for k in ("kind", "widths", "carries")} for plan in plans], jobs)
    pop = Counter(v for job in jobs for v in job["widths"])
    same([pop[i] for i in range(17)], layout["widths"])
    need(
        layout["idle"] == producer["empty"]
        and layout["pairs"] == producer["grouped"]
        and sum(w * f for w, f in pop.items()) == 8 * n,
        "reader and writer routes disagree",
    )
    return sha(encode(jobs))
