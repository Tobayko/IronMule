"""Independent route, address and cut verification without private activations."""

from collections import Counter
from functools import lru_cache

from ironmule import expert_table, expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_tensor639_forecast as fore
from .dream_match import need
from .dream_pairs494_counters import same

# isort: split
from . import dream_coverage595_geometry as original


@lru_cache(maxsize=64)
def activation(low, width):
    """Count first-slab wrap events, including zero-filled packet addresses."""
    capacity = 4 if width <= 2 else 8 if width <= 8 else 16
    first = 0
    for vector in range(9 * capacity):
        selected = vector if vector < 9 * width else 0
        first += 144 * low + 16 * selected >= 272
    return first + 15 * 9 * capacity


def wraps(n, e, low, width, slots):
    raw = bytearray()
    for side, slot in enumerate(slots):
        offsets = (4, 8, 12) if width else (4, 8)
        descriptor = 256 * sum(16 * slot + v >= 32 for v in offsets)
        for block in range(8):
            values = (0, 0, 0, descriptor, 0)
            if width:
                values = (
                    original._load(int(e > 0), width > 8, side, block),
                    activation(min(low, 2), width),
                    sum(4 * (low + j) >= 16 for j in range(width)),
                    descriptor,
                    original._write(low + width == 8 * n, width, side, block),
                )
            raw.extend(original.WRAPS.pack(*values))
    return bytes(raw)


def design(counts):
    n = expert_tiles.size(counts)
    descriptors = expert_table.reference(counts)
    expected = bytearray()
    partners = {}
    for i, (e, lo, hi, tag) in enumerate(descriptors):
        word = expert_table.word(fore.fore.assignment.producer.LAYOUT, e, max(0, tag))
        expected.extend(expert_table.ROW.pack(e, lo, hi, word))
        if tag > 8:
            need((e, lo) not in partners, "duplicated right panel")
            partners[e, lo] = i
    records = {"single": [], "fold": [], "pair": []}
    used = set()
    for i, (e, lo, hi, tag) in enumerate(descriptors):
        if tag > 8:
            continue
        slots = (i,)
        width = hi - lo
        if tag > 0:
            end = partners.pop((e, hi), None)
            need(
                end is not None and descriptors[end] == (e, hi, hi + tag, tag + 8),
                "lost seam",
            )
            width += tag
            slots += (end,)
        need(
            0 <= width <= min(n, 16)
            and 0 <= lo <= 8 * n - width
            and used.isdisjoint(slots)
            and (width > 8) == (len(slots) == 2),
            "invalid pair",
        )
        used.update(slots)
        name = "pair" if tag > 0 else "fold" if 0 < width < 3 else "single"
        records[name].append((width, wraps(n, e, lo, width, slots)))
    need(not partners and used == set(range(n + 256)), "lost descriptor")
    groups = []
    for name, bucket in records.items():
        for k in range(0, len(bucket), 12):
            rows = bucket[k : k + 12]
            groups.append(
                {
                    "kind": name,
                    "widths": [a for a, _ in rows],
                    "carries": sha(b"".join(v for _, v in rows)),
                }
            )
    return sha(bytes(expected)), groups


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
