"""Reconstruct the physical batches from expert counts only, without inference state."""

from collections import Counter
from functools import lru_cache

from ironmule import expert_table, expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_occupancy651_corpus as corpus
from . import dream_tensor639_geometry as previous
from .dream_match import need
from .dream_pairs494_counters import same

WRAPS = previous.original.WRAPS
LAYOUT = corpus.assignment.producer.LAYOUT
VIEWS = ("single", "fold", "pair")
ACTIVE = (3, 4)


@lru_cache(maxsize=64)
def _q8(lo, width):
    """Count packet addresses including the zero-fill source in slab zero."""
    capacity = 4 if width <= 4 else 8 if width <= 8 else 16
    need(0 <= lo <= 2 and 0 < width <= capacity, "invalid narrow panel")
    return 15 * 9 * capacity + sum(
        144 * lo + (16 * j if j < 9 * width else 0) >= 272 for j in range(9 * capacity)
    )


def _wrap(n, e, lo, width, slots):
    raw = bytearray()
    for side, slot in enumerate(slots):
        offsets = (4, 8, 12) if width else (4, 8)
        descriptor = 256 * sum(16 * slot + v >= 32 for v in offsets)
        for block in range(8):
            row = (0, 0, 0, descriptor, 0)
            if width:
                row = (
                    previous.original._load(int(e > 0), width > 8, side, block),
                    _q8(min(2, lo), width),
                    sum(4 * (lo + j) >= 16 for j in range(width)),
                    descriptor,
                    previous.original._write(lo + width == 8 * n, width, side, block),
                )
            raw.extend(WRAPS.pack(*row))
    return bytes(raw)


def physical(counts, scope, table_hash):
    """Recover order, carries, physical slots and operation widths independently."""
    n = expert_tiles.size(counts)
    need(scope in corpus.SCOPES, "unknown population")
    descriptors = expert_table.reference(counts)
    stream = bytearray()
    partners = {}
    for i, (e, lo, hi, d) in enumerate(descriptors):
        word = expert_table.word(LAYOUT, e, max(0, d))
        stream.extend(expert_table.ROW.pack(e, lo, hi, word))
        if d > 8:
            need((e, lo) not in partners, "duplicated right panel")
            partners[e, lo] = i
    need(sha(bytes(stream)) == table_hash, "writer layout mismatch")
    bins = {k: [] for k in VIEWS}
    seen = set()
    counts_by_width = Counter()
    for i, (e, lo, hi, d) in enumerate(descriptors):
        if d > 8:
            continue
        slots = (i,)
        width = hi - lo
        if d > 0:
            end = partners.pop((e, hi), None)
            need(
                end is not None
                and descriptors[end] == (e, hi, hi + d, d + 8)
                and width == 8,
                "missing paired slot",
            )
            slots += (end,)
            width += d
        need(
            seen.isdisjoint(slots)
            and (len(slots) == 2) == (width > 8)
            and 0 <= width <= min(n, 16)
            and 0 <= lo <= 8 * n - width,
            "bad ownership",
        )
        seen.update(slots)
        counts_by_width[width] += 1
        if scope == corpus.TRANSFER and width not in ACTIVE:
            continue
        kind = "pair" if width > 8 else "fold" if 1 <= width <= 4 else "single"
        bins[kind].append((width, _wrap(n, e, lo, width, slots)))
    need(not partners and seen == set(range(n + 256)), "lost owner")
    jobs = []
    for kind, group in bins.items():
        for i in range(0, len(group), 12):
            rows = group[i : i + 12]
            jobs.append(
                {
                    "kind": kind,
                    "widths": [w for w, _ in rows],
                    "carries": sha(b"".join(v for _, v in rows)),
                }
            )
    return [counts_by_width[w] for w in range(17)], jobs


def audit(counts, scope, writer, observation, row, jobs):
    record = row["layer"]
    identity = observation["identity"]
    need(
        record["index"] == identity["index"]
        and record["graph"] * 3 + record["layer"] == record["index"]
        and sha(encode(list(counts))) == identity["map"] == writer["map"]
        and writer["n"] == expert_tiles.size(counts) == identity["n"]
        and writer["ids"] == identity["ids"]
        and writer["hardware"] is False,
        "unproven graph",
    )
    hist, expected = physical(tuple(counts), scope, writer["table"])
    same(hist, observation["widths"])
    same(record["widths"], hist)
    same(writer["metrics"], observation["writer"])
    same(
        [{k: item[k] for k in ("kind", "widths", "carries")} for item in jobs], expected
    )
    submitted = Counter(w for r in expected for w in r["widths"])
    sizes = Counter()
    for w, n in enumerate(hist):
        need(n >= submitted[w], "unexplained sites")
        for label, amount in (
            ("submitted", submitted[w]),
            ("retained", n - submitted[w]),
        ):
            sizes[label] += amount
            sizes[label + "_ctas"] += amount * (16 if w > 8 else 8)
            sizes[label + "_words"] += 1024 * w * amount
    sizes.update(
        batches=len(expected),
        changed=sum(hist[j] for j in ACTIVE),
        changed_words=1024 * sum(j * hist[j] for j in ACTIVE),
    )
    same(dict(sizes), row["proposed"])
    need(
        sum(hist) == record["groups"]
        and sum(hist[9:]) == writer["grouped"] == record["pairs"]
        and hist[0] == writer["empty"] == record["idle"]
        and 8 * writer["n"]
        == sum(i * v for i, v in enumerate(hist))
        == record["assigned"]
        and 8 * (writer["n"] + 256)
        == record["ctas"]
        == sizes["submitted_ctas"] + sizes["retained_ctas"]
        and row["order"]
        == sha(encode([[x["kind"], len(x["widths"]), x["order"]] for x in jobs])),
        "unaccounted assignment",
    )
    return sha(encode(expected))
