"""Independent per-expert and per-site accounting for the two SM86 writers.

The closed-form oracle has no instruction decoder or worker dependencies.
A sum over the whole grid cannot reveal compensating errors in two CTAs.
"""

from bisect import bisect_left

from . import dream_lanes510_verify as base
from .dream_match import need

READS = ((26, 27, 29, 30), (32, 34, 37, 39), (35, 36, 40, 42), (41, 43, 45, 46))
HITS = (
    (54, 56, 57, 67, 72),
    (65, 66, 75, 85, 88),
    (68, 77, 80, 91, 94),
    (73, 78, 84, 96, 99),
)
# The two assemblers scheduled independent reads and ballot consumers
# differently, even where the high-level operation did not change.
TAGGED_READS = (READS[0], (32, 33, 38, 40), (34, 35, 39, 42), READS[3])
TAGGED_HITS = (
    (51, 56, 57, 68, 72),
    (65, 66, 74, 86, 88),
    (70, 77, 80, 91, 94),
    (73, 78, 85, 96, 99),
)
ORDER = (82, 87, 93, 98)


def _windows(ids, rounds):
    # The producer examines four groups of 4 tokens at each iteration.
    # An out-of-range lane sees INT_MAX. It counts as >= but never ==.
    hits = [[[0] * 256 for _ in range(4)] for _ in range(2)]
    reads = []
    greater = [[[0] * 256 for _ in range(4)] for _ in range(2)]
    for j in range(4):
        lengths = []
        for start in range(32 * j, 128 * rounds, 128):
            group = sorted(ids[start : start + 32])
            lengths.append(len(group))
            for e in group:
                hits[1][j][e] += 1
            for e in set(group):
                hits[0][j][e] += 1
            for e in range(256):
                n = 32 - bisect_left(group, e)
                greater[0][j][e] += n > 0
                greater[1][j][e] += n
        reads.append((sum(x > 0 for x in lengths), sum(lengths)))
    return reads, hits, greater


def _live(e, c, rounds, windows, group, tagged):
    """Return spans (start, stop inclusive, enabled warps, enabled lanes)."""
    reads, hits, greater = windows
    reads_at, hits_at = (TAGGED_READS, TAGGED_HITS) if tagged else (READS, HITS)
    yield 12, 12, 0, 0
    for j in range(4):
        for pc in reads_at[j]:
            yield pc, pc, *reads[j]
        for pc in hits_at[j]:
            yield pc, pc, hits[0][j][e], hits[1][j][e]
        yield ORDER[j], ORDER[j], greater[0][j][e], greater[1][j][e]
    yield 103, 103, rounds - 1, 32 * (rounds - 1)
    yield 332, 332, int(c < 32), max(0, 32 - c)
    if c:
        visits = [(c + 31 - t) // 32 for t in range(min(c, 32))]
        peel = [q % 4 for q in visits]
        quad = [q // 4 for q in visits]
        yield 333, 338, 1, len(visits)
        yield 339, 339, 0, 0
        yield 340, 343, 1, len(visits)
        yield 344, 344, int(0 in peel), peel.count(0)
        yield 345, 346, int(max(peel) > 0), len(visits) - peel.count(0)
        yield 347, 358, max(peel), sum(peel)
        yield 359, 359, max(0, max(peel) - 1), sum(peel) - len(visits) + peel.count(0)
        yield 360, 361, 1, len(visits)
        yield 362, 362, int(0 in quad), quad.count(0)
        yield 363, 398, max(quad), sum(quad)
        yield 399, 399, max(0, max(quad) - 1), sum(quad) - len(visits) + quad.count(0)
        yield 400, 401, 1, len(visits)
    yield 2118, 2118, 1, 31
    seams = group[:-1]
    if not tagged:
        yield 2129, 2129, int(not seams), int(not seams)
        back = max(len(seams) - 1, 0)
        yield 2148, 2148, back, back
        return
    yield 2141, 2141, int(not seams), int(not seams)
    yield 2173, 2173, 0, 0
    paired = sum(0 < code <= 8 for *_, code in seams)
    yield 2180, 2183, paired, paired
    seconds = sum(code > 8 for *_, code in seams)
    yield 2185, 2186, seconds, seconds
    back = max(len(seams) - 1, 0)
    yield 2207, 2207, back, back
    yield 2209, 2209, 0, 0
    empty = int(group[-1][-1] < 0)
    yield 2213, 2213, empty, empty
    yield 2220, 2223, 0, 0
    second = int(group[-1][-1] > 8)
    yield 2226, 2227, second, second


def exact(key, ids):
    """Produce the whole dynamic evidence prefix, including output carries."""
    n, counts, dst, _ = base.permutation(ids)
    tagged = key == "tagged"
    expected, issues = base.issue_model(counts, tagged)
    rounds = (n + 15) // 16
    windows = _windows(ids, rounds)
    zero = ids[dst[0]]
    sites = {
        pc: [issues[pc], issues[pc], (32 if pc <= 2118 else 1) * issues[pc]]
        for pc in base.scopes(key)
    }
    out = bytearray()
    for e, (c, (front, tail, words), group) in enumerate(
        zip(counts, expected, base.routes(counts), strict=True)
    ):
        en = [front, tail]
        lanes = [32 * front, tail]
        seams = len(group) - 1
        even = sum(code == 0 or code > 8 for *_, code in group[:-1])
        peel = [(c + 31 - t) // 32 for t in range(min(c, 32))]
        irregular = {
            103: rounds,
            345: int(any(q % 4 for q in peel)),
            347: max((q % 4 for q in peel), default=0),
            359: max((q % 4 for q in peel), default=0),
            363: max(peel, default=0) // 4,
            399: max(peel, default=0) // 4,
            2148: seams,
            2173: seams,
            2180: seams,
            2185: even,
            2207: seams,
            2220: int(group[-1][-1] >= 0),
            2226: int(group[-1][-1] >= 0),
        }
        for a, b, u, v in _live(e, c, rounds, windows, group, tagged):
            part = int(a > 2118)
            issued = irregular.get(a, rounds if 19 <= a <= 102 else 1)
            gap = issued - u
            left = (1 if part else 32) * issued - v
            need(0 <= u <= issued and u <= v <= 32 * u, "invalid activity")
            en[part] -= (b - a + 1) * gap
            lanes[part] -= (b - a + 1) * left
            for i in range(a, b + 1):
                sites[i][1] -= gap
                sites[i][2] -= left
        # The four synthetic base addresses have low word 0xfffffff0.
        # Each bank's first 4 words stay below the carry, all others cross.
        exempt = ids[:4].count(e) + sum(ids[j] == e for j in dst[:4]) + 4 * (e == zero)
        out.extend(
            base.BLOCK.pack(
                front,
                tail,
                *en,
                *lanes,
                8 * n,
                c,
                c,
                words,
                c,
                c,
                4 * rounds,
                1,
                8 * n - 4,
                2 * c + words - exempt,
            )
        )
    for triple in sites.values():
        out.extend(base.SITE.pack(*triple))
    return bytes(out)


def audit(key, ids, raw):
    result = base.audit(key, ids, raw)
    need(raw.startswith(exact(key, ids)), "unverified individual activity")
    return result
