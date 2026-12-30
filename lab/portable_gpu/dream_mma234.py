"""Sharp bounds for sharing one A fragment between two active expert tiles."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_reuse173 as device
from . import dream_reuse174 as owners
from . import dream_shape121 as earlier
from .dream_match import need


def feasible(n, busy, active, *, width=8, fanout=8):
    """Return all attainable pair counts given the first two occupancy counts.

    For P disjoint pairs, active - 2P experts require an odd number of tiles.
    Within each parity class, tile counts grow by two. Fill all non-terminal
    counts before paying the loss on a final partially fillable tile.
    """
    need(
        all(type(v) is int for v in (n, busy, active, width, fanout))
        and 1 <= n <= 298
        and 1 <= fanout <= busy <= 256
        and 1 <= width <= 16
        and busy <= active <= fanout * n,
        "invalid geometry",
    )
    ceiling = (n + width - 1) // width
    routes = n * fanout
    need(width * (active - busy) + busy <= routes <= width * active, "invalid capacity")
    result = []
    for odd in range(active % 2, busy + 1, 2):
        even = busy - odd
        high = ceiling * busy - (even if ceiling % 2 else odd)
        if not odd + 2 * even <= active <= high:
            continue
        top = odd if ceiling % 2 else even
        forced = max(0, top - (high - active) // 2)
        if width * active - forced * (width * ceiling - n) >= routes:
            result.append((active - odd) // 2)
    need(result, "infeasible occupancy")
    return result[::-1]


def witness(n, busy, active, pairs, *, width=8, fanout=8):
    allowed = feasible(n, busy, active, width=width, fanout=fanout)
    need(type(pairs) is int and pairs in allowed, "unattainable pairs")
    odd = active - 2 * pairs
    tiles = [1] * odd + [2] * (busy - odd)
    ceiling = (n + width - 1) // width
    left = active - sum(tiles)
    for bound in (ceiling - 1, ceiling):
        for i, t in enumerate(tiles):
            add = min(left, 2 * max(0, (bound - t) // 2))
            tiles[i] += add
            left -= add
    need(not left, "parity overflow")
    counts = [1 + width * (t - 1) for t in tiles]
    left = n * fanout - sum(counts)
    for i, t in enumerate(tiles):
        add = min(left, min(n, t * width) - counts[i])
        counts[i] += add
        left -= add
    need(
        not left and max(counts) <= n and sum(t // 2 for t in tiles) == pairs,
        "bad witness",
    )
    # Concatenating these expert runs, dealt modulo n, selects exactly fanout
    # distinct experts on each row because every run has at most n entries.
    return counts + [0] * (256 - busy)


def contrast():
    """Two equal-length clients, disjoint supports. Only a diagnostic fixture."""
    out = []
    for multiset in ((1, 3, 3, 3), (2, 2, 2, 4)):
        lengths = [8 * t for t in (*multiset * 5, 5)]
        left = lengths + [0] * (256 - len(lengths))
        right = left[::-1]
        rows = owners.witness(55, 55, left, right)[0]
        out.append(bytes(v for row in rows for v in row))
    return out


def mapping(ids):
    need(
        type(ids) is bytes and 0 < len(ids) <= 8 * 256 and len(ids) % 8 == 0,
        "bad ranks",
    )
    n = len(ids) // 8
    hist = Counter(ids)
    counts = [hist[i] for i in range(256)]
    rows = [list(ids[i : i + 8]) for i in range(0, len(ids), 8)]
    table = earlier.packet(n, counts)[1]
    packet = earlier.scatter(rows, table)
    earlier.verify(n, counts, packet)
    return counts, packet


def group(table):
    """Preserve the J8 partition, even if a tail lives in a distant grid slot."""
    indexes = sorted(
        (e, lo, hi, j) for j, (e, lo, hi, _) in enumerate(table) if hi > lo
    )
    jobs = []
    cursor = 0
    for e, lo, hi, j in indexes:
        need(lo == cursor and 0 < hi - lo <= 8, "incomplete compact order")
        if jobs and jobs[-1][0] == e and jobs[-1][3] == 0:
            need(jobs[-1][2] == 8, "short first half")
            jobs[-1][3:] = [hi - lo, jobs[-1][4], j]
        else:
            jobs.append([e, lo, hi - lo, 0, j, -1])
        cursor = hi
    return jobs


def certify(ids, packet, jobs):
    """Verify every job against the source ranks and an independent 16-wide partition."""
    n = len(ids) // 8
    counts, expected = mapping(ids)
    need(encode(expected) == encode(packet), "different scatter")
    _, table, dst, _ = packet
    refs = []
    remote = 0
    taken = []
    for e, lo, a, b, x, y in jobs:
        need(
            all(type(i) is int for i in (e, lo, a, b, x, y))
            and 0 <= e < 256
            and 0 <= x < len(table)
            and 1 <= a <= 8
            and table[x] == [e, lo, lo + a, 0],
            "invalid first tile",
        )
        taken.append(x)
        if b:
            need(
                a == 8
                and 1 <= b <= 8
                and 0 <= y < len(table)
                and table[y] == [e, lo + 8, lo + 8 + b, 0],
                "invalid second tile",
            )
            taken.append(y)
            remote += int(y != x + 1)
        else:
            need(y == -1, "unbound second tile")
        refs.append((e, lo, tuple(dst[lo : lo + a + b])))
    expect = []
    cursor = 0
    for e, c in enumerate(counts):
        if not c:
            continue
        places = tuple(i for i, v in enumerate(ids) if v == e)
        for k in range(0, c, 16):
            expect.append((e, cursor + k, places[k : k + 16]))
        cursor += c
    need(
        refs == expect
        and sorted(taken) == [i for i, t in enumerate(table) if t[1] < t[2]],
        "incomplete pairing",
    )
    busy = sum(bool(v) for v in counts)
    active = len(taken)
    pairs = active - len(jobs)
    allowed = feasible(n, busy, active)
    need(
        pairs in allowed and pairs == sum(((v + 7) // 8) // 2 for v in counts),
        "wrong reuse",
    )
    mid = n // 2 * 8
    return {
        "ranks": sha(ids),
        "n": n,
        "busy": busy,
        "active": active,
        "peak": max(counts),
        "square_sum": sum(c * c for c in counts),
        "full": sum(c // 8 for c in counts),
        "shared": len(set(ids[:mid]) & set(ids[mid:])),
        "pairs": pairs,
        "remote": remote,
        "min_pairs": allowed[0],
        "max_pairs": allowed[-1],
        "jobs": len(jobs),
        "schedule": sha(encode(jobs)),
    }


def accounting(active, pairs):
    """Conditional work counts for one V77 55+55 projection only."""
    need(
        type(active) is int
        and type(pairs) is int
        and 110 <= active <= 334
        and any(
            pairs in feasible(110, e, active)
            for e in range(8, 257)
            if earlier.bounds(110, e)[0] <= active <= earlier.bounds(110, e)[1]
        ),
        "unsupported count",
    )
    result = {}
    for role, k in (("q4", 2048), ("q5", 512)):
        groups = device.blocks(role, 0)
        blocks = sum(v[2] for v in groups)
        mma = len(groups) * 8 * (k // 32)
        need(
            blocks == len(groups) * 128 * (k // 256) and blocks == 2 * mma,
            "inconsistent geometry",
        )
        result[role] = {
            "grid_ctas": 366 * len(groups),
            "working_ctas": active * len(groups),
            "warp_mma": mma * active,
            "full_column_equivalent": mma * 110,
            "logical_weight_blocks": blocks * active,
            "shared_visit_bound": blocks * pairs,
        }
    return result
