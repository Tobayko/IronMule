"""Independent byte-equivalence, overwrite and two-worker accounting oracle."""

from ironmule._experience_store import encode, sha
from ironmule.row_reuse import partition

from . import dream_dense_verify as matrix
from .dream_match import need

same = matrix.same
vector = matrix.vector
check = matrix.check
SYNTH = (
    (0, 2, 2),
    (0, 110, 2),
    (1, 320, 1),
    (2, 31, 1),
    (3, 74, 2),
    (4, 110, 2),
    (5, 319, 1),
)
CASES = (
    ((55, 55), (26, 26), (29,), (64, 64), (44, 44), (71,), (89, 89), (157, 157)),
    ((55, 55), (33, 33), (37,), (72, 72), (53, 53), (79,), (103, 103), (151, 151)),
)
PARTS = ((0, 1, 2, 3), (4, 5, 6, 7))
BINARY = {
    "stock": check.STOCK,
    "checked": "200cd6d8ffb863ab0a9aebe6553754da2c33a1bdacba02f2c4ac58290514cedf",
    "exact": "5994aa7a61a587fa25142d4bc7c5f828a21da32aa08edc127c2acc66d3e5bd42",
}
BINARY["timed"] = BINARY["exact"]


def order(case, repeat):
    need(
        type(case) is int
        and case in range(8)
        and type(repeat) is int
        and repeat in range(3),
        "unknown row",
    )
    series = [
        1 + (case + 3 * repeat + step) % 8 for step in (0, 1, -1, 2, -2, 3, -3, 4)
    ]
    return [v for a in series for v in (0, a, 0, a, 0, 0)]


def _pattern(kind, n, g):
    span = n // g
    keys = []
    for i in range(n):
        pos = i % span
        keys.append(
            (0, pos, 0 if pos < 2 else pos % 47, pos % 17, int(i == n - 1), i % 2)[kind]
        )
    return [keys.index(x) for x in keys]


def mapping(snapshot, sizes, kind=None):
    same(sorted(snapshot), ["buckets", "rows", "witness", "wrap"])
    matrix.hashes(snapshot["witness"])
    row = snapshot["rows"]
    n = sum(sizes)
    need(
        2 <= n <= 320 and len(set(sizes)) == 1 and len(sizes) in (1, 2),
        "undefined segmentation",
    )
    same(sorted(row), ["operand", "result", "verified"])
    same(row["verified"], 8192 * n)
    same(snapshot["wrap"], kind == 4)
    plan = partition(sizes, row["operand"], row["result"])
    buckets = snapshot["buckets"]
    vector(buckets, n)
    need(
        all(
            type(v) is int
            and 0 <= v <= k
            and buckets[v] == v
            and buckets[row["operand"][k]] == v
            for k, v in enumerate(buckets)
        )
        and len(set(buckets)) <= 256,
        "bucket counterexample",
    )
    if kind is not None:
        same(row["operand"], _pattern(kind, n, len(sizes)))
        same(buckets, [0] * n)
    return plan


def _layout(plan, buckets, indexed, compact):
    start = 0
    restore = []
    comparisons = 0
    for width in plan.lengths:
        end = start + width
        reps = []
        chains = {}
        for i in range(start, end):
            first = plan.source[i]
            stream = chains.setdefault(buckets[i], []) if indexed else reps
            if first == i:
                comparisons += len(stream)
                reps.append(i)
                if indexed:
                    stream.insert(0, i)
            else:
                comparisons += stream.index(first) + 1
            restore.append(start + reps.index(first) if compact else first)
        start = end
    return restore, comparisons


def expected(plan, snapshot, arm):
    need(type(arm) is int and 0 <= arm <= 16, "unknown program")
    original, remaining = plan.tiles(6)
    n = len(plan.source)
    groups = len(plan.lengths)
    absent = [-1] * n
    if snapshot["wrap"] or not arm:
        path = -1 if snapshot["wrap"] else 0
        return [arm, groups, n, path, 0, 0, 0, sha(encode([absent, absent]))], original
    indexed = (arm - 1) % 8 >= 4
    compact = (arm - 1) % 4 >= 2
    restore, comparisons = _layout(plan, snapshot["buckets"], indexed, compact)
    path = 3 if arm > 8 else 1 if remaining < original else 2
    moves = sum(k != i for k, i in enumerate(restore)) if path == 1 else 0
    stamp = sha(encode([list(plan.source), restore]))
    return [
        arm,
        groups,
        n,
        path,
        len(plan.rows),
        comparisons,
        moves,
        stamp,
    ], remaining if path == 1 else original


def _clock(item, truth, tiles, begin, end, *, probe):
    n, path = truth[2:4]
    wrap = int(path == -1)
    check.vector([begin, end], 2)
    vector(item, 13)
    need(
        all(type(x) is int and 0 <= x < 2**63 for x in item)
        and begin <= item[0] <= item[1] <= item[2] < item[3] <= end
        and 0 < item[4] < item[5],
        "missing worker clocks",
    )
    same(
        item[6:],
        [
            3,
            0 if wrap else 4096,
            0 if wrap else 1024 * tiles,
            wrap,
            n * 4096 if probe else 0,
            0,
            0,
        ],
    )


def work(pair, detail, truth, begin, end, *, probe):
    """Validate rather than replacing the parent's expected tile count."""
    required, tiles = truth
    vector(pair, 2)
    vector(detail, 2)
    for worker, info in zip(pair, detail, strict=True):
        _clock(worker, required, tiles, begin, end, probe=probe)
        vector(info, 9)
        same(info[:7] + info[8:], required)
        if required[3] == 1:
            need(
                check.number(info[7]) and worker[2] <= info[7] <= worker[3],
                "unclocked expansion",
            )
        else:
            same(info[7], 0)
    x, y = pair
    need(max(x[0], y[0]) <= min(x[1], y[1]), "missing rendezvous")
    wall = max(x[3], y[3]) - min(x[0], y[0])
    cpu = x[5] - x[4] + y[5] - y[4]
    concurrent = max(0, min(x[3], y[3]) - max(x[1], y[1]))
    serial = x[3] - x[1] + y[3] - y[1] - 2 * concurrent
    need(wall >= concurrent + serial > 0 and serial >= 0, "overlapping attribution")
    return [wall, cpu, concurrent, serial]


def replay(panel, sizes, order, after, *, kind=None):
    """Keep live snapshots immutable. No early stop or selection by speed."""
    same(sorted(panel), ["identity", "samples"])
    snapshot = panel["identity"]
    plan = mapping(snapshot, sizes, kind)
    vector(panel["samples"], len(order))
    rows = []
    cache = {}
    for entry, arm in zip(panel["samples"], order, strict=True):
        vector(entry, 2)
        measurement, detail = entry
        vector(measurement, 6)
        start, end, cpu0, cpu1 = measurement[:4]
        check.vector(measurement[:4], 4)
        need(after < start < end and cpu0 < cpu1, "disordered sample")
        if arm not in cache:
            cache[arm] = expected(plan, snapshot, arm)
        clocks = work(measurement[4:], detail, cache[arm], start, end, probe=True)
        need(clocks[1] <= cpu1 - cpu0 and clocks[0] <= end - start, "bad CPU clock")
        after = end
        rows.append([arm, *clocks, cache[arm][0][3], end - start, cpu1 - cpu0])
    return rows, after
