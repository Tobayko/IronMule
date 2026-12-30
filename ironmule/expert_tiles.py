"""Candidate row splits for the Q4_K gate/up path with J=8.

Pure planning from expert counts. The traffic objective consists of
source-level byte charges. It does not predict DRAM transfers, latency
or service eligibility. A single group has no storage across CTAs.
"""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction


def _check(ok):
    if not ok:
        raise ValueError("invalid expert tile plan")


N_EXPERTS = 256
J = 8
TOP_K = 8
WARPS = 8
THREADS = 32 * WARPS
K_STEPS = 8
GRID_Y = 8
ROWS = 64
Descriptor = tuple[int, int, int]
Histogram = tuple[int, ...]


def from_ranks(routes: bytes) -> Histogram:
    """Count complete, distinct per-token selections. Never record the order."""
    _check(
        type(routes) is bytes
        and 0 < len(routes) <= 512 * TOP_K
        and len(routes) % TOP_K == 0
    )
    _check(
        all(
            len(set(routes[i : i + TOP_K])) == TOP_K
            for i in range(0, len(routes), TOP_K)
        )
    )
    counts = Counter(routes)
    return tuple(counts[i] for i in range(N_EXPERTS))


def size(counts: Histogram) -> int:
    _check(
        type(counts) is tuple
        and len(counts) == N_EXPERTS
        and all(type(n) is int and 0 <= n <= 512 for n in counts)
    )
    n, rem = divmod(sum(counts), TOP_K)
    _check(not rem and 1 <= n <= 512 and max(counts) <= n)
    return n


def descriptors(counts: Histogram) -> tuple[Descriptor, ...]:
    """Build the existing seam table, including an explicit tail per expert."""
    n = size(counts)
    _check(2 <= n <= 256)
    seams = []
    tails = []
    start = 0
    for e, count in enumerate(counts):
        end = start + count
        # The next seam is owned only if it lies strictly inside this range
        # or is its first element. A partial interval may be a seam.
        while len(seams) * J < end:
            high = min(end, start + J)
            _check(start <= len(seams) * J < high)
            seams.append((e, start, high))
            start = high
        tails.append((e, start, end))
        start = end
    _check(len(seams) == n and start == n * TOP_K)
    return tuple(seams + tails)


@dataclass(frozen=True)
class Strategy:
    kind: str
    group: int
    threshold: int

    def __post_init__(self):
        _check(
            type(self.kind) is str
            and type(self.group) is int
            and type(self.threshold) is int
        )
        _check(
            (self.kind == "single" and self.group == self.threshold == 1)
            or self.threshold in (1, 4, 8)
            and (
                (self.kind in ("even", "odd") and self.group == 2)
                or self.kind == "suffix"
                and self.group in (2, 4, 8)
            )
        )

    @property
    def name(self) -> str:
        return f"{self.kind}_{self.group}_{self.threshold}"

    @property
    def extra(self) -> int:
        return self.group if self.kind == "suffix" else self.group - 1


BASE = Strategy("single", 1, 1)
CHOICES = (
    BASE,
    *(
        Strategy(k, g, t)
        for k, g in (
            ("even", 2),
            ("odd", 2),
            ("suffix", 2),
            ("suffix", 4),
            ("suffix", 8),
        )
        for t in (1, 4, 8)
    ),
)


def _members(table, n, i, scheme):
    """What one participant can decide from the original immutable table."""
    expert, start, stop = table[i]
    if start == stop:
        return ()
    if scheme == BASE:
        return (i,)
    if scheme.kind == "suffix":
        tail = n + expert
        _, cut, end = table[tail]
        g = scheme.group
        offset = g - 1 - ((end - 1 - start) // J) % g
        lo = start - J * offset
        if lo < 0:
            return (i,)
        candidate = tuple(
            tail if x == cut and cut < end else (x + J - 1) // J
            for x in range(lo, lo + g * J, J)
        )
    else:
        if i >= n:
            return (i,)
        a = i - ((i + int(scheme.kind == "odd")) % 2)
        if a < 0 or a + 1 >= n:
            return (i,)
        candidate = (a, a + 1)
        lo = table[a][1]
    if i not in candidate:
        return (i,)
    for t, j in enumerate(candidate):
        if not 0 <= j < len(table):
            return (i,)
        e, l, h = table[j]
        minimum = scheme.threshold if t == len(candidate) - 1 else J
        if e != expert or l != lo + J * t or not minimum <= h - l <= J:
            return (i,)
    return candidate


@dataclass(frozen=True)
class Mapping:
    table: tuple[Descriptor, ...]
    members: tuple[tuple[int, ...], ...]


def assign(counts: Histogram, scheme: Strategy) -> Mapping:
    """Reject inconsistent peers. No slot is dropped when a partner is absent."""
    _check(type(scheme) is Strategy and scheme in CHOICES)
    n = size(counts)
    table = descriptors(counts)
    members = tuple(_members(table, n, i, scheme) for i in range(len(table)))
    for i, group in enumerate(members):
        if not group:
            _check(table[i][1] == table[i][2])
            continue
        _check(
            i in group
            and len(set(group)) == len(group)
            and all(members[j] == group for j in group)
        )
    return Mapping(table, members)


def charge(counts: Histogram, scheme: Strategy) -> dict:
    """Return integer charges for the full grid plus a broadcast scenario."""
    assignment = assign(counts, scheme)
    occupied = merged = inspected = payload = header = right = ids = writes = 0
    for i, group in enumerate(assignment.members):
        inspected += 1
        if not group:
            continue
        occupied += 1
        g = len(group)
        inspected += scheme.extra
        merged += int(g != 1)
        live = sum(assignment.table[j][2] - assignment.table[j][1] for j in group)
        # Each of the 8 warps still reads the per-thread scale header.
        header += THREADS * 16 * K_STEPS
        payload += 2 * (ROWS // g) * 128 * K_STEPS
        right += live * 2 * 144 * K_STEPS
        ids += live * 4
        writes += 4 * live * (ROWS // g)

    def whole(x):
        return GRID_Y * x

    base = whole(payload + header + right + ids)
    desc = whole(inspected * 16)
    _check(
        writes == 4 * sum(counts) * ROWS
        and occupied == sum((c + J - 1) // J for c in counts)
    )
    return {
        "descriptors": len(assignment.table),
        "occupied": occupied,
        "regrouped": merged,
        "groups": merged // scheme.group,
        "lookups": whole(inspected),
        "header": whole(header),
        "packed": whole(payload),
        "right": whole(right),
        "ids": whole(ids),
        "metadata": THREADS * desc,
        "reads": base + THREADS * desc,
        "writes": whole(writes),
        "broadcast_reads": base + desc,
    }


def evaluate(panel: tuple[Histogram, ...]) -> dict:
    """Select solely on the unique designated discovery histograms."""
    _check(type(panel) is tuple and 1 <= len(panel) <= 256)
    for counts in panel:
        _check(2 <= size(counts) <= 256)
    samples = tuple(dict.fromkeys(panel))
    rows = []
    for counts in samples:
        scores = {s.name: charge(counts, s) for s in CHOICES}
        possible = sum(((c + J - 1) // J) // 2 for c in counts)
        _check(scores["suffix_2_1"]["groups"] == possible)
        rows.append(scores)
    info = {}
    for s in CHOICES:
        differences = []
        lookups = 0
        total = 0
        for row in rows:
            a = row[BASE.name]
            b = row[s.name]
            diff = a["reads"] - b["reads"]
            total += diff
            differences.append(Fraction(diff, a["reads"]))
            lookups += b["lookups"]
        worst = min(differences)
        info[s.name] = {
            "worst": [worst.numerator, worst.denominator],
            "saved": total,
            "lookups": lookups,
            "wins": sum(x > 0 for x in differences),
            "ties": sum(x == 0 for x in differences),
        }

    def key(k):
        x = info[k]
        return (-Fraction(*x["worst"]), -x["saved"], x["lookups"], k)

    winner = min(info, key=key)
    if info[winner]["worst"][0] <= 0:
        winner = BASE.name
    return {
        "choice": winner,
        "totals": info,
        "rows": rows,
        "observations": len(panel),
        "unique": len(samples),
        "indices": [samples.index(c) for c in panel],
        "objective": "requested_input_bytes",
        "measured_device_timing": False,
        "launch_authorized": False,
        "adopt": False,
    }
