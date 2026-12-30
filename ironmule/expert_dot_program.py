"""Synthesize and certify integer reduction programs for a 32-value dot.

The reduction grammar has two rules: extend an accumulator by one
four-byte dot, or add two adjacent subtrees. Each node is used exactly
once. Integer reassociation is allowed only inside this reduction.
No floating-point operations or memory addresses enter the grammar.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from ._experience_store import encode, sha

WORDS = 8
ZERO = -1
DOT = 0
ADD = 1
LOW = -128 * 15 * 4
HIGH = 127 * 15 * 4
Op = tuple[int, int, int]
Sequence = tuple[Op, ...]


def _require(ok):
    if not ok:
        raise ValueError("invalid packed integer reduction")


@dataclass(frozen=True, slots=True, order=True)
class Cost:
    sites: int
    depth: int
    live: int

    def dominates(self, other):
        return (
            self != other
            and self.sites <= other.sites
            and self.depth <= other.depth
            and self.live <= other.live
        )


def _cost(code: Sequence):
    _require(type(code) is tuple and WORDS <= len(code) < 2 * WORDS)
    pending = {}
    seen = 0
    peak = 0
    for i, op in enumerate(code):
        _require(type(op) is tuple and len(op) == 3 and all(type(x) is int for x in op))
        kind, a, b = op
        if kind == DOT:
            _require(
                0 <= a < WORDS and not (seen >> a) & 1 and (b == ZERO or b in pending)
            )
            seen |= 1 << a
            size, depth = (0, 0) if b == ZERO else pending.pop(b)
            size += 1
        else:
            _require(kind == ADD and a != b and a in pending and b in pending)
            left, dl = pending.pop(a)
            right, dr = pending.pop(b)
            size, depth = left + right, max(dl, dr)
        # Both endpoints fit int32 and every integer in this interval
        # converts exactly to binary32. Include -128 for diagnostic data.
        _require(
            1 <= size <= WORDS and -(1 << 24) < size * LOW <= size * HIGH < 1 << 24
        )
        pending[i] = (size, depth + 1)
        peak = max(peak, len(pending))
    _require(
        seen == (1 << WORDS) - 1
        and len(pending) == 1
        and pending[len(code) - 1][0] == WORDS
    )
    return Cost(len(code), pending[len(code) - 1][1], peak)


@dataclass(frozen=True, slots=True)
class Reduction:
    code: Sequence

    def __post_init__(self):
        _cost(self.code)

    @property
    def cost(self):
        return _cost(self.code)

    def evaluate(self, q4: bytes, q8: bytes, high: bool):
        _require(
            type(high) is bool
            and type(q4) is type(q8) is bytes
            and len(q4) == len(q8) == 32
        )
        values = []
        for kind, a, b in self.code:
            if kind == ADD:
                values.append(values[a] + values[b])
                continue
            start = 4 * a
            dot = sum(
                ((q4[i] >> (4 * high)) & 15) * (q8[i] if q8[i] < 128 else q8[i] - 256)
                for i in range(start, start + 4)
            )
            values.append(dot + (0 if b == ZERO else values[b]))
        return values[-1]


def _relocate(code, delta):
    return tuple(
        (kind, a + delta if kind == ADD else a, b + delta if b != ZERO else ZERO)
        for kind, a, b in code
    )


def _trees(lo, hi):
    """Enumerate all ordered interval trees, using postorder local names."""
    if hi == lo + 1:
        yield ((DOT, lo, ZERO),)
        return
    for path in _trees(lo, hi - 1):
        yield (*path, (DOT, hi - 1, len(path) - 1))
    for k in range(lo + 1, hi):
        for left in _trees(lo, k):
            for right in _trees(k, hi):
                part = _relocate(right, len(left))
                yield (*left, *part, (ADD, len(left) - 1, len(left) + len(part) - 1))


@lru_cache(maxsize=1)
def _synthesize():
    counts = Counter()
    choices = {}
    for path in _trees(0, WORDS):
        cost = _cost(path)
        counts[cost] += 1
        if cost not in choices or path < choices[cost]:
            choices[cost] = path
    frontier = sorted(c for c in counts if not any(x.dominates(c) for x in counts))
    # One chain, then the least-depth schedule with at most one extra add.
    allowed = [c for c in frontier if c.live <= 2]
    selected = []
    for extra in range(2):
        c = min(
            (v for v in allowed if v.sites <= WORDS + extra),
            key=lambda q: (q.depth, q.sites, q.live),
        )
        _require(c not in selected)
        selected.append(c)
    census = tuple((c, counts[c], c in frontier) for c in sorted(counts))
    return census, tuple(Reduction(choices[c]) for c in selected)


def programs():
    return _synthesize()[1]


def report():
    census, selected = _synthesize()
    return {
        "trees": sum(count for _, count, _ in census),
        "frontier": [
            [c.sites, c.depth, c.live, n] for c, n, include in census if include
        ],
        "counts": sha(encode([[c.sites, c.depth, c.live, n] for c, n, _ in census])),
        "selected": [[list(w) for w in p.code] for p in selected],
        "bounds": [LOW * WORDS, HIGH * WORDS],
        "device": False,
        "service": False,
        "grant": False,
    }
