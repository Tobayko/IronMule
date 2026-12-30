"""Reversible, equal-size Q4_K layouts for offline expert experiments.

Address one 512-row plane at a time. Every packet is opaque. No parameter,
pointer or inference code is changed by a search. Region counts are a
per-instruction coalescing model, not memory-transaction or timing data.
"""

from dataclasses import dataclass
from itertools import product

from ._experience_store import encode, sha

ROWS = 512
DEPTH = 8
PACKETS = 9
WIDTH = 16
EXTENT = ROWS * DEPTH * PACKETS
PLANE = EXTENT * WIDTH


def _check(rule):
    if not rule:
        raise ValueError("unverified Q4_K plane layout")


def _inside(value, n):
    return type(value) is int and 0 <= value < n


@dataclass(frozen=True, slots=True, order=True)
class Stripe:
    """Group rows and K blocks, with rows contiguous inside a K position."""

    rows: int
    depth: int
    first: bool

    def __post_init__(self):
        _check(
            type(self.first) is bool
            and type(self.rows) is type(self.depth) is int
            and 1 <= self.rows <= ROWS
            and 1 <= self.depth <= DEPTH
            and not ROWS % self.rows
            and not DEPTH % self.depth
        )

    def wire(self):
        return {"rows": self.rows, "depth": self.depth, "first": self.first}

    @property
    def span(self):
        return self.rows * self.depth

    @property
    def stripe_bytes(self):
        return self.span * WIDTH * PACKETS

    @property
    def offsets(self):
        return (0, self.span) if self.first else (8 * self.span, 0)

    @property
    def odd_bytes(self):
        """For a K pair starting at an even index, independently for H and Q."""
        if self.depth == 1:
            return (self.stripe_bytes,) * 2
        return WIDTH * self.rows, WIDTH * 8 * self.rows

    def packet(self, row, k, part):
        _check(_inside(row, ROWS) and _inside(k, DEPTH) and _inside(part, PACKETS))
        group, rank = divmod(row, self.rows)
        section, local = divmod(k, self.depth)
        base = ((group * self.rows) * DEPTH + section * self.span) * PACKETS
        item = local * self.rows + rank
        head, body = self.offsets
        return base + (item + head if not part else body + 8 * item + part - 1)

    def forward(self, index):
        _check(_inside(index, EXTENT))
        row, kpart = divmod(index, DEPTH * PACKETS)
        return self.packet(row, *divmod(kpart, PACKETS))

    def inverse(self, index):
        _check(_inside(index, EXTENT))
        cluster, local = divmod(index, self.span * PACKETS)
        group, section = divmod(cluster, DEPTH // self.depth)
        head, body = self.offsets
        if head <= local < head + self.span:
            item, part = local - head, 0
        else:
            item, p = divmod(local - body, 8)
            part = p + 1
        z, rank = divmod(item, self.rows)
        return (
            (group * self.rows + rank) * DEPTH + section * self.depth + z
        ) * PACKETS + part

    def identity(self):
        return sha(
            encode(
                {
                    "format": "q4k-opaque-16/1",
                    "width": WIDTH,
                    "plane": PLANE,
                    **self.wire(),
                }
            )
        )


ORIGINAL = Stripe(1, 1, True)


def candidates():
    return tuple(
        Stripe(r, d, f)
        for r, d, f in product(
            (1, 2, 4, 8, 16, 32, 64, 128, 256, 512), (1, 2, 4, 8), (True, False)
        )
    )


def prices(layout):
    """Sum regions over one complete plane, counting header and data separately.

    Per K, eight header rows in this plane share a warp with eight in
    the other plane. A payload warp touches four rows of one plane.
    Duplicate lane addresses within one instruction require one region.
    """
    _check(type(layout) is Stripe)
    costs = []
    for step, parts in ((8, (0,)), (4, range(1, 9))):
        sectors = segments = 0
        for start in range(0, ROWS, step):
            for k in range(DEPTH):
                group = [
                    layout.packet(r, k, p)
                    for r in range(start, start + step)
                    for p in parts
                ]
                sectors += len({q // 2 for q in group})
                segments += len({q // 8 for q in group})
        costs.append((sectors, segments))
    return tuple(costs)


FLOOR = ((ROWS * DEPTH // 2, ROWS * DEPTH // 8), (ROWS * DEPTH * 4, ROWS * DEPTH))


def select(measured):
    """Only keep complete panels. Rank by size of one conversion stripe."""
    all_layouts = candidates()
    _check(type(measured) is dict and set(measured) == set(all_layouts))
    retained = []
    for layout in all_layouts:
        row = measured[layout]
        _check(
            type(row) is tuple
            and len(row) == 2
            and all(type(a) is tuple and len(a) == 2 for a in row)
        )
        for actual, minimum in zip(row, FLOOR, strict=True):
            _check(
                all(
                    type(v) is int and lo <= v <= lo * z
                    for v, lo, z in zip(actual, minimum, (2, 8), strict=True)
                )
            )
        if row == FLOOR:
            _check(layout.rows >= 8 and min(layout.odd_bytes) > 0)
            retained.append(layout)
    return tuple(sorted(retained, key=lambda x: (x.stripe_bytes, x.rows, not x.first)))
