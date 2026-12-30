"""Synthesize constant-offset Q4_K layouts within the existing K step.

The physical order names intervals, never arbitrary source snippets. Every
destination is confined to the same pair of consecutive 144-byte blocks.
No other storage format is inferred from weight bytes or a device name.
"""

from dataclasses import dataclass
from itertools import permutations

from . import expert_sector_layout as stripe
from ._experience_store import encode, sha

ELEMENTS = ("meta0", "data0", "meta1", "data1")
WIDTH = stripe.WIDTH
PERIOD = 2 * stripe.PACKETS
PACKETS = stripe.EXTENT
EXTENT = PERIOD * WIDTH
LOGICAL = (0, 1, 9, 10)


def _check(rule):
    if not rule:
        raise ValueError("invalid periodic layout")


@dataclass(frozen=True, slots=True)
class Period:
    order: tuple[str, ...]

    def __post_init__(self):
        _check(
            type(self.order) is tuple
            and len(self.order) == 4
            and all(type(k) is str and k in ELEMENTS for k in self.order)
            and len(set(self.order)) == 4
        )

    @property
    def physical(self):
        rows = []
        for key in self.order:
            j = ELEMENTS.index(key)
            rows.extend(range(LOGICAL[j], LOGICAL[j] + (8 if j % 2 else 1)))
        return tuple(rows)

    @property
    def destinations(self):
        physical = self.physical
        return tuple(physical.index(k) for k in range(PERIOD))

    @property
    def offsets(self):
        """Signed displacements relative to the old header or payload pointer."""
        dest = self.destinations
        return tuple(WIDTH * (dest[p] - p) for p in LOGICAL)

    @property
    def score(self):
        delta = [abs(k - i) for i, k in enumerate(self.destinations)]
        return (
            sum(d > 0 for d in delta),
            max(delta),
            sum(delta),
            int(delta[0] > 0),
            self.destinations,
        )

    def cycles(self, reverse=False):
        """Directed disjoint packet moves, omitting all fixed points."""
        _check(type(reverse) is bool)
        positions = self.physical if reverse else self.destinations
        paths = []
        done = set()
        for start in range(PERIOD):
            if start in done:
                continue
            cycle = []
            k = start
            while k not in done:
                done.add(k)
                cycle.append(k)
                k = positions[k]
            _check(k == start)
            if len(cycle) > 1:
                paths.append(tuple(cycle))
        return tuple(paths)

    def wire(self):
        return {
            "schema": "ironmule.q4-period/1",
            "order": list(self.order),
            "offsets": list(self.offsets),
            "width": WIDTH,
            "period": PERIOD,
            "plane": stripe.PLANE,
        }

    @property
    def fingerprint(self):
        return sha(encode(self.wire()))

    def translate(self, packet, *, reverse=False):
        _check(type(packet) is int and 0 <= packet < PACKETS and type(reverse) is bool)
        pair, inner = divmod(packet, PERIOD)
        return pair * PERIOD + (self.physical if reverse else self.destinations)[inner]

    def allowed(self, origin):
        _check(type(origin) is int and origin in range(0, 128, 16))
        return all((origin + self.destinations[p] * WIDTH) % 32 == 0 for p in (1, 10))


ORIGINAL = Period(ELEMENTS)


def programs():
    return tuple(map(Period, permutations(ELEMENTS)))


def choices():
    return tuple(sorted((p for p in programs() if p.allowed(0)), key=lambda p: p.score))


def require_layout(program, planes, identity):
    """Check both distinct plane addresses and the caller's explicit format tag.

    This only checks geometry. The caller needs separately authenticated storage,
    contents, completion state and program identity before interpreting bytes.
    """
    _check(
        type(program) is Period
        and type(identity) is str
        and identity == program.fingerprint
    )
    _check(
        type(planes) is tuple
        and len(planes) == 2
        and all(
            type(addr) is int and 0 < addr <= 2**64 - stripe.PLANE and addr % 32 == 0
            for addr in planes
        )
    )
    _check(
        abs(planes[0] - planes[1]) >= stripe.PLANE
        and all(program.allowed(addr % 128) for addr in planes)
    )
    return program.offsets


def prices(program, paired, phase):
    """Count aligned regions in each warp issue via row-stride arithmetic."""
    _check(
        type(program) is Period
        and type(paired) is bool
        and type(phase) is int
        and phase in range(0, 128, 16)
    )
    # Header rows are at least 1,152 bytes apart. Each payload has eight
    # packets, so distinct rows cannot share a 32- or 128-byte region either.
    starts = program.destinations
    headers = 2 * stripe.ROWS * stripe.DEPTH * (2 if paired else 1)

    def count(unit):
        moved = 0
        for k in range(stripe.DEPTH):
            start = phase + WIDTH * ((k // 2) * PERIOD + starts[1 + 9 * (k % 2)])
            moved += (start + 127) // unit - start // unit + 1
        return 2 * stripe.ROWS * moved

    return [headers, headers], [count(32), count(128)]


def payback(active, *, planes=2):
    """Ideal full-read/full-write aligned-sector accounting on a plane pair."""
    _check(type(active) is int and active >= 0 and type(planes) is int and planes == 2)
    cold = 2 * planes * stripe.PLANE // 32
    warm = 4096 * active
    return {
        "conversion": cold,
        "saved": warm,
        "net": warm - cold,
        "strictly_positive_after": cold // 4096 + 1,
    }
