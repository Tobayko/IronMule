"""Synthesize a warp-local schedule for broadcasting row coefficients.

One 16x8 accumulator fragment has two result rows per lane. Two adjacent
producers own each row. Each stores the four pairs for one half of K.
There is no GPU code or runtime switch here. The cost is a count of
integer operations in an index expression before lowering by a compiler.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

from . import matrix_layout


def require(ok):
    if not ok:
        raise ValueError("unverified warp exchange")


def _terms(mapping):
    """Combine input bits sharing a shift into one AND followed by a shift."""
    groups = {}
    for source, dest in mapping:
        delta = dest - source
        groups[delta] = groups.get(delta, 0) | (1 << source)
    return tuple((mask, d) for d, mask in sorted(groups.items()))


def _cost(terms):
    # Mask all groups, shift nonstationary groups and OR adjacent results.
    return max(0, 2 * len(terms) - 1) + sum(shift != 0 for _, shift in terms)


def _eval(terms, value):
    result = 0
    for mask, shift in terms:
        word = value & mask
        result |= word << shift if shift >= 0 else word >> (-shift)
    return result


@dataclass(frozen=True)
class Schedule:
    """Bit i of 2*row+half comes from physical lane bit bits[i]."""

    bits: tuple[int, ...]

    def __post_init__(self):
        require(
            type(self.bits) is tuple
            and len(self.bits) == 5
            and all(type(x) is int for x in self.bits)
            and sorted(self.bits) == list(range(5))
            and self.bits[0] == 0
        )

    @property
    def producer(self):
        # Extend row numbering with the CTA's three warp index bits.
        return _terms(
            (source, out) for out, source in enumerate((*self.bits[1:], 5, 6, 7))
        )

    @property
    def consumer(self):
        # The consumer's two low lane bits choose columns, not rows.
        return _terms((dest + 2, source) for dest, source in enumerate(self.bits[1:4]))

    @property
    def tag(self):
        return 1 << self.bits[4]

    def row(self, tid):
        require(type(tid) is int and 0 <= tid < 256)
        return _eval(self.producer, tid)

    def supplier(self, lane, high, half):
        require(
            type(lane) is int
            and 0 <= lane < 32
            and type(half) is int
            and half in (0, 1)
            and type(high) is int
            and high in (0, 1)
        )
        return _eval(self.consumer, lane) | (self.tag * high) | half

    def summary(self):
        return {
            "bits": list(self.bits),
            "rows": [self.row(i) for i in range(32)],
            "owner": [
                [self.supplier(l, h, q) for h in range(2) for q in range(2)]
                for l in range(32)
            ],
            "producer_terms": list(map(list, self.producer)),
            "consumer_terms": list(map(list, self.consumer)),
            "tag_mask": self.tag,
            "supply_cost": _cost(self.producer),
            "request_cost": _cost(self.consumer) + 3,
        }


def from_rows(rows):
    """Find the exact backward map, refusing merely similar schedules."""
    require(
        type(rows) is list
        and len(rows) == 16
        and all(type(v) is int for v in rows)
        and sorted(rows) == list(range(16))
    )
    choices = []
    for bits in permutations(range(1, 5)):
        schedule = Schedule((0, *bits))
        if all(schedule.row(t) == rows[t // 2] for t in range(32)):
            choices.append(schedule)
    require(len(choices) == 1)
    return choices[0]


def validate(schedule):
    """Check all four pairs per producer and both columns of the consumer row."""
    require(type(schedule) is Schedule)
    rows = tuple(schedule.row(i) for i in range(256))
    require(all(rows[i] == rows[i + 1] for i in range(0, 256, 2)))
    calls = 0
    unique = set()
    for warp in range(8):
        delivered = set()
        for lane in range(32):
            for value in range(4):
                row = warp * 16 + 8 * (value // 2) + lane // 4
                column = 2 * (lane % 4) + value % 2
                delivered.add((row, column))
                for g in range(8):
                    at = schedule.supplier(lane, value // 2, g // 4)
                    src = warp * 32 + at
                    require(
                        0 <= at < 32 and rows[src] == row and (src & 1) * 4 + g % 4 == g
                    )
                    unique.add((src, g % 4))
                    calls += 1
        require(len(delivered) == 16 * 8)
    require(calls == 8192 and len(unique) == 1024)
    return {"terms": calls, "pairs": len(unique), "fanout": calls // len(unique)}


def synthesize(previous):
    """Keep row readers paired, derive both index programs and rank them."""
    base = from_rows(previous)
    tested = 0
    options = []
    for bits in permutations(range(5)):
        tested += 1
        if bits[0]:
            continue
        plan = Schedule(bits)
        summary = plan.summary()
        moved = sum(plan.row(j) != base.row(j) for j in range(32))
        options.append((summary["request_cost"], summary["supply_cost"], moved, bits))
    options.sort()
    require(len(options) == 24 and tested == 120)
    chosen = Schedule(options[0][-1])
    validation = validate(chosen)
    require(validation == validate(base))
    return {
        "candidates": tested,
        "pair_preserving": len(options),
        "rejected": tested - len(options),
        "previous": base.summary(),
        "chosen": chosen.summary(),
        "costs": [[a, b, c, list(d)] for a, b, c, d in options],
        "coverage": validation,
        "unused_pitch": matrix_layout.pitch(32, 0, limit=52),
        "device_execution": False,
        "authorized": False,
    }
