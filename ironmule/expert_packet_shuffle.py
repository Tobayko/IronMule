"""Synthesize a compact Q8_1 operand for an m16n8k32 projection.

An eight-lane matrix transaction requests eight 16 B row addresses.
Columns whose tensor results are discarded can instead fetch a different
packet from the same resident row. Real cells never use these values.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product


def integer(i, limit):
    return type(i) is int and i in range(limit)


@dataclass(frozen=True)
class PacketMap:
    capacity: int
    parity: int
    lower: int
    upper: int

    def __post_init__(self):
        if not (
            type(self.capacity) is int
            and self.capacity in (2, 4)
            and integer(self.parity, 2)
            and integer(self.lower, 8)
            and integer(self.upper, 8)
        ):
            raise ValueError("unverified operand mapping")

    def index(self, column, packet):
        if not (integer(column, 8) and integer(packet, 8)):
            raise ValueError("missing tensor cell")
        row = (column // 2) % self.capacity
        delta = (self.lower if column % 2 != self.parity else 0) ^ (
            self.upper if column & 4 else 0
        )
        return row, packet ^ delta

    def addresses(self, pair):
        if not integer(pair, 4):
            raise ValueError("unexpected dot pair")
        origin = (pair // 2) * self.capacity * 36
        return tuple(
            origin + 36 * j + 4 + 4 * x
            for lane in range(32)
            for j, x in [self.index(lane % 8, lane // 8 + 4 * (pair % 2))]
        )

    def valid(self):
        for j, k in product(range(self.capacity), range(8)):
            if self.index(2 * j + self.parity, k) != (j, k):
                return False
        for p in range(4):
            vector = self.addresses(p)
            for i in range(0, 32, 8):
                banks = {(a // 4) % 8 for a in vector[i : i + 8]}
                if banks != set(range(8)):
                    return False
        return True

    def priority(self):
        # Prefer single-bit displacements, no repeated fields and
        # direct lane masks when the same byte address is achievable.
        masks = [self.lower, self.upper]
        moved = (self.lower & ~1).bit_count() + (self.upper & ~4).bit_count()
        return (
            sum(k.bit_count() for k in masks),
            (self.lower & self.upper).bit_count(),
            moved,
            self.lower,
            self.upper,
        )

    def wire(self):
        return [self.capacity, self.parity, self.lower, self.upper]


@lru_cache(maxsize=4, typed=True)
def solve(capacity, parity):
    if not (type(capacity) is int and capacity in (2, 4) and integer(parity, 2)):
        raise ValueError("unapproved compact wave")
    cells = [PacketMap(capacity, parity, *q) for q in product(range(8), repeat=2)]
    result = tuple(sorted((p for p in cells if p.valid()), key=PacketMap.priority))
    if not result:
        raise ValueError("no complete wave cover")
    return result
