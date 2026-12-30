"""Assign adjacent matrix results to different lanes of a four-lane group.

SM86 m16n8k32 puts two adjacent B columns in each thread. A warp can
therefore retain four live columns at a single register parity, provided
the addresses and final destination are permuted consistently.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product


@dataclass(frozen=True)
class ColumnOrder:
    bits: tuple[int, int, int]
    flip: int
    parity: int

    def __post_init__(self):
        if not (
            type(self.bits) is tuple
            and all(type(b) is int for b in self.bits)
            and sorted(self.bits) == [0, 1, 2]
            and type(self.flip) is type(self.parity) is int
            and self.flip in range(8)
            and self.parity in (0, 1)
        ):
            raise ValueError("unverified column mapping")

    def index(self, column):
        if type(column) is not int or column not in range(8):
            raise ValueError("column outside the fragment")
        return self.flip ^ sum(
            ((column >> src) & 1) << i for i, src in enumerate(self.bits)
        )

    def table(self):
        return tuple(self.index(k) for k in range(8))

    def lane(self, lane):
        if type(lane) is not int or lane not in range(32):
            raise ValueError("invalid physical lane")
        return self.index(2 * (lane % 4) + self.parity)

    def packet(self, lane):
        if type(lane) is not int or lane not in range(32):
            raise ValueError("invalid packet lane")
        return 4 * self.index(lane % 8) + lane // 8

    def output(self, warp, lane, plane):
        if (
            type(warp) is not int
            or type(plane) is not int
            or warp not in range(8)
            or plane not in (0, 1)
        ):
            raise ValueError("invalid output cell")
        return self.lane(lane), 8 * warp + lane // 4, 2 * plane + self.parity

    def network(self):
        """Consolidate equal shifts into masked terms, including the packet number."""
        masks = {-3: 24}
        for target, bit in enumerate(self.bits):
            offset = target + 2 - bit
            masks[offset] = masks.get(offset, 0) | (1 << bit)
        return tuple(sorted(masks.items())), self.flip * 4

    def validate(self):
        if any(self.lane(lane) != lane % 4 for lane in range(32)):
            return False
        for n in range(4):
            banks = set()
            for u in range(8):
                v = self.packet(8 * n + u)
                idx = 36 * (v // 4) + 4 * (v % 4)
                banks.update((idx + b) % 32 for b in range(4))
            if len(banks) != 32:
                return False
        return True

    def wire(self):
        return [list(self.bits), self.flip, self.parity]


@lru_cache(maxsize=1)
def solve():
    feasible = []
    for p, m, j in product(permutations(range(3)), range(8), range(2)):
        candidate = ColumnOrder(p, m, j)
        if candidate.validate():
            feasible.append(candidate)
    if len(feasible) != 2 or {x.parity for x in feasible} != {0, 1}:
        raise ValueError("unresolved tensor map")
    return tuple(sorted(feasible, key=lambda x: x.parity))
