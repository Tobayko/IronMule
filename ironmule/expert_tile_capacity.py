"""Find legal live-column bounds for a compact J8 expert projection.

Only the choice of path is inferred. This does not select a device or
authorize a serving change. The old two-column observer stays immutable.
"""

from collections import Counter
from dataclasses import dataclass

from .expert_packet_shuffle import PacketMap, solve
from .expert_transfer import require


@dataclass(frozen=True)
class Bound:
    columns: int
    retained: int

    def __post_init__(self):
        require(
            type(self.columns) is int
            and self.columns in (2, 4)
            and type(self.retained) is int
            and 1 <= self.retained <= self.columns
        )

    def mode(self, width, legacy):
        require(
            type(width) is int
            and 0 <= width <= 16
            and type(legacy) is bool
            and (not legacy or width <= 8)
        )
        if width > 8:
            return "pair"
        return "fold" if not legacy and 1 <= width <= self.retained else "single"


def resident(capacity, live):
    """The producer numbers nine 16-byte vectors per column in either half."""
    require(
        type(capacity) is int
        and capacity in (2, 4)
        and type(live) is int
        and 1 <= live <= capacity
    )
    data = []
    for thread in range(18 * capacity):
        half, within = divmod(thread, 9 * capacity)
        valid = within < 9 * live
        for word in range(4):
            data.append((half, within * 4 + word) if valid else None)
    return tuple(data)


def certificate(mapping, live, *, addresses=None):
    """Invert consumer reads in logical column order, including all zeroes.

    A row address is provided by one of the 32 lanes of ldmatrix.x4.
    Only one parity of tensor columns contributes to the final write.
    """
    require(type(mapping) is PacketMap and mapping.valid())
    width = mapping.capacity
    data = resident(width, live)
    vectors = tuple(mapping.addresses(t) for t in range(4))
    if addresses is not None:
        require(
            type(addresses) is tuple
            and len(addresses) == 4
            and all(
                type(v) is tuple and len(v) == 32 and all(type(a) is int for a in v)
                for v in addresses
            )
        )
        vectors = addresses
    used = set()
    consumed = set()
    stores = Counter()
    for pair, row in enumerate(vectors):
        for start in range(0, 32, 8):
            banks = set()
            for a in row[start : start + 8]:
                require(
                    0 <= a <= len(data) - 4
                    and a % 4 == 0
                    and a % 36 >= 4
                    and a // (36 * width) == pair // 2
                )
                for w in range(a, a + 4):
                    banks.add((w + 8) % 32)
                    used.add(w)
            require(len(banks) == 32)
        for high in (0, 1):
            segment = pair * 2 + high
            half, q = divmod(segment, 4)
            for column in range(width):
                # The half2 coefficient for the 32-byte stripe is in the first vector.
                logical = 36 * column
                header = 36 * width * half + logical + q
                require(
                    data[header] == ((half, logical + q) if column < live else None)
                )
                used.add(header)
                consumed.add(header)
                for word in range(8):
                    vector, offset = divmod(word, 4)
                    provider = 8 * (2 * high + vector) + 2 * column + mapping.parity
                    pos = row[provider] + offset
                    expected = logical + 4 + 8 * q + word
                    require(data[pos] == ((half, expected) if column < live else None))
                    require(pos == 36 * width * half + expected and pos not in consumed)
                    consumed.add(pos)
    require(used == consumed == set(range(len(data))))
    for thread in range(256):
        warp, lane = divmod(thread, 32)
        up_row = 8 * warp + lane // 4
        column = lane % 4
        if column < live:
            stores[up_row, column] += 1
    require(stores == Counter({(r, c): 1 for r in range(64) for c in range(live)}))
    require(8 + len(data) + 4096 <= 4680)
    return {
        "columns": live,
        "valid_words": sum(v is not None for v in data),
        "padded_words": data.count(None),
        "written_per_block": len(stores),
        "shared_end": 8 + len(data) + 4096,
        "full_waves": len(vectors) * 4,
    }


def candidates(mapping):
    """Return all contiguous extensions of the already tested prefix."""
    require(
        type(mapping) is PacketMap
        and mapping in solve(mapping.capacity, mapping.parity)
    )
    for live in range(1, mapping.capacity + 1):
        certificate(mapping, live)
    return tuple(Bound(mapping.capacity, k) for k in range(2, mapping.capacity + 1))
