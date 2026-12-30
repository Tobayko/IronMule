"""Synthesize a small set of byte anchors for a 64-row Q4_K projection.

Find the shortest exact activation panel calculation on the active
domain separately. None of the search results authorizes execution.
"""

from functools import lru_cache
from itertools import product

from . import expert_packets as packets
from .expert_transfer import require

LAYOUT = packets.Layout(tile=64)
ACTIVE = 2 * 8 * 9


def divider(size):
    """The first integer reciprocal whose rounding never crosses a bucket."""
    require(type(size) is int and 2 <= size <= 1024)
    for shift in range(1, 32):
        mul = ((1 << shift) + size - 1) // size
        end = mul * (2 * size - 1)
        if end >= 1 << 32:
            break
        if mul * (size - 1) < 1 << shift and end < 2 << shift:
            return mul, shift
    raise ValueError("unrepresentable reciprocal")


def packet_indices(active, mul, shift):
    require(type(active) is int and active == ACTIVE)
    require(
        type(mul) is type(shift) is int
        and 0 < mul
        and 0 < shift < 32
        and (active - 1) * mul < 1 << 32
    )
    result = []
    for v in range(active):
        half = v * mul >> shift
        slot = v - half * 72
        require(half == int(v >= 72) and divmod(v, 72) == (half, slot))
        require(4 * v == half * 288 + 4 * slot)
        result.append((half, slot))
    return tuple(result)


@lru_cache(maxsize=1)
def candidates():
    """Solve exact lane displacements, excluding links across K steps."""
    layout = LAYOUT
    steps, _, _ = packets.dimensions(layout)
    rows = packets.discover(layout, True, False)
    options = []
    for j in range(steps):
        choices = []
        for i in range(j + 1):
            v = rows[j].offset - rows[i].offset
            valid = 0 <= v < 65536 and all(
                rows[k + i].row == rows[k + j].row
                and rows[k + j].offset - rows[k + i].offset == v
                for k in (0, steps)
            )
            if valid:
                choices.append((i, v))
        require(choices and choices[-1] == (j, 0))
        options.append(choices)
    return tuple(q for q in product(*options) if all(q[i] == (i, 0) for i, _ in q))


def select(bits):
    require(type(bits) is int and bits in (15, 16))

    def score(p):
        return len({i for i, _ in p}), max(v for _, v in p), p

    return min(
        (p for p in candidates() if all(0 <= v < 1 << bits for _, v in p)), key=score
    )


@lru_cache(maxsize=2, typed=True)
def coverage(bits):
    """Bind the schedule, two arithmetic forms and all destination addresses."""
    addresses = select(bits)
    sequence = tuple(packets.Packet(h, i, v) for h in range(2) for i, v in addresses)
    report = packets.verify(LAYOUT, sequence)
    occupied = set()
    for step, (anchor, skip) in enumerate(addresses):
        for t in range(256):
            row = (t >> 3) + 32 * step
            r = (t >> 3) + 32 * anchor
            q = t & 7
            require((t // 8 + 32 * step, t % 8) == (row, q))
            byte = 144 * (((r & 7) << 3) + ((r & 112) << 2)) + 16 * (q + 1) + skip
            gate, ref = packets.source(LAYOUT, t, step, 0)
            require(byte == ref and bool(r & 8) == gate and r >> 3 & 1 == row >> 3 & 1)
            offset = 32 * row + 4 * (q ^ (row & 7))
            require(0 <= offset <= 4092 and offset not in occupied)
            occupied.add(offset)
    require(occupied == set(range(0, 4096, 4)))
    return report["packets_checked"], report["max_byte"], len(occupied)


def proof(bits):
    count, last, slots = coverage(bits)
    mul, shift = divider(ACTIVE // 2)
    positions = packet_indices(ACTIVE, mul, shift)
    valids = [sum(j < 9 * w for _, j in positions) for w in range(1, 9)]
    require(
        valids == [w * 18 for w in range(1, 9)]
        and 8 + 4 * (slots + ACTIVE) <= 18720 // 4
    )
    return {
        "bits": bits,
        "candidates": len(candidates()),
        "packets_checked": count,
        "last": last,
        "slots": slots,
        "activation": valids,
        "mul": mul,
        "shift": shift,
        "rows": [list(q) for q in select(bits)],
        "device": False,
        "grant": False,
        "service": False,
    }
