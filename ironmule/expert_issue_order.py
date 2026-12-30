"""Explore independent CTA producer schedules for the packed Q4_K reader."""

from functools import lru_cache
from itertools import permutations

BASE = (4, 0, 1, 2, 3)


def check(order):
    if (
        type(order) is not tuple
        or len(order) != 5
        or any(type(i) is not int for i in order)
        or set(order) != set(BASE)
    ):
        raise ValueError("incomplete producer schedule")
    return order


@lru_cache(maxsize=1)
def schedules():
    """Benchmark two extremes for inserting the conditional transfer."""
    results = {}
    for order in permutations(BASE):
        weights = tuple(i for i in order if i != 4)
        if tuple(i for i in weights if i) != (1, 2, 3):
            continue
        zero = weights.index(0)
        activation = order.index(4)
        if zero in (0, 3) and activation in (1, 4):
            results[zero, activation] = order
    if len(results) != 4:
        raise ValueError("incomplete order search")
    return tuple(results[k] for k in sorted(results))


def stores(width, live, operand, tid):
    if any(type(x) is not int for x in (width, live, operand, tid)) or (
        width not in (2, 4)
        or live not in (1, 2)
        or operand not in range(5)
        or tid not in range(256)
    ):
        raise ValueError("unknown packet")
    if operand == 4:
        if tid >= width * 18:
            return None
        h, j = divmod(tid, 9 * width)
        valid = j < 9 * live
        return h * 9 * width + j, (2, h, j) if valid else None
    r = tid // 8 + 32 * operand
    u = tid % 8
    return width * 18 + 8 * r + (u ^ (r & 7)), (r >> 3 & 1, 8 * (r // 16) + (r & 7), u)


def footprint(width, live, order, *, fault=None):
    """Prove disjointness and independently invert each final shared address."""
    writes = {}
    sources = set()
    for part in check(order):
        for tid in range(256):
            op = stores(width, live, part, tid)
            if op is not None:
                addr, key = op
                if fault is not None and (part, tid) == fault[:2]:
                    addr += fault[2]
                if addr in writes or not 0 <= addr < width * 18 + 1024:
                    raise ValueError("conflicting write")
                if key is not None:
                    if key in sources:
                        raise ValueError("duplicate read")
                    sources.add(key)
                writes[addr] = key
    expected = []
    for h in range(2):
        for q in range(width):
            for packet in range(9):
                expected.append((2, h, q * 9 + packet) if q < live else None)
    for warp in range(8):
        for bank in range(2):
            for row in range(8):
                for slot in range(8):
                    expected.append((bank, warp * 8 + row, slot ^ row))
    if (
        len(sources) != 1024 + live * 18
        or len(writes) != len(expected)
        or tuple(writes.get(i) for i in range(len(expected))) != tuple(expected)
    ):
        raise ValueError("different stage")
    return tuple(expected)
