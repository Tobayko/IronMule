"""Discover a fused selector and block index for the 256-thread Q4_K header tile."""

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class HeaderTile:
    bit: int
    terms: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if not (
            type(self.bit) is int
            and self.bit in range(8)
            and type(self.terms) is tuple
            and 0 < len(self.terms) <= 8
            and all(
                type(t) is tuple
                and len(t) == 2
                and all(type(z) is int for z in t)
                and 0 < t[0] < 256
                and -7 <= t[1] <= 8
                for t in self.terms
            )
        ):
            raise ValueError("invalid header expression")
        used = 1 << self.bit
        for mask, _ in self.terms:
            if used & mask:
                raise ValueError("overlapping header bits")
            used |= mask

    def evaluate(self, tid):
        if type(tid) is not int or tid not in range(256):
            raise ValueError("unsupported CTA thread")
        index = 0
        for mask, shift in self.terms:
            value = tid & mask
            index += value << shift if shift >= 0 else value >> -shift
        return (tid >> self.bit) & 1, index


def nominal(tid):
    if type(tid) is not int or tid not in range(256):
        raise ValueError("unsupported CTA thread")
    row = (tid // 32) * 16 + (tid % 32) // 4 + 8 * ((tid // 2) % 2)
    return (row // 8) % 2, (8 * (row // 16) + row % 8) * 8


def synthesize(observations):
    if not (
        type(observations) is tuple
        and len(observations) == 256
        and all(
            type(v) is tuple
            and len(v) == 2
            and type(v[0]) is type(v[1]) is int
            and v[0] in (0, 1)
            and v[1] in range(0, 512, 8)
            for v in observations
        )
    ):
        raise ValueError("incomplete header assignment")
    bits = []
    groups = {}
    for i in range(8):
        mask = 1 << i
        gate, index = observations[mask]
        if gate:
            bits.append(i)
        if index:
            if index & (index - 1):
                raise ValueError("non-bitwise offset")
            shift = index.bit_length() - 1 - i
            groups[shift] = groups.get(shift, 0) | mask
    if len(bits) != 1:
        raise ValueError("ambiguous selector")
    value = HeaderTile(
        bits[0], tuple(sorted((mask, shift) for shift, mask in groups.items()))
    )
    if any(value.evaluate(t) != v for t, v in enumerate(observations)):
        raise ValueError("nonlinear address")
    return value


@lru_cache(maxsize=1)
def program():
    return synthesize(tuple(nominal(i) for i in range(256)))


def coefficient_masks():
    return tuple(
        m for m in range(16) if (m & 5).bit_count() == 1 and (m & 10).bit_count() == 1
    )
