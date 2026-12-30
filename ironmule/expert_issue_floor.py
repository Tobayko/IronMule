"""Optimistic issue cost of a lane-wise integer program.

A physical warp can retire at most 32 distinct signed dot4 operations
per issued dot site. For disjoint optional regions charge the lowest
observed ratio of unavoidable sites to dot instructions. Even allow
fractional combinations of different paths. An undercount is safe for
eliminating a search branch, never for accepting one.
"""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Region:
    instructions: int
    dots: int

    def __post_init__(self):
        if not (
            type(self.instructions) is type(self.dots) is int
            and 0 < self.dots <= self.instructions <= 4096
        ):
            raise ValueError("unverified dot region")


@dataclass(frozen=True)
class IssueFloor:
    common: int
    alternatives: tuple[Region, ...]

    def __post_init__(self):
        a = self.alternatives
        if not (
            type(self.common) is int
            and 0 <= self.common <= 4096
            and type(a) is tuple
            and 1 <= len(a) <= 64
            and all(type(v) is Region for v in a)
            and self.common + sum(v.instructions for v in a) <= 4096
        ):
            raise ValueError("unverified common path")

    def estimate(self, lane_dots):
        if type(lane_dots) is not int or not 1 <= lane_dots <= 1 << 48:
            raise ValueError("unverified dot requirements")
        capacity = sum(v.dots for v in self.alternatives)
        ratio = min(Fraction(v.instructions, v.dots) for v in self.alternatives)
        dots = (lane_dots + 31) // 32
        iterations = (dots + capacity - 1) // capacity
        common = iterations * self.common
        guarded = (dots * ratio.numerator + ratio.denominator - 1) // ratio.denominator
        return {
            "warp_dots": dots,
            "capacity": capacity,
            "iterations": iterations,
            "ratio": [ratio.numerator, ratio.denominator],
            "common": common,
            "guarded": guarded,
            "minimum": common + guarded,
        }
