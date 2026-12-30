"""Learn the limit of a matched instruction comparison on the CPU.

The calibration unit is a *logical* reader group at J=8, all Y blocks.
Input requests are bytes at the instruction interface. They say nothing
about cache hits, occupancy, end-to-end timing or safe deployment.
"""

from collections import Counter
from dataclasses import dataclass

from . import expert_table, expert_tiles
from .expert_transfer import require


@dataclass(frozen=True)
class Work:
    issued: int
    enabled: int
    requested: int

    def __post_init__(self):
        require(all(type(x) is int for x in self.values()))

    def values(self):
        return (self.issued, self.enabled, self.requested)

    def combine(self, other, factor=1):
        require(type(other) is Work and type(factor) is int)
        return Work(
            *(
                a + b * factor
                for a, b in zip(self.values(), other.values(), strict=True)
            )
        )

    @classmethod
    def from_counts(cls, new, old):
        keys = ("issued", "enabled", "global_input")
        require(
            all(
                type(s) is dict
                and all(type(s.get(k)) is int and s[k] >= 0 for k in keys)
                and s["enabled"] <= s["issued"]
                for s in (old, new)
            )
        )
        return cls(*(new[k] - old[k] for k in keys))


ZERO = Work(0, 0, 0)


@dataclass(frozen=True)
class Boundary:
    singles: int
    pairs: int
    nine: int
    excess: int
    reader: Work

    def __post_init__(self):
        require(
            type(self.reader) is Work
            and all(
                type(x) is int and x >= 0
                for x in (self.singles, self.pairs, self.nine, self.excess)
            )
            and self.singles + self.pairs > 0
            and self.nine <= self.pairs
            and self.pairs - self.nine <= self.excess <= 7 * (self.pairs - self.nine)
        )

    def writer_ceiling(self):
        """Largest signed producer delta allowing a strict decline in each count."""
        return Work(*(-v - 1 for v in self.reader.values()))

    def with_writer(self, measured):
        require(type(measured) is Work)
        return self.reader.combine(measured)

    def sites(self, measured):
        """Necessary (not sufficient) pair-loop savings given unchanged routing."""
        issued = self.with_writer(measured).issued
        if issued < 0:
            return 0
        per_site = 2 * expert_tiles.GRID_Y * expert_tiles.WARPS * 4 * self.pairs
        return 1 + issued // per_site if per_site else None


@dataclass(frozen=True)
class Frontier:
    """A two-segment affine model, with the transition width separately fitted."""

    single: Work
    nine: Work
    ten: Work
    step: Work

    def __post_init__(self):
        require(
            all(
                type(item) is Work
                for item in (self.single, self.nine, self.ten, self.step)
            )
        )

    @classmethod
    def fit(cls, changes):
        require(
            type(changes) is tuple
            and len(changes) == 17
            and all(type(c) is Work for c in changes)
            and changes[0] == ZERO
        )
        rule = cls(
            changes[1], changes[9], changes[10], changes[11].combine(changes[10], -1)
        )
        # The predicate changes at nine, but the request slope is continuous.
        require(rule.nine.requested + rule.step.requested == rule.ten.requested)
        for width, observed in enumerate(changes[1:], 1):
            require(rule.estimate({width: 1}).reader == observed)
        return rule

    def estimate(self, shapes):
        require(
            type(shapes) is dict
            and shapes
            and all(
                type(w) is int and 0 <= w <= 16 and type(n) is int and n > 0
                for w, n in shapes.items()
            )
        )
        s = sum(n for w, n in shapes.items() if 1 <= w <= 8)
        p = sum(n for w, n in shapes.items() if w >= 10)
        h = shapes.get(9, 0)
        x = sum((w - 10) * n for w, n in shapes.items() if w > 10)
        value = (
            ZERO.combine(self.single, s)
            .combine(self.nine, h)
            .combine(self.ten, p)
            .combine(self.step, x)
        )
        return Boundary(s, p + h, h, p + x, value)

    def project(self, histogram):
        n = expert_tiles.size(histogram)
        rows = expert_table.reference(histogram)
        shapes = Counter(
            8 + code if code > 0 else high - low
            for _, low, high, code in rows
            if code <= 8
        )
        result = self.estimate(dict(shapes))
        require(
            sum(shapes.values()) + result.pairs == len(rows) == n + 256
            and sum(k * m for k, m in shapes.items()) == 8 * n
        )
        return result
