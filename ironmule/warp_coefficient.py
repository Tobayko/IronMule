"""Synthesize subgroup addresses and a mixed-precision transport schedule.

Round exactly once in the original precision. The placement of a lossless
widening may vary per coefficient, independently of the column and the row.
"""

from dataclasses import dataclass

from . import warp_exchange as exchange


def _check(predicate):
    if not predicate:
        raise ValueError("invalid coefficient transport")


WIDTHS = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True)
class Segment:
    width: int
    words: tuple[int, ...]

    def __post_init__(self):
        _check(
            type(self.width) is int
            and self.width in WIDTHS
            and type(self.words) is tuple
            and len(self.words) == 4
        )
        _check(
            all(type(v) is int and 0 <= v < self.width for v in self.words)
            and len(set(self.words)) == 4
        )

    def supplier(self, lane, row_high, half):
        _check(
            type(lane) is int
            and 0 <= lane < 32
            and type(row_high) is int
            and row_high in (0, 1)
            and type(half) is int
            and half in (0, 1)
        )
        return (lane // self.width) * self.width + self.words[2 * row_high + half]

    @property
    def clamp(self):
        return ((32 - self.width) << 8) | 31


def resolve(schedule):
    """Infer a subgroup with constant source indices, if one exists."""
    _check(type(schedule) is exchange.Schedule)
    rows = tuple(schedule.row(i) for i in range(32))
    result = []
    for width in WIDTHS:
        values = []
        for high in (0, 1):
            for half in (0, 1):
                indices = {
                    src - (lane // width) * width
                    for lane in range(32)
                    for src in range(32)
                    if rows[src] == lane // 4 + 8 * high and src % 2 == half
                }
                if len(indices) == 1 and 0 <= min(indices) < width:
                    values.append(min(indices))
        if len(values) == 4:
            result.append(Segment(width, tuple(values)))
    _check(len(result) <= 1)
    return result[0] if result else None


def verify(schedule, route, *, grouped):
    """Independently verify the original and paired row numbers and all consumers."""
    _check(
        type(schedule) is exchange.Schedule
        and type(route) is Segment
        and type(grouped) is bool
    )
    coverage = set()
    supplies = set()
    for warp in range(8):
        local = warp % 4 if grouped else warp
        for lane in range(32):
            for result in range(4):
                high = result // 2
                row = local * 16 + high * 8 + lane // 4
                column = (
                    2 * (lane % 4) + result % 2 + (8 * (warp // 4) if grouped else 0)
                )
                for g in range(8):
                    at = route.supplier(lane, high, g // 4)
                    index = (local * 32) + at
                    _check(
                        schedule.row(index) == row
                        and (at % 2) * 4 + (g % 4) == g
                        and at == schedule.supplier(lane, high, g // 4)
                    )
                    coverage.add((row, column, g))
                    supplies.add((32 * warp + at, g % 4))
    _check(len(coverage) == 8192 and len(supplies) == 1024)
    return len(coverage)


@dataclass(frozen=True)
class Program:
    paired: bool
    segmented: bool
    mask: int

    def __post_init__(self):
        _check(
            type(self.paired) is bool
            and type(self.segmented) is bool
            and type(self.mask) is int
            and 0 <= self.mask < 16
        )

    @property
    def key(self):
        return (
            ("p" if self.paired else "s")
            + ("g" if self.segmented else "w")
            + format(self.mask, "x")
        )

    def widened(self, group):
        _check(type(group) is int and 0 <= group < 8)
        return bool(self.mask & (1 << (group % 4)))

    def forecast(self):
        # A pair of coefficients serves both columns in a row.
        # Four broadcasts per *index* (two halves times two rows).
        count = self.mask.bit_count()
        packed, expanded = 4 * (4 - count), 4 * count
        sends = packed + 2 * expanded
        before = 2 * count
        after = 2 * packed
        _check(sends + before + after == 48 - 2 * count)
        return {
            "x_widths": [before, after],
            "x_word_shuffles": sends,
            "y_widths": 32,
            "expected_half_conversions": before + after + 32,
            "index_registers": 0 if self.segmented else 4,
            "estimated_issue_change": -2 * count,
            "timing": None,
            "device": False,
        }


def panel():
    """Group each full-warp treatment with its segmented counterfactual."""
    return tuple(
        tuple(
            Program(paired, segmented, mask)
            for mask in range(lo, lo + 4)
            for segmented in (False, True)
        )
        for lo in range(0, 16, 4)
        for paired in (False, True)
    )


def corpus():
    return {p.key: p for group in panel() for p in group}
