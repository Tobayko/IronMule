"""Bounds for eliminating repeated inputs of a row-independent operator.

This is an offline planner. The native worker must compare all input
bytes, including scales, inside the current request and invocation. A token
ID, equality label or hash is never a substitute for that comparison.
"""

from dataclasses import dataclass
from fractions import Fraction


def _check(ok):
    if not ok:
        raise ValueError("invalid row reuse evidence")


def _int(x, lo=1, hi=2**63 - 1):
    return type(x) is int and lo <= x <= hi


def _classes(refs, n):
    _check(type(refs) is list and len(refs) == n)
    for i, k in enumerate(refs):
        _check(_int(k, 0, i) and refs[k] == k)


@dataclass(frozen=True)
class Packing:
    """Canonical first representative, never across a request boundary."""

    lengths: tuple
    source: tuple

    def __post_init__(self):
        _check(
            type(self.lengths) is tuple
            and 1 <= len(self.lengths) <= 16
            and all(_int(x, 1, 4096) for x in self.lengths)
            and type(self.source) is tuple
            and sum(self.lengths) == len(self.source) <= 4096
        )
        start = 0
        for size in self.lengths:
            for i in range(start, start + size):
                k = self.source[i]
                _check(_int(k, start, i) and self.source[k] == k)
            start += size

    @property
    def rows(self):
        return tuple(i for i, k in enumerate(self.source) if i == k)

    @property
    def scatter(self):
        mapping = {row: i for i, row in enumerate(self.rows)}
        return tuple(mapping[k] for k in self.source)

    def tiles(self, width):
        _check(_int(width, 1, 1024))
        return (len(self.source) + width - 1) // width, (
            len(self.rows) + width - 1
        ) // width


def partition(lengths, operands, results):
    """Use output equality as a veto, never as positive evidence."""
    _check(
        type(lengths) is tuple
        and 1 <= len(lengths) <= 16
        and all(_int(x, 1, 4096) for x in lengths)
    )
    n = sum(lengths)
    _check(n <= 4096)
    _classes(operands, n)
    _classes(results, n)
    _check(all(results[i] == results[k] for i, k in enumerate(operands)))
    start = 0
    source = []
    for size in lengths:
        reps = {}
        for i in range(start, start + size):
            source.append(reps.setdefault(operands[i], i))
        start += size
    return Packing(lengths, tuple(source))


def bounds(wall_ns, intervals, *, width):
    """Partition a wall clock into disjoint operator spans and other work.

    Intervals are relative to the engine start in execution order.
    One span covers all workers. The scenario assumes costs proportional
    to full tiles, zero eligibility, copying and scatter costs and all
    other times held fixed. The ceiling erases eligible spans completely.
    """
    _check(
        _int(wall_ns)
        and _int(width, 1, 1024)
        and type(intervals) is list
        and 1 <= len(intervals) <= 4096
    )
    end = 0
    total = eligible = base = kept = rows = useful = 0
    model = Fraction()
    for entry in intervals:
        _check(type(entry) is tuple and len(entry) == 3)
        a, b, plan = entry
        _check(
            _int(a, end, wall_ns - 1)
            and _int(b, a + 1, wall_ns)
            and type(plan) is Packing
        )
        end = b
        before, after = plan.tiles(width)
        base += before
        kept += after
        rows += len(plan.source)
        useful += len(plan.rows)
        total += b - a
        if after < before:
            eligible += b - a
            model += Fraction((b - a) * (before - after), before)
    return {
        "wall_ns": wall_ns,
        "operators_ns": total,
        "residual_ns": wall_ns - total,
        "eligible_ns": eligible,
        "tile_scenario_ns": int(model),
        "rows": rows,
        "kept": useful,
        "tiles": base,
        "remaining": kept,
        "measured_saving_ns": None,
        "adopt": False,
    }
