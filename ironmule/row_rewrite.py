"""Synthesize a safe in-place expansion order for a row-wise projection.

An arithmetic worker writes one result per distinct input. The consumer
requires an unchanged dense output in the original order. Choose scratch
positions inside each worker's disjoint part of each request's destination.
"""

from dataclasses import dataclass
from itertools import product

from .row_reuse import Packing


def _check(ok):
    if not ok:
        raise ValueError("invalid row expansion")


@dataclass(frozen=True)
class Schedule:
    compact: bool
    reverse: bool

    def __post_init__(self):
        _check(type(self.compact) is bool and type(self.reverse) is bool)

    def simulate(self, plan):
        """Return the write trace and first clobbered slot, if any."""
        _check(type(plan) is Packing)
        rows = plan.rows
        origin = list(rows)
        if self.compact:
            offset = k = 0
            for n in plan.lengths:
                start = k
                while k < len(rows) and rows[k] < offset + n:
                    origin[k] = offset + k - start
                    k += 1
                offset += n
        src = tuple(origin[k] for k in plan.scatter)
        workspace = [None] * len(src)
        for i, j in zip(rows, origin, strict=True):
            _check(workspace[j] is None)
            workspace[j] = i
        order = range(len(src) - 1, -1, -1) if self.reverse else range(len(src))
        for i in order:
            if workspace[src[i]] != plan.source[i]:
                return (tuple(origin), src, i)
            workspace[i] = workspace[src[i]]
        _check(tuple(workspace) == plan.source)
        return tuple(origin), src, None

    @property
    def admissible(self):
        # A representative in its original slot is never overwritten.
        # With packing, local ranks never exceed their original position.
        # Reverse traversal then reads only locations not yet overwritten.
        return not self.compact or self.reverse


def _sets(prefix, n):
    if len(prefix) == n:
        yield Packing((n,), prefix)
        return
    i = len(prefix)
    for k in range(i + 1):
        if k == i or prefix[k] == k:
            yield from _sets((*prefix, k), n)


def synthesize():
    """Find one legal traversal per layout. Keep a witness for every rejected order."""
    chosen = {}
    evidence = []
    for compact, reverse in product((False, True), repeat=2):
        schedule = Schedule(compact, reverse)
        tested = 0
        fault = None
        for n in range(1, 8):
            for plan in _sets((), n):
                tested += 1
                _, _, slot = schedule.simulate(plan)
                if slot is not None:
                    fault = {"rows": list(plan.source), "wrong_slot": slot}
                    break
            if fault is not None:
                break
        _check(schedule.admissible == (fault is None))
        if schedule.admissible:
            chosen.setdefault(compact, schedule)
        evidence.append(
            {
                "compact": compact,
                "reverse": reverse,
                "tested": tested,
                "counterexample": fault,
            }
        )
    return tuple(chosen.values()), evidence
