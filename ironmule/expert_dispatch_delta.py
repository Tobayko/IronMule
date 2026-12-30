"""Plan bounded reader replays, conserving every physical slot and assignment.

A differential partition is an inventory, never evidence that skipping a
case is sound. Code equivalence and the matching prior result must be
checked by a separate verifier before any evidence can be reused.
"""

from collections import Counter
from dataclasses import dataclass

from .expert_tile_capacity import Bound

ORDER = ("single", "fold", "pair")
BATCH = 12


def _check(test):
    if not test:
        raise ValueError("unverified reader partition")


@dataclass(frozen=True, slots=True)
class Replay:
    original: Bound
    proposed: Bound
    complete: bool

    def __post_init__(self):
        _check(
            type(self.original) is Bound
            and type(self.proposed) is Bound
            and type(self.complete) is bool
            and self.original.columns == self.proposed.columns
        )

    def selects(self, width):
        first = self.original.mode(width, False)
        second = self.proposed.mode(width, False)
        return self.complete or first != second

    def partition(self, widths):
        _check(type(widths) is tuple and 0 < len(widths) <= 512)
        groups = {kind: [] for kind in ORDER}
        for i, width in enumerate(widths):
            if self.selects(width):
                groups[self.proposed.mode(width, False)].append(i)
        return tuple(
            (kind, tuple(group[j : j + BATCH]))
            for kind, group in groups.items()
            for j in range(0, len(group), BATCH)
        )

    def verify(self, widths, jobs):
        """Validate an independent submission including batch cuts and order."""
        _check(type(widths) is tuple and 0 < len(widths) <= 512 and type(jobs) is tuple)
        sequences = {k: [] for k in ORDER}
        before = -1
        executed = set()
        for job in jobs:
            _check(
                type(job) is tuple
                and len(job) == 2
                and type(job[0]) is str
                and job[0] in ORDER
                and type(job[1]) is tuple
                and 0 < len(job[1]) <= BATCH
            )
            kind, ids = job
            rank = ORDER.index(kind)
            _check(rank >= before and len(sequences[kind]) % BATCH == 0)
            for i in ids:
                _check(
                    type(i) is int
                    and 0 <= i < len(widths)
                    and i not in executed
                    and self.proposed.mode(widths[i], False) == kind
                    and (not sequences[kind] or sequences[kind][-1] < i)
                )
                sequences[kind].append(i)
                executed.add(i)
            before = rank
        # Derive the changed set from the two integer limits, independently
        # of the classification above. Pairs and zero-width slots never move.
        a, b = sorted((self.original.retained, self.proposed.retained))
        counts = Counter()
        for i, v in enumerate(widths):
            _check(type(v) is int and 0 <= v <= 16)
            changed = a < v <= b
            _check((i in executed) == (self.complete or changed))
            counts["changed"] += int(changed)
            counts["changed_words"] += 1024 * v * int(changed)
            prefix = "submitted" if i in executed else "retained"
            counts[prefix] += 1
            counts[prefix + "_ctas"] += 16 if v > 8 else 8
            counts[prefix + "_words"] += 1024 * v
        return {
            k: counts[k]
            for k in (
                "submitted",
                "submitted_ctas",
                "submitted_words",
                "retained",
                "retained_ctas",
                "retained_words",
                "changed",
                "changed_words",
            )
        } | {"batches": len(jobs)}
