"""Identify whole local trial segments, before reading or resuming any of them.

This is an inventory check only. No path is followed and no retry is granted.
A caller still has to recheck the complete event links, workers, files and
time domain under an exclusive lock.
"""

from bisect import bisect_left
from dataclasses import dataclass, field
from itertools import accumulate

from .trial_event_file import LABEL


@dataclass(frozen=True, slots=True)
class ReceiptSequence:
    """Every member belongs to exactly one ordered group. No partial credit."""

    groups: tuple[tuple[str, ...], ...]
    _sizes: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.groups) is not tuple or not 1 <= len(self.groups) <= 4096:
            raise ValueError("unbounded receipt schedule")
        seen = set()
        for group in self.groups:
            if (
                type(group) is not tuple
                or not 1 <= len(group) <= 256
                or len(seen) + len(group) > 65536
            ):
                raise ValueError("unbounded receipt group")
            for name in group:
                if (
                    type(name) is not str
                    or len(name) > 88
                    or not LABEL.fullmatch(name)
                    or name in seen
                ):
                    raise ValueError("misplaced receipt")
                seen.add(name)
        object.__setattr__(self, "_sizes", (0, *accumulate(map(len, self.groups))))

    def prefix(self, observed: set[str]) -> int:
        """Return a possible contiguous prefix, never skip a missing receipt."""
        if type(observed) is not set or len(observed) > self._sizes[-1]:
            raise ValueError("unrecognized receipts")
        i = bisect_left(self._sizes, len(observed))
        if self._sizes[i] != len(observed):
            raise ValueError("incomplete receipt group")
        if any(type(name) is not str for name in observed) or any(
            key not in observed for group in self.groups[:i] for key in group
        ):
            raise ValueError("receipt gap or substitution")
        return i
