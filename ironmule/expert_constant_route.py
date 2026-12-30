"""Prove a scalar equality at a guarded launch before specializing callees.

The input grammar is deliberately small. A trusted source adapter supplies
individual conjuncts, a finite enum and the matching argument positions.
There is no general C++ parser or authority to run the derived program.
"""

import re
from dataclasses import dataclass

from ._experience_store import encode, sha
from .trial_history import integer, require

MODES = ("pair", "single", "fold")
MEMBER = re.compile(r"args(?:\.[a-z][a-z0-9_]*){1,4}")
NAME = re.compile(r"[a-z][a-z0-9_]{0,47}")
ENUM = re.compile(r"[A-Z][A-Z0-9_]{0,63}")


def _token(pattern, word):
    return type(word) is str and pattern.fullmatch(word) is not None


@dataclass(frozen=True, slots=True)
class Invariant:
    """One equality on a by-value parameter and exactly three consuming paths."""

    symbols: tuple
    equality: str
    actual: str
    formal: str
    uses: tuple

    def __post_init__(self):
        require(
            type(self.symbols) is tuple
            and 2 <= len(self.symbols) <= 32
            and all(_token(ENUM, v) for v in self.symbols)
            and len(set(self.symbols)) == len(self.symbols)
            and _token(MEMBER, self.actual)
            and len(self.actual) <= 96
            and _token(NAME, self.formal)
            and type(self.equality) is str
            and len(self.equality) <= 168
            and self.equality in tuple(f"{self.actual} == {v}" for v in self.symbols)
            and type(self.uses) is tuple
            and len(self.uses) == 3
            and all(
                type(pair) is tuple
                and len(pair) == 2
                and all(type(x) is str for x in pair)
                and pair == (kind, self.formal)
                for pair, kind in zip(self.uses, MODES, strict=True)
            )
        )

    @property
    def constant(self):
        return self.equality.split(" == ")[1]

    @property
    def value(self):
        return self.symbols.index(self.constant)

    def candidates(self):
        """Enumerate all subsets and compute the expression for each use."""
        return tuple(
            tuple(
                self.constant if mask & (1 << i) else name
                for i, (_, name) in enumerate(self.uses)
            )
            for mask in range(8)
        )

    def prove(self, program):
        require(
            type(program) is tuple
            and all(type(v) is str for v in program)
            and program in self.candidates()
        )
        events = []
        for other in (False, True):
            # -1 is the residual class for every value outside the enum.
            for op in range(-1, len(self.symbols)):
                inside = other and op == self.value
                for i, expression in enumerate(program):
                    applied = (
                        op
                        if expression == self.formal or not inside
                        else self.symbols.index(expression)
                    )
                    require(applied == op)
                    events.append((other, op, MODES[i], inside, applied))
        return len(events), sha(encode(events))


def footprint(ctas, sites, warps, issued):
    """Fixed-trace elision. Exclude arithmetic, instructions skipped and memory."""
    require(
        type(ctas) is tuple
        and type(sites) is tuple
        and len(ctas) == len(sites) == 3
        and all(integer(v, 0, 1 << 36) for v in ctas)
        and all(integer(v, 1, 1 << 14) for v in sites)
        and integer(warps, 1, 32)
        and integer(issued, 1, 1 << 62)
    )
    per = tuple(n * m * warps for n, m in zip(ctas, sites, strict=True))
    require(sum(per) < issued)
    return tuple(
        sum(x for i, x in enumerate(per) if mask & (1 << i)) for mask in range(8)
    )
