"""Synthesize and certify Q4_K packet addresses within two adjacent blocks.

Separate the aligned 16-byte instruction address into an even or actual
block base, C++ displacement, and PTX immediate. No shader text in the IR.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from . import expert_block_period as periodic
from ._experience_store import encode, sha

MODES = ("native", "byte", "immediate", "even")
SITES = ("first", "follower", "paired", "meta")
SHIFT = periodic.WIDTH
BLOCK = periodic.EXTENT // 2
ADDRESS_END = periodic.EXTENT


def _check(rule):
    if not rule:
        raise ValueError("invalid Q4 packet reader")


@dataclass(frozen=True, slots=True)
class Offset:
    paired_base: bool
    address: int
    literal: int
    meta: bool

    def __post_init__(self):
        _check(
            type(self.paired_base) is type(self.meta) is bool
            and all(
                type(n) is int and 0 <= n < ADDRESS_END and n % SHIFT == 0
                for n in (self.address, self.literal)
            )
        )

    def position(self, phase, lane):
        _check(
            type(phase) is int
            and phase in (0, 1)
            and type(lane) is int
            and 0 <= lane < (1 if self.meta else 8)
        )
        old = 0 if self.paired_base else phase * BLOCK
        result = old + self.address + self.literal + SHIFT * lane
        _check(0 <= result <= ADDRESS_END - SHIFT)
        return result


@dataclass(frozen=True, slots=True)
class Reader:
    layout: periodic.Period
    mode: str

    def __post_init__(self):
        _check(
            type(self.layout) is periodic.Period
            and self.mode in MODES
            and (self.layout == periodic.ORIGINAL or self.layout.allowed(0))
        )
        _check(self.mode != "native" or self.layout == periodic.ORIGINAL)
        # This lowering preserves the odd payload at logical byte 160.
        # Wider permutations require a separate lowering and proof.
        _check(
            self.layout.destinations[10] == 10
            and self.layout.destinations[1] in (0, 1, 2)
        )

    def offsets(self, site):
        _check(site in SITES)
        out = []
        for phase in (0, 1):
            logical = 9 * phase + int(site != "meta")
            target = self.layout.destinations[logical] * SHIFT
            if site == "meta":
                row = Offset(True, 0, target, True)
            else:
                paired = site == "follower" or self.mode == "even"
                move = target - (0 if paired else phase * BLOCK)
                if self.mode in ("native", "byte"):
                    literal = phase * BLOCK if paired else 0
                    address = move - literal
                else:
                    # Use a common C++ component and fold the difference into
                    # the immediate. The pointer remains inside the plane.
                    address = min(SHIFT, self.layout.destinations[1] * SHIFT)
                    literal = move - address
                row = Offset(paired, address, literal, False)
            out.append(row)
        return tuple(out)

    def verify(self):
        programs = {}
        dest = self.layout.destinations
        for site in SITES:
            offsets = self.offsets(site)
            for phase, op in enumerate(offsets):
                for lane in range(1 if site == "meta" else 8):
                    logical = 9 * phase + (0 if site == "meta" else 1 + lane)
                    expected = self.layout.translate(logical)
                    _check(op.position(phase, lane) == SHIFT * expected)
                    _check(self.layout.translate(expected, reverse=True) == logical)
            programs[site] = [asdict(off) for off in offsets]
        # Congruent extension across all even pairs in this plane. No carry
        # can escape a pair, row or expert. Metadata and payload never alias.
        _check(sorted(dest) == list(range(18)) and periodic.PACKETS % 18 == 0)
        return {
            "mode": self.mode,
            "format": self.layout.wire(),
            "digest": self.layout.fingerprint,
            "moves": programs,
            "period": ADDRESS_END,
            "coverage": periodic.PACKETS,
            "movement": list(self.layout.score[:4]),
        }

    @property
    def identity(self):
        return sha(encode(self.verify()))


def panel():
    a, b = periodic.choices()[:2]
    arms = (
        Reader(periodic.ORIGINAL, "native"),
        Reader(periodic.ORIGINAL, "byte"),
        *(Reader(layout, mode) for mode in MODES[1:] for layout in (a, b)),
    )
    _check(len({r.identity for r in arms}) == 8)
    return arms
