"""Search for in-place coalescing opportunities in a canonical Q4_K block.

A pair of lanes reads one 16-byte header twice. Trading one redundant
lane for a payload can free a sector in the asynchronous path. Count
distinct 32- and 128-byte regions per instruction. The broadcast and
store are real extra work. No cache-hit or latency model is implied.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from . import expert_block_period as period
from .trial_history import require

BLOCK = 9 * period.WIDTH
WIDTH = period.WIDTH
PACKETS = tuple(range(8))


def _regions(addresses):
    return tuple(len({x // u for x in addresses}) for u in (32, 128))


def price(origin, phase, moved, paired):
    """Charge both consumer warps in a paired step and a single payload stream."""
    require(
        type(origin) is int
        and origin in range(0, 128, 16)
        and type(phase) is int
        and phase in (0, 1)
        and (moved is None or type(moved) is int and moved in PACKETS)
        and type(paired) is bool
    )
    header = origin + BLOCK * phase
    q = tuple(header + WIDTH * (i + 1) for i in PACKETS)
    first = _regions([header, header if moved is None else q[moved]])
    second = _regions([x for i, x in enumerate(q) if i != moved])
    return tuple((1 + int(paired)) * x + y for x, y in zip(first, second, strict=True))


@lru_cache(maxsize=1)
def choices():
    """Enumerate all single-packet trades robust to either consumer multiplicity."""
    found = []
    for phase in (0, 1):
        for item in PACKETS:
            comparisons = []
            for origin in range(0, 128, 32):
                for pair in (False, True):
                    old = price(origin, phase, None, pair)
                    fresh = price(origin, phase, item, pair)
                    comparisons.append((old[0] - fresh[0], old[1] - fresh[1]))
            if all(x > 0 and y >= 0 for x, y in comparisons):
                found.append((phase, item))
    return tuple(found)


@dataclass(frozen=True, slots=True)
class Trade:
    payload_lane: int
    phase: int
    packet: int
    before_issue: bool
    folded_only: bool
    ablation: bool = False

    def __post_init__(self):
        require(
            type(self.payload_lane) is int
            and self.payload_lane in (0, 1)
            and type(self.phase) is type(self.packet) is int
            and (self.phase, self.packet) in choices()
            and type(self.before_issue)
            is type(self.folded_only)
            is type(self.ablation)
            is bool
        )

    def changes(self, width):
        require(type(width) is int and 0 <= width <= 16)
        return bool(width and (not self.folded_only or width <= 4))

    def charge(self, width, origin):
        require(type(origin) is int and origin in range(0, 128, 32))
        moved = self.changes(width) and not self.ablation
        multiple = 1024 * int(width > 0)

        def total(change):
            pairs = [
                price(
                    (origin + 2 * BLOCK * group) % 128,
                    phase,
                    self.packet if change and self.phase == phase else None,
                    width > 8,
                )
                for group in range(4)
                for phase in (0, 1)
            ]
            return [multiple * sum(values) for values in zip(*pairs, strict=True)]

        return {
            "old": total(False),
            "new": total(moved),
            "bytes_redirected": multiple * 4 * WIDTH if moved else 0,
            "gain_ns": None,
            "eligible": False,
        }
