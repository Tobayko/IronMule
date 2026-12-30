"""Certify a fixed-reader delta for every admissible top-8 histogram.

Both readers must use exactly the same producer. The amount is additive
over experts only if empty slots cost the same. A positive contribution
from a single expert has an executable witness: feed that same count to
eight experts (or disjoint top-8 lists when the count is one).
"""

from dataclasses import dataclass

from . import expert_tiles
from .expert_seam_cost import Layout


def _check(rule):
    if not rule:
        raise ValueError("unverified reader envelope")


@dataclass(frozen=True)
class ReaderEnvelope:
    deltas: tuple[int, ...]

    def __post_init__(self):
        _check(
            type(self.deltas) is tuple
            and len(self.deltas) == 17
            and all(type(v) is int for v in self.deltas)
            and self.deltas[0] == 0
        )

    def cost(self, n):
        _check(type(n) is int and n in range(257))
        # Price the last (possibly partial) block first. Pair from the
        # right. A preceding unpaired block is always eight columns.
        if n <= 8:
            return self.deltas[n]
        full, last = divmod(n - 1, 8)
        return (
            self.deltas[9 + last]
            + ((full - 1) // 2) * self.deltas[16]
            + ((full - 1) % 2) * self.deltas[8]
        )

    def price(self, hits):
        route = Layout.count(hits)
        linear = sum(self.cost(n) for n in hits)
        total = sum(q * v for q, v in zip(route.widths, self.deltas, strict=True))
        _check(total == linear)
        return total

    def witness(self, n):
        _check(type(n) is int and n in range(1, 257))
        if n == 1:
            raw = bytes(range(16))
        else:
            raw = bytes(range(8)) * n
        h = expert_tiles.from_ranks(raw)
        actual = self.price(h)
        _check(actual == (16 if n == 1 else 8) * self.cost(n))
        return {
            "tokens": len(raw) // 8,
            "experts": sum(v > 0 for v in h),
            "multiplicity": n,
            "issued_delta": actual,
        }

    def extreme(self, maximum):
        _check(type(maximum) is bool)
        choose = max if maximum else min
        value = choose(self.cost(n) for n in range(257))
        m = next(n for n in range(257) if self.cost(n) == value)
        witness = None if not m else self.witness(m)
        # Repeated disjoint lists cover all 256 experts exactly m times.
        # This attains the per-expert bound at 32*m tokens for m<=8.
        if 1 <= m <= 8:
            h = expert_tiles.from_ranks(bytes(range(256)) * m)
            _check(self.price(h) == 256 * value)
            witness = {
                "tokens": 32 * m,
                "experts": 256,
                "multiplicity": m,
                "issued_delta": self.price(h),
            }
        return {
            "bound": 256 * value,
            "witness": witness,
            "tight": witness is not None and witness["issued_delta"] == 256 * value,
        }

    def report(self):
        positive = [n for n in range(1, 257) if self.cost(n) > 0]
        worst = self.extreme(True)
        return {
            "differences": list(self.deltas),
            "best": self.extreme(False),
            "worst": worst,
            "safe_for_all_counts": not positive,
            "first_increase": self.witness(positive[0]) if positive else None,
            "unfavorable_counts": positive,
            "assumption": "same_writer_and_width_dependent_issued_work",
            "device": False,
            "service": False,
        }
