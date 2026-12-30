"""An envelope for the issued warp instructions in a complete route.

One observed logical group includes every row block and each K step.
An empty group must have zero instruction delta. No assumption of equal
cost across nonempty widths, request latency or hardware speed.
"""

from dataclasses import dataclass

from . import expert_tiles
from .expert_seam_cost import Layout
from .expert_transfer import require


@dataclass(frozen=True)
class Envelope:
    deltas: tuple[int, ...]

    def __post_init__(self):
        require(
            type(self.deltas) is tuple
            and len(self.deltas) == 17
            and all(type(v) is int for v in self.deltas)
            and self.deltas[0] == 0
        )

    @property
    def single(self):
        return max(self.deltas[1:9]) + 25

    @property
    def paired(self):
        return max(self.deltas[9:]) + 45

    def upper(self, layout):
        """For S singles, P pairs, T tails and A seam owners.

        The exact extra producer cost is
        5120 + 2A + 20N + 3(S+P) + 11T.
        Substitute N=S+2P-T. Every seam owner has at least one group,
        hence A<=S+P. The cost is at most 5120+25S+45P-9T.
        """
        require(type(layout) is Layout)
        s, p, t = layout.single, layout.paired, layout.tails
        require(
            layout.seam_owners <= s + p
            and layout.writer <= 5120 + 25 * s + 45 * p - 9 * t
        )
        return 5120 + self.single * s + self.paired * p - 9 * t

    def price(self, hits):
        layout = Layout.count(hits)
        # Each expert owns ceil(blocks/2) groups. A seam by definition
        # can only be owned by an expert with a nonempty interval.
        require(
            layout.seam_owners
            <= sum(n > 0 for n in hits)
            <= layout.single + layout.paired
        )
        observed = layout.writer + sum(
            v * n for v, n in zip(self.deltas, layout.widths, strict=True)
        )
        require(observed <= self.upper(layout))
        return observed

    @property
    def global_upper(self):
        # At least eight distinct experts per token and so at least
        # eight groups. This inequality would reverse for positive slopes.
        worst = max(self.single, self.paired)
        return None if worst > 0 else 5120 + expert_tiles.TOP_K * worst

    def assess(self):
        probes = {}
        for count in (8, 16):
            hits = expert_tiles.from_ranks(bytes(range(8)) * count)
            probes[str(count)] = self.price(hits)
        ceiling = self.global_upper
        require(ceiling is None or max(probes.values()) <= ceiling)
        return {
            "single_slope": self.single,
            "pair_slope": self.paired,
            "upper": ceiling,
            "examples": probes,
            "tight": ceiling is not None and max(probes.values()) == ceiling,
            "strict": ceiling is not None and ceiling < 0,
            "counterexample": max(probes.values()) >= 0,
        }
