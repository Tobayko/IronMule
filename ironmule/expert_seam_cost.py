"""Price a grouped expert routing table from cumulative assignments on CPU.

All values are signed differences in work at a fixed instruction interface.
No context switch or workload dispatch is performed here. The budget of a
matched comparison includes exactly one producer call for the whole grid.
"""

from collections import Counter
from dataclasses import dataclass

from . import expert_tiles
from .expert_frontier import Boundary, Frontier, Work
from .expert_transfer import require


@dataclass(frozen=True)
class Layout:
    columns: int
    seam_owners: int
    tails: int
    widths: tuple[int, ...]

    def __post_init__(self):
        require(
            type(self.widths) is tuple
            and len(self.widths) == 17
            and all(
                type(x) is int and x >= 0
                for x in (self.columns, self.seam_owners, self.tails, *self.widths)
            )
            and 2 <= self.columns <= 256
            and 1 <= self.seam_owners <= self.columns
            and self.tails <= 256
        )
        require(
            sum(k * v for k, v in enumerate(self.widths)) == 8 * self.columns
            and self.single + 2 * self.paired == self.columns + self.tails
            and self.widths[0] + self.tails == 256
            and self.single + self.paired >= max(8, self.tails)
            and self.columns <= self.single + 2 * self.paired
        )

    @property
    def single(self):
        return sum(self.widths[1:9])

    @property
    def paired(self):
        return sum(self.widths[9:])

    @property
    def writer(self):
        # Base record, nonempty seam owner, each seam, secondary record,
        # and a nonempty trailing fragment. Count each term only once.
        return (
            20 * 256
            + 2 * self.seam_owners
            + 20 * self.columns
            + 3 * (self.single + self.paired - self.tails)
            + 14 * self.tails
        )

    def estimate(self, curve: Frontier):
        require(type(curve) is Frontier)
        bound = curve.estimate({i: x for i, x in enumerate(self.widths) if x})
        require(bound.singles == self.single and bound.pairs == self.paired)
        return bound

    @classmethod
    def count(cls, hits):
        columns = expert_tiles.size(hits)
        require(2 <= columns <= 256)
        at = owners = tails = 0
        widths = Counter()
        for c in hits:
            # Number of aligned beginnings inside [at,at+c).
            seams = (at + c + 7) // 8 - (at + 7) // 8
            blocks = (c + 7) // 8
            require(0 <= blocks - seams <= 1)
            owners += int(bool(seams))
            tails += blocks - seams
            if blocks % 2:
                widths[min(c, 8)] += 1
            if blocks >= 2:
                widths[9 + (c - 1) % 8] += 1
                widths[16] += blocks // 2 - 1
            at += c
        require(at == 8 * columns)
        widths[0] = 256 - tails
        return cls(columns, owners, tails, tuple(widths[i] for i in range(17)))


@dataclass(frozen=True)
class Forecast:
    layout: Layout
    boundary: Boundary

    def __post_init__(self):
        require(
            type(self.layout) is Layout
            and type(self.boundary) is Boundary
            and self.layout.paired == self.boundary.pairs
            and self.layout.single == self.boundary.singles
            and self.layout.widths[9] == self.boundary.nine
            and sum(n * (w - 9) for w, n in enumerate(self.layout.widths) if w >= 10)
            == self.boundary.excess
        )

    @property
    def issued(self):
        return self.layout.writer + self.boundary.reader.issued

    @property
    def strict_margin(self):
        return self.boundary.writer_ceiling().issued - self.layout.writer

    @property
    def extra_pair_sites(self):
        # Hold the dispatch and table builder fixed. Strict inequalities
        # require one more reduction even when the ratio is an integer.
        if self.issued < 0:
            return 0
        if not self.layout.paired:
            return None
        return self.boundary.sites(Work(self.layout.writer, 0, 0))


def price(hits, curve):
    layout = Layout.count(hits)
    estimate = layout.estimate(curve)
    require(estimate == curve.project(hits))
    return Forecast(layout, estimate)


@dataclass(frozen=True)
class SiteTarget:
    """Issue bound only, holding the descriptor format and execution paths fixed."""

    single_max: int
    pair_max: int
    charge: int
    unit: int
    sites: int
    witness: int
    deficit: int

    def verify(self, forecast):
        require(type(forecast) is Forecast)
        f = forecast
        s, p = f.layout.single, f.layout.paired
        require(
            f.layout.writer <= self.charge * (s + p) + 36 * s + 58 * p
            and f.issued <= self.single_max * s + self.pair_max * p
            and f.issued - self.unit * p * self.sites < 0
        )


def target(curve):
    """Derive a tight number of sites for a uniform pair-only loop edit.

    Every legal call has at least eight distinct experts. Each contributes
    at least one group. For S singles and P pairs the unchanged writer has
    at most 5120 + 22 N + 14(S+P) extra instructions, because A<=N and
    T<=S+P. Also N<=S+2P. Charge 5120/8 per group. This loose upper bound
    is sufficient only when a *legal* witness refutes the previous integer.
    """
    require(type(curve) is Frontier)
    charge = 20 * expert_tiles.N_EXPERTS // expert_tiles.TOP_K
    unit = 2 * expert_tiles.GRID_Y * expert_tiles.WARPS * 4
    single = curve.single.issued + charge + 36
    pair = max(curve.estimate({i: 1}).reader.issued for i in range(9, 17)) + charge + 58
    require(
        charge * expert_tiles.TOP_K == 5120 and unit == 512 and single < 0 and pair > 0
    )
    sites = 1 + pair // unit
    # Realizable on any eight distinct indices. The token can select each once.
    hits = expert_tiles.from_ranks(bytes(range(8)) * 16)
    worst = price(hits, curve)
    demand = worst.issued - unit * worst.layout.paired * (sites - 1)
    require(worst.layout.single == 0 and worst.layout.paired == 8 and demand >= 0)
    rule = SiteTarget(single, pair, charge, unit, sites, worst.issued, demand)
    rule.verify(worst)
    return rule
