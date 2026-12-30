"""Synthesize packed activation addresses from the two-panel copy geometry.

The language consists of a depth plane, lane and panel, with a choice
of integer unit and a derived substitution for the first panel. No
compiler, service, host resources or arbitrary source inputs here.
"""

from dataclasses import dataclass
from math import gcd

from .expert_transfer import require

WORDS = 36
PACKET = 4
TILE = 8
SPAN = TILE * WORDS
LANES = SPAN // PACKET
PLANES = 16
END = 2048


@dataclass(frozen=True)
class Index:
    unit: int
    unsigned: bool
    lane: bool = False

    def __post_init__(self):
        require(
            type(self.unit) is int
            and 0 < self.unit <= PACKET
            and gcd(WORDS, SPAN, PACKET) % self.unit == 0
            and type(self.unsigned) is bool
            and type(self.lane) is bool
        )
        require(not self.lane or (self.unsigned and self.unit == PACKET))

    @property
    def terms(self):
        return WORDS // self.unit, SPAN // self.unit, PACKET // self.unit

    def offset(self, n, k, t, panel, valid):
        require(all(type(i) is int for i in (n, k, t, panel)) and type(valid) is bool)
        require(
            16 <= n <= END
            and n % TILE == 0
            and 0 <= k < 8
            and 0 <= t < 2 * LANES
            and panel in (0, 1)
            and (valid or panel == 1)
        )
        part, col = divmod(t, LANES)
        d, a, b = self.terms
        depth = n * (2 * k + part) * d
        if self.lane and not panel:
            return self.unit * ((2 * k * n + (n - TILE) * part) * d + t)
        return self.unit * (depth + (a * panel + b * col if valid else 0))

    def expression(self):
        d, a, b = self.terms
        n = "static_cast<unsigned>(ncols_y)" if self.unsigned else "ncols_y"
        term = f"{n}*(2*kb0+part)*{d}"
        shift = self.unit.bit_length() - 1
        require(1 << shift == self.unit and (288 >> shift, 4 >> shift) == (a, b))
        column = f"im480_from(panel,col)>>{shift}"
        total = f"({term}+(valid?({column}):0))"
        if self.lane:
            flat = f"((2*kb0*{n}+({n}-{TILE})*part)*{d}+tid)"
            total = f"(panel?{total}:{flat})"
        return f"y+{self.unit}*{total}"


def catalogue():
    limit = gcd(PACKET, WORDS, SPAN)
    units = [u for u in range(1, limit + 1) if not limit % u]
    return tuple(Index(u, s) for s in (False, True) for u in units) + (
        Index(limit, True, True),
    )


def proof():
    """Cover every (tail, panel, lane) and establish bounds for all slots.

    Depth is a common nonnegative multiple of n. For the substitution
    the coefficients of k*n and n*part are unchanged. Compare the
    remaining constant for each lane. Low is an existing caller offset.
    The minimum layout tests nonnegative subtraction. The endpoint
    with low=n-8-tail maximizes the absolute element offset.
    """
    forms = catalogue()
    maximum = -1
    checks = zero = 0
    for form in forms:
        d, a, b = form.terms
        require((d * form.unit, a * form.unit, b * form.unit) == (WORDS, SPAN, PACKET))
        require(2 * TILE > TILE and (not form.lane or d * TILE == LANES and b == 1))
    for other in range(1, 9):
        for panel in range(2):
            for tid in range(2 * LANES):
                part, col = divmod(tid, LANES)
                enabled = panel == 0 or col < 9 * other
                size = TILE + other
                intra = PACKET * (panel * LANES + col) if enabled else 0
                require(intra + PACKET <= size * WORDS and intra % PACKET == 0)
                zero += not enabled
                for n, k in ((16, 0), (END, 7)):
                    plane = 2 * k + part
                    offset = plane * n * WORDS + intra
                    low = n - size
                    end = low * WORDS + offset + PACKET
                    maximum = max(maximum, end)
                    require(
                        0 <= offset and end <= n * PLANES * WORDS and end * 4 < 2**31
                    )
                    for form in forms:
                        require(form.offset(n, k, tid, panel, enabled) == offset)
                        checks += 1
    require(maximum == PLANES * END * WORDS)
    return {
        "upper_byte_exclusive": maximum * 4,
        "checks": checks,
        "masked": zero,
        "legal_n": (END - 16) // TILE + 1,
        "lanes": 2 * LANES,
        "planes": PLANES,
    }
