"""Exact response prediction for matched experiments with three binary factors.

A half fraction balances each pair of factors. The complement of a missing
cell reverses every main effect. It preserves the two-way interactions,
so the additive extrapolation can be wrong even without measurement noise.
Each identified training unit has at most one vote per output. A zero
slope prior makes a constant forecast when there is no evidence.
"""

from dataclasses import dataclass
from fractions import Fraction

from .trial_history import digest, integer, require

OBSERVED = (0, 3, 5, 6)
TARGETS = (1, 2, 4, 7)


def _check(rows, count):
    require(type(rows) is tuple and len(rows) == count and type(rows[0]) is tuple)
    width = len(rows[0])
    require(
        1 <= width <= 32
        and all(
            type(row) is tuple
            and len(row) == width
            and all(integer(v, -(1 << 40), 1 << 40) for v in row)
            for row in rows
        )
    )
    return width


@dataclass(frozen=True, slots=True)
class Fractional:
    """Only the acquired cells in the registered order, without holdout prices."""

    points: tuple

    def __post_init__(self):
        require(type(self.points) is tuple and len(self.points) == 4)
        require(
            all(
                type(pair) is tuple
                and len(pair) == 2
                and type(pair[0]) is int
                and pair[0] == arm
                for arm, pair in zip(OBSERVED, self.points, strict=True)
            )
        )
        _check(self.values, 4)

    @property
    def values(self):
        return tuple(v for _, v in self.points)

    def geometry(self):
        observed = dict(self.points)
        center = tuple(
            Fraction(sum(column), 4) for column in zip(*self.values, strict=True)
        )
        contrasts = tuple(
            tuple(m - v for m, v in zip(center, observed[7 ^ i], strict=True))
            for i in TARGETS
        )
        return center, contrasts


@dataclass(frozen=True, slots=True)
class Cube:
    """One completed unit. The caller binds the domain and program identities."""

    identity: str
    domain: str
    rows: tuple

    def __post_init__(self):
        require(digest(self.identity) and digest(self.domain))
        _check(self.rows, 8)

    def acquired(self):
        return Fractional(tuple((i, self.rows[i]) for i in OBSERVED))

    def effects(self):
        """Walsh coefficients in bit mask order including the mean at zero."""
        return tuple(
            tuple(
                Fraction(
                    sum(
                        v if (i & mask).bit_count() % 2 == 0 else -v
                        for i, v in enumerate(column)
                    ),
                    8,
                )
                for column in zip(*self.rows, strict=True)
            )
            for mask in range(8)
        )

    def slopes(self):
        center, design = self.acquired().geometry()
        slopes = []
        for j, m in enumerate(center):
            norm = sum(x[j] ** 2 for x in design)
            if not norm:
                slopes.append(None)
                continue
            cross = sum(
                x[j] * (self.rows[i][j] - m)
                for x, i in zip(design, TARGETS, strict=True)
            )
            slopes.append(max(Fraction(-1), min(Fraction(1), cross / norm)))
        return tuple(slopes)


@dataclass(frozen=True, slots=True)
class Response:
    domain: str
    history: tuple
    support: tuple
    coefficients: tuple

    def __post_init__(self):
        require(
            digest(self.domain)
            and type(self.history) is tuple
            and len(self.history) <= 64
            and all(digest(key) for key in self.history)
            and len(set(self.history)) == len(self.history)
            and type(self.support) is tuple
            and type(self.coefficients) is tuple
            and len(self.coefficients) == len(self.support)
            and 1 <= len(self.support) <= 32
            and all(integer(n, 0, len(self.history)) for n in self.support)
            and all(type(b) is Fraction and -1 <= b <= 1 for b in self.coefficients)
        )
        if self.history:
            require(
                all(
                    abs(b) <= Fraction(n, n + 1)
                    for b, n in zip(self.coefficients, self.support, strict=True)
                )
            )
        else:
            require(set(self.coefficients) in ({Fraction(0)}, {Fraction(1)}))

    def predict(self, identity, domain, partial):
        require(
            digest(identity)
            and identity not in self.history
            and digest(domain)
            and domain == self.domain
            and type(partial) is Fractional
            and len(partial.values[0]) == len(self.support)
        )
        center, design = partial.geometry()
        return tuple(
            tuple(
                m + b * x
                for m, b, x in zip(center, self.coefficients, row, strict=True)
            )
            for row in design
        )


def fit(history):
    """Fit on complete units without converting a constant axis into evidence."""
    require(type(history) is tuple and 1 <= len(history) <= 64)
    require(all(type(unit) is Cube for unit in history))
    first = history[0]
    require(
        all(
            unit.domain == first.domain and len(unit.rows[0]) == len(first.rows[0])
            for unit in history
        )
    )
    numbers = []
    support = []
    for column in zip(*(unit.slopes() for unit in history), strict=True):
        slopes = [x for x in column if x is not None]
        numbers.append(sum(slopes, Fraction(0)) / (len(slopes) + 1))
        support.append(len(slopes))
    return Response(
        first.domain,
        tuple(unit.identity for unit in history),
        tuple(support),
        tuple(numbers),
    )


def control(domain, width, additive):
    require(integer(width, 1, 32) and type(additive) is bool)
    return Response(domain, (), (0,) * width, (Fraction(int(additive)),) * width)


def residuals(unit, predictions, scales):
    """Signed errors and per-output losses on the other half of a cube."""
    require(type(unit) is Cube and type(predictions) is tuple and len(predictions) == 4)
    require(type(scales) is tuple and len(scales) == len(unit.rows[0]))
    require(all(integer(x, 1, 1 << 40) for x in scales))
    errors = []
    for i, point in zip(TARGETS, predictions, strict=True):
        require(
            type(point) is tuple
            and len(point) == len(scales)
            and all(type(v) is Fraction for v in point)
        )
        errors.append(tuple(p - v for p, v in zip(point, unit.rows[i], strict=True)))
    mae = []
    mse = []
    for col, d in zip(zip(*errors, strict=True), scales, strict=True):
        mae.append(sum(abs(x) for x in col) / (4 * d))
        mse.append(sum(x * x for x in col) / (4 * d * d))
    return {
        "signed": tuple(errors),
        "absolute": tuple(mae),
        "squared": tuple(mse),
        "mae": sum(mae) / len(scales),
        "mse": sum(mse) / len(scales),
    }
