"""Numerical forecasts for bounded offline studies, with no execution authority.

Each response is a simultaneous target: pass probability, realized utility,
elapsed fraction and the signed margins of each independent criterion. A
failed intervention therefore still contributes its measured side effects.
Selection never sees a program image or duration before purchase.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, sqrt

from ._experience_store import encode, sha
from .trial_history import digest, integer, require

MODELS = ("pooled", "by_action", "nearby", "regression")
MAX_TRIALS = 1024
MAX_ARMS = 64


def _vector(v, n):
    require(
        type(v) is tuple
        and 1 <= len(v) <= n
        and all(type(x) in (int, float) and -1 <= x <= 1 for x in v)
    )


@dataclass(frozen=True, slots=True)
class Proposal:
    source: str
    action: str
    features: tuple[float, ...]

    def __post_init__(self):
        require(digest(self.source) and digest(self.action))
        _vector(self.features, 48)
        require(self.features[0] == 1)

    def wire(self):
        return [self.source, self.action, list(self.features)]


@dataclass(frozen=True, slots=True)
class Result:
    """Bound a completed measurement to one action and one evidence domain.

    All margins are scaled in advance. A negative margin is a veto. Other
    independent checks may still veto a row with all nonnegative margins.
    """

    proposal: Proposal
    domain: str
    image: str
    margins: tuple[float, ...]
    utility: float
    passed: bool
    elapsed_ns: int

    def __post_init__(self):
        require(
            type(self.proposal) is Proposal
            and digest(self.domain)
            and digest(self.image)
        )
        _vector(self.margins, 16)
        require(
            type(self.passed) is bool
            and type(self.utility) in (int, float)
            and 0 <= self.utility <= 1
            and self.passed == (self.utility > 0)
            and (not self.passed or min(self.margins) >= 0)
            and integer(self.elapsed_ns, 1, 2**60)
        )

    def targets(self, cap_ns):
        require(integer(cap_ns, 1, 2**60) and self.elapsed_ns <= cap_ns)
        return (int(self.passed), self.utility, self.elapsed_ns / cap_ns, *self.margins)

    def wire(self):
        return [
            self.proposal.wire(),
            self.domain,
            self.image,
            list(self.margins),
            self.utility,
            self.passed,
            self.elapsed_ns,
        ]


@dataclass(frozen=True, slots=True)
class Estimate:
    targets: tuple[float, ...]
    uncertainty: float

    def __post_init__(self):
        _vector(self.targets, 19)
        require(
            len(self.targets) >= 4
            and min(self.targets[:3]) >= 0
            and type(self.uncertainty) in (int, float)
            and 0 <= self.uncertainty <= 1
        )

    def wire(self):
        return [list(self.targets), self.uncertainty]

    def score(self, bonus=0.0):
        """Expected utility dominates. Positive forecasts cannot grant a pass."""
        p, gain, cost, *m = self.targets
        risk = fsum(max(0.0, -x) for x in m) / len(m)
        return (gain + 0.125 * p - 0.125 * risk + bonus * self.uncertainty) / (1 + cost)

    def errors(self, values):
        delta = [p - v for p, v in zip(self.targets, values, strict=True)]
        brier = delta[0] ** 2
        loss = (
            0.35 * brier
            + 0.30 * delta[1] ** 2
            + 0.1 * delta[2] ** 2
            + 0.25 * fsum((v / 2) ** 2 for v in delta[3:]) / len(delta[3:])
        )
        require(0 <= loss <= 1.0000001)
        return {"error": delta, "loss": loss, "brier": brier}


def mix(weights, views):
    require(
        tuple(weights) == tuple(views) == MODELS
        and all(0 <= x <= 1 for x in weights.values())
        and abs(fsum(weights.values()) - 1) < 1e-12
    )

    def weighted(values):
        return max(
            -1.0,
            min(
                1.0, fsum(w * v for w, v in zip(weights.values(), values, strict=True))
            ),
        )

    columns = zip(*(m.targets for m in views.values()), strict=True)
    return Estimate(
        tuple(weighted(c) for c in columns),
        weighted(m.uncertainty for m in views.values()),
    )


def _dot(a, b):
    return fsum(x * y for x, y in zip(a, b, strict=True))


def distance(a, b):
    return fsum(abs(x - y) for x, y in zip(a.features, b.features, strict=True))


class Forecaster:
    """Kernel and multi-output ridge models with a shared immutable prior.

    The inverse covariance is updated once for the whole vector. It is
    never loaded from untrusted input. Branching copies no mutable array.
    """

    def __init__(self, domain, features, margins, cap_ns):
        require(
            digest(domain)
            and integer(features, 1, 48)
            and integer(margins, 1, 16)
            and integer(cap_ns, 1, 2**60)
        )
        self.domain, self.cap_ns = domain, cap_ns
        self.center = (0.5, 0.0, 0.5) + (0.0,) * margins
        self.p = tuple(
            tuple(float(i == j) for j in range(features)) for i in range(features)
        )
        self.w = ((0.0,) * features,) * len(self.center)
        self.rows = ()
        self.images = frozenset()
        self.sources = frozenset()
        self.commitment = sha(
            encode(["multi-target/1", domain, features, margins, cap_ns])
        )

    def branch(self):
        clone = object.__new__(type(self))
        clone.__dict__ = vars(self).copy()
        return clone

    def _response(self, action):
        require(
            type(action) is Proposal
            and len(action.features) == len(self.p)
            and action.source not in self.sources
        )
        x = action.features
        z = tuple(_dot(q, x) for q in self.p)
        variance = _dot(x, z)
        require(0 <= variance <= len(x) + 1e-7)
        response = tuple(
            c + _dot(w, x) for c, w in zip(self.center, self.w, strict=True)
        )
        return response, variance, z

    def observe(self, row):
        require(
            type(row) is Result
            and row.domain == self.domain
            and row.image not in self.images
            and len(self.rows) < MAX_TRIALS
        )
        target = row.targets(self.cap_ns)
        require(len(target) == len(self.center))
        mean, var, z = self._response(row.proposal)
        gain = tuple(u / (1.0 + var) for u in z)
        weights = tuple(
            tuple(w + (y - est) * a for w, a in zip(r, gain, strict=True))
            for r, y, est in zip(self.w, target, mean, strict=True)
        )
        inverse = tuple(
            tuple(v - a * b for v, b in zip(q, z, strict=True))
            for q, a in zip(self.p, gain, strict=True)
        )
        stamp = sha(encode([self.commitment, row.wire()]))
        self.p, self.w = inverse, weights
        self.images = self.images | {row.image}
        self.sources = self.sources | {row.proposal.source}
        self.rows += ((row.proposal, target),)
        self.commitment = stamp

    def predict(self, proposal):
        raw, var, _ = self._response(proposal)
        sums = [[v for v in self.center] for _ in range(3)]
        mass = [1.0] * 3
        for other, target in self.rows:
            same = proposal.action == other.action
            near = 1.0 / (1 + distance(proposal, other)) ** 2
            for i, weight in enumerate((1.0, float(same), near)):
                if weight:
                    mass[i] += weight
                    for j, y in enumerate(target):
                        sums[i][j] += y * weight
        views = {
            k: Estimate(tuple(v / mass[i] for v in sums[i]), 1 / sqrt(mass[i]))
            for i, k in enumerate(MODELS[:3])
        }
        views["regression"] = Estimate(
            tuple(min(1.0, max(0.0 if j < 3 else -1.0, x)) for j, x in enumerate(raw)),
            sqrt(var / (1 + var)),
        )
        return views
