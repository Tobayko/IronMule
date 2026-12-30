"""Budgeted trial selection for offline experiments.

This model can rank experiments and estimate risk. Its targets include
negative measurements. Only the independent measuring process can report a
successful trial. Never load a model matrix from an unverified checkpoint.
"""

import math
from dataclasses import dataclass


def _check(ok):
    if not ok:
        raise ValueError("invalid trial policy input or unstable fit")


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


@dataclass(frozen=True)
class Trial:
    """One complete labelled observation in fractions of the reference time."""

    saving: float
    worst: float
    success: bool
    elapsed: int

    def __post_init__(self):
        _check(
            type(self.success) is bool
            and type(self.elapsed) is int
            and 0 < self.elapsed < 2**63
            and _number(self.worst)
            and _number(self.saving)
            and -1e6 <= self.worst <= self.saving < 1
            and (not self.success or self.worst > 0)
        )

    @property
    def reward(self):
        return self.saving if self.success else 0.0


def _dot(row, x):
    return math.fsum(a * b for a, b in zip(row, x, strict=True))


class Policy:
    """Recursive ridge with a unit prior and an explicit observation limit."""

    def __init__(self, dimensions):
        _check(type(dimensions) is int and 1 <= dimensions <= 64)
        self.dimensions = dimensions
        self._p = tuple(
            tuple(float(i == j) for j in range(dimensions)) for i in range(dimensions)
        )
        self._w = ((0.0,) * dimensions,) * 4
        self._seen = frozenset()

    def branch(self):
        """Share immutable rows up to this point. Purchases stay in one branch."""
        child = object.__new__(Policy)
        child.__dict__ = self.__dict__.copy()
        return child

    def _response(self, features):
        _check(
            type(features) is tuple
            and len(features) == self.dimensions
            and all(_number(v) and -1 <= v <= 1 for v in features)
            and features[0] == 1
        )
        z = tuple(_dot(row, features) for row in self._p)
        variance = _dot(z, features)
        _check(0 <= variance <= self.dimensions + 1e-8)
        return tuple(_dot(row, features) for row in self._w), variance, z

    def observe(self, identity, features, trial, allowance_ns):
        _check(
            type(identity) is str
            and 0 < len(identity) <= 128
            and identity not in self._seen
            and len(self._seen) < 4096
            and type(trial) is Trial
            and type(allowance_ns) is int
            and 0 < allowance_ns < 2**63
        )
        labels = (
            trial.saving,
            trial.saving - trial.worst,
            float(trial.success),
            trial.elapsed / allowance_ns,
        )
        means, variance, z = self._response(features)
        gain = tuple(v / (1 + variance) for v in z)
        weights = tuple(
            tuple(a + (target - estimate) * g for a, g in zip(row, gain, strict=True))
            for row, target, estimate in zip(self._w, labels, means, strict=True)
        )
        precision_inverse = tuple(
            tuple(a - factor * b for a, b in zip(row, gain, strict=True))
            for row, factor in zip(self._p, z, strict=True)
        )
        self._p, self._w = precision_inverse, weights
        self._seen = self._seen | {identity}

    def predict(self, features, *, explore=False):
        _check(type(explore) is bool)
        (saving, gap, probability, cost), variance, _ = self._response(features)
        saving = min(1.0, saving)
        worst = saving - max(0.0, gap)
        probability = min(1.0, max(0.0, probability))
        uncertainty = math.sqrt(variance)
        information = math.log1p(variance) / 2
        cost = max(0.0, cost)
        # Risk and execution time penalize acquisition. A bounded information
        # bonus is permitted for a later probe in a predeclared experiment.
        score = (
            saving
            + 0.35 * min(0.0, worst)
            + 0.03 * probability
            - 0.04 * uncertainty
            - 0.01 * cost
            + (0.08 * min(1.0, information) / (1.0 + cost) if explore else 0)
        )
        return {
            "saving": saving,
            "worst": worst,
            "probability": probability,
            "uncertainty": uncertainty,
            "information": information,
            "expected_cost_fraction": cost,
            "score": score,
        }

    def state(self):
        return {
            "dimensions": self.dimensions,
            "inverse": [list(row) for row in self._p],
            "weights": [list(row) for row in self._w],
            "samples": sorted(self._seen),
            "version": 1,
        }
