"""An experimental CPU ranker for completed, paired A6000 probes.

Predict the regret difference to the current reference directly. A forecast
does not extend the experiment budget or allow the target to serve traffic.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_learning as old
from . import dream_performance_choice as pc

VERSION = "ironmule.paired-rank/1"


def _gap(matrix):
    risks = old._risk(matrix)
    return risks - risks[0]


def _pick(order, values):
    pc.check(all(math.isfinite(values[i]) for i in order))
    return min(order, key=lambda i: (values[i], i))


def _prediction(order, values):
    return {
        "order": list(order),
        "choice": _pick(order, values),
        "deltas": [float(values[i]) for i in order],
        "permission": False,
    }


@dataclass(frozen=True, slots=True)
class Ranker:
    source: str
    forward: tuple[tuple[float, ...], ...]
    differences: tuple[float, ...]
    slope: tuple[float, ...]
    state: str

    def snapshot(self):
        record = asdict(self)
        del record["state"]
        return {"schema": VERSION, **record}

    def nominate(self, opened, *, use_forward=True):
        """Use only the opened measurements. Never read a hidden action."""
        pc.check(
            sha(encode(self.snapshot())) == self.state and type(use_forward) is bool
        )
        observed = old._values(opened)
        ids = sorted(opened)
        # Common slopes transfer residuals across the actions. Each
        # intervention keeps its own conditional mean.
        deltas = {0: 0.0}
        for i in ids[1:]:
            delta = self.differences[i]
            if use_forward:
                delta += float((observed[i] - self.forward[i]) @ self.slope)
            deltas[i] = delta
        return _prediction(ids, deltas)


def fit(hosts):
    """Fit on complete hosts only. Each host has exactly three blocks."""
    pairs = pc._rows(hosts)
    pc.check(1 <= len(pairs) <= 64)
    observations = []
    effects = []
    for blocks in pairs:
        for first, second in blocks:
            observations.append(
                np.stack(list(old._values(dict(enumerate(first))).values()))
            )
            effects.append(_gap(old._logs(second)))
    forward = np.stack(observations)
    reverse = np.stack(effects)
    x_center, y_center = forward.mean(axis=0), reverse.mean(axis=0)
    # Exact constant columns must stay zero despite round-off in a mean.
    x_center = np.where(np.ptp(forward, axis=0) == 0, forward[0], x_center)
    x = (forward - x_center)[:, 1:, :].reshape(-1, pc.M)
    y = (reverse - y_center)[:, 1:].ravel()
    scale = np.sqrt((x * x).mean(axis=0))
    scale = np.where(scale > 0, scale, 1.0)
    z = x / scale
    slope = np.linalg.solve(z.T @ z + len(y) * np.eye(pc.M), z.T @ y) / scale
    pc.check(np.isfinite(slope).all() and y_center[0] == 0)
    payload = {
        "source": sha(encode(hosts)),
        "forward": tuple(tuple(row) for row in x_center.tolist()),
        "differences": tuple(y_center.tolist()),
        "slope": tuple(slope.tolist()),
    }
    return Ranker(**payload, state=sha(encode({"schema": VERSION, **payload})))


def decisions(conditional, rankers, opened):
    """Ablate the predictor and the set of actions used to price regret."""
    pc.check(set(rankers) == {1, 2, 4})
    base = conditional.suggest(opened)
    ids = sorted(opened)
    pc.check(0 in ids and base["choice"] in ids)
    matrix = np.asarray(base["expected"])
    local = _gap(matrix[ids])
    original = _prediction(ids, dict(zip(ids, local, strict=True)))
    pc.check(original["choice"] == base["choice"])
    # Forecasts for unopened actions may define an alternative benchmark.
    # An unopened action is never eligible for nomination.
    return {
        "original": original,
        "forecast_minima": _prediction(ids, _gap(matrix)),
        "training_means": rankers[4].nominate(opened, use_forward=False),
        **{f"direct_{n}": rankers[n].nominate(opened) for n in (1, 2, 4)},
    }
