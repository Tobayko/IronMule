"""CPU-only multi-output forecaster shared by Dream and chronological replay.

Each load uses one existing bounded online forecaster. Both execution orders
are targets of the SAME observation. A veto retains its signed measurements.
No parameters are deserialized and no prediction has qualification authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from statistics import fmean, median

from . import trial_forecast as tf
from ._experience_store import encode, sha
from .resource_roofline import _key, _nat

VERSION = "dream-hardware/1"
LOADS = ("2", "4", "8", "16", "aggregate", "mixed")
WIDTH = 7
ORDER = len(LOADS) * WIDTH
COUNT = 2 * ORDER
SLOTS = tuple(
    tuple(i + off + j for off in (0, ORDER) for j in range(WIDTH))
    for i in range(0, ORDER, WIDTH)
)
EXPERTS = ("neutral", "probe", "median", "noise", *tf.MODELS)
SCALE = 0.25
HORIZON_NS = 24 * 3600 * 10**9
MAX_STUDIES = 128


def _check(rule):
    if not rule:
        raise ValueError("invalid performance training evidence")


def _vec(items, n, bound):
    _check(
        type(items) is tuple
        and len(items) == n
        and all(type(v) in (float, int) and -bound <= v <= bound for v in items)
    )


def _bounded(x, limit=1.0):
    return min(limit, max(-limit, x))


def _as_tuple(x):
    return tuple(round(v, 10) for v in x)


def _diff(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def _mae(x, y):
    return fmean(map(abs, _diff(x, y)))


@dataclass(frozen=True, slots=True)
class Signal:
    """Only inputs observable at selection time. A domain permits research
    transfer between related workloads. A scope identifies one local runtime.
    """

    domain: str
    scope: str
    device: str
    parent: str
    source: str
    action: str
    features: tuple[float, ...]
    direct: tuple[float, ...]

    def __post_init__(self):
        _check(
            all(
                _key(k)
                for k in (
                    self.domain,
                    self.scope,
                    self.device,
                    self.parent,
                    self.source,
                    self.action,
                )
            )
        )
        _check(
            type(self.features) is tuple
            and 1 <= len(self.features) <= 41
            and self.features[0] == 1
        )
        _vec(self.features, len(self.features), 1)
        _vec(self.direct, ORDER, 1)

    def wire(self):
        return [
            self.domain,
            self.scope,
            self.device,
            self.parent,
            self.source,
            self.action,
            list(self.features),
            list(self.direct),
        ]

    def proposal(self, k):
        vector = tuple(_bounded(self.direct[i] / SCALE) for i in SLOTS[k][:WIDTH])
        return tf.Proposal(self.source, self.action, self.features + vector)


@dataclass(frozen=True, slots=True)
class Effect:
    signal: Signal
    trial: str
    passed: bool
    gains: tuple[float, ...]
    spread: tuple[float, ...]
    tested: tuple[bool, ...]
    elapsed_ns: int

    def __post_init__(self):
        _check(
            type(self.signal) is Signal
            and _key(self.trial)
            and type(self.passed) is bool
            and _nat(self.elapsed_ns, 1, HORIZON_NS)
        )
        _vec(self.gains, COUNT, 1e15)
        _vec(self.spread, COUNT, 1)
        _check(
            min(self.spread) >= 0
            and type(self.tested) is tuple
            and len(self.tested) == COUNT
            and all(type(v) is bool for v in self.tested)
        )
        _check(self.tested[:ORDER] == self.tested[ORDER:] and any(self.tested))
        if self.passed:
            _check(
                all(
                    not test or gain >= 0
                    for test, gain in zip(self.tested, self.gains, strict=True)
                )
            )

    def wire(self):
        return [
            self.signal.wire(),
            self.trial,
            self.passed,
            self.gains,
            self.spread,
            self.tested,
            self.elapsed_ns,
        ]

    def result(self, k):
        margins = tuple(_bounded(self.gains[i] / SCALE) for i in SLOTS[k])
        # These auxiliary targets describe a completely non-regressing panel
        # including measured but historically ungated dimensions. The Watcher
        # label for pass probability remains the original unmodified verdict.
        ok = self.passed and min(margins) >= 0
        return tf.Result(
            self.signal.proposal(k),
            self.signal.domain,
            self.trial,
            margins,
            float(ok),
            ok,
            self.elapsed_ns,
        )


def _row_set(rows):
    _check(
        type(rows) is tuple
        and 1 <= len(rows) <= 64
        and all(type(r) is Effect for r in rows)
    )
    first = rows[0].signal
    _check(
        all(
            (r.signal.device, r.signal.domain, len(r.signal.features))
            == (first.device, first.domain, len(first.features))
            for r in rows
        )
    )
    _check(
        len({r.trial for r in rows})
        == len(rows)
        == len({r.signal.source for r in rows})
    )


def _weight(loss):
    # The denominator is a running MAE, plus a small floor to avoid a single
    # lucky perfect forecast crowding out all the other views.
    raw = [1 / (0.002 + v) ** 2 for v in loss]
    return tuple(v / fsum(raw) for v in raw)


def _project(x):
    return tuple(_bounded(v, SCALE) for v in x)


def _losses(views, target):
    return tuple(_mae(views[k], target) for k in EXPERTS)


class Learner:
    """Rebuild from selected, verified rows. Commit a complete device panel
    in one operation so correlated trials never evaluate themselves.
    """

    def __init__(self, signal):
        _check(type(signal) is Signal)
        self.domain = signal.domain
        self.n = len(signal.features)
        self.models = tuple(
            tf.Forecaster(self.domain, self.n + WIDTH, 2 * WIDTH, HORIZON_NS)
            for _ in SLOTS
        )
        self.rows = ()
        self.regret = ()
        self.devices = frozenset()
        self.state = sha(encode([VERSION, self.domain, self.n, LOADS, EXPERTS]))

    def branch(self):
        new = object.__new__(type(self))
        new.__dict__ = vars(self).copy()
        return new

    def _views(self, signal):
        _check(
            type(signal) is Signal
            and signal.domain == self.domain
            and len(signal.features) == self.n
        )
        priors = {k: [0.0] * COUNT for k in tf.MODELS}
        for k, idx in enumerate(SLOTS):
            for name, est in self.models[k].predict(signal.proposal(k)).items():
                for j, v in zip(idx, est.targets[3:], strict=True):
                    priors[name][j] = v * SCALE
        middle = (
            tuple(
                median(vals) for vals in zip(*(r.gains for r in self.rows), strict=True)
            )
            if self.rows
            else (0.0,) * COUNT
        )
        noise = (
            tuple(
                -0.5 * median(vals)
                for vals in zip(*(r.spread for r in self.rows), strict=True)
            )
            if self.rows
            else (0.0,) * COUNT
        )
        return {
            "neutral": (0.0,) * COUNT,
            "probe": _project(signal.direct * 2),
            "median": _project(middle),
            "noise": _project(noise),
            **{name: tuple(v) for name, v in priors.items()},
        }

    def observe(self, rows):
        _row_set(rows)
        _check(
            len(self.regret) < MAX_STUDIES
            and len(self.rows) + len(rows) <= tf.MAX_TRIALS
        )
        staged = tuple(m.branch() for m in self.models)
        # Seal every row against the same prior before allowing a single fit.
        losses = [_losses(self._views(r.signal), r.gains) for r in rows]
        for r in rows:
            for k, model in enumerate(staged):
                model.observe(r.result(k))
        errors = tuple(fmean(c) for c in zip(*losses, strict=True))
        stamp = sha(encode([self.state, [r.wire() for r in rows], errors]))
        self.models = staged
        self.rows += rows
        self.regret += (errors,)
        self.devices = self.devices | {rows[0].signal.device}
        self.state = stamp

    def predict(self, signal, *, baselines=False):
        views = self._views(signal)
        count = len(self.rows)
        if count:
            columns = tuple(zip(*self.regret, strict=True))
            losses = tuple(fmean(c) for c in columns)
            weights = _weight(losses)
            estimate = tuple(
                fsum(w * v for w, v in zip(weights, col, strict=True))
                for col in zip(*views.values(), strict=True)
            )
        else:
            losses = None
            weights = (1.0,) + (0.0,) * (len(EXPERTS) - 1)
            estimate = views["neutral"]
        chance = (0.5 + sum(row.passed for row in self.rows)) / (1 + count)
        # Empirical deviations include previous vetoes and A/AA drift. They
        # are scale estimates, never confidence intervals or gate tolerances.
        uncertainty = None
        if count:
            uncertainty = _as_tuple(
                max(
                    median(r.spread[i] for r in self.rows),
                    median(abs(r.gains[i] - v) for r in self.rows),
                )
                for i, v in enumerate(estimate)
            )
        danger = {
            name: round(min(estimate[i] for i in idx), 10)
            for name, idx in zip(LOADS, SLOTS, strict=True)
        }
        report = {
            "model": VERSION,
            "state": self.state,
            "source": signal.source,
            "features": sha(encode(signal.wire())),
            "trained": count,
            "panels": len(self.regret),
            "devices": len(self.devices),
            "local_device": signal.device in self.devices,
            "projected": list(_as_tuple(estimate)),
            "deviation_scale": list(uncertainty) if uncertainty else None,
            "pass_probability": round(chance, 10),
            "pass_observations": sum(row.passed for row in self.rows),
            "min_predicted_by_load": danger,
            "median_postselection_ns": int(median(r.elapsed_ns for r in self.rows))
            if count
            else None,
            "weights": dict(zip(EXPERTS, _as_tuple(weights), strict=True)),
            "prior_mae": dict(zip(EXPERTS, _as_tuple(losses), strict=True))
            if count
            else None,
            "permission": False,
        }
        if baselines:
            report["baselines"] = {k: list(_as_tuple(v)) for k, v in views.items()}
        return report
