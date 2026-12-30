"""A bounded response surface for CPU-only, held-out acquisition experiments.

The original recursive estimator is an immutable reference. Independently
regressing both the median and minimum could predict a minimum above the
median. Learn the nonnegative separation in log elapsed-ratio space.
"""

import math
from dataclasses import asdict, dataclass

from ironmule._experience_store import encode, sha

from . import dream_dense_learning as prior
from . import dream_dense_progress as calibration
from .dream_match import need

ir = prior.ir
load = calibration.load
same = calibration.same
SOURCE = "5995f7acde8ad318255fc74441c53c32e7ad1532626c84eec51291d5abd28b3e"
STATE = "4c36dfcfc4d2b2948abd62143c576e9f0952510e666bef5ebfac3aa8c68d2a6f"
BOOK = "9eb63b02caa7169490b6aae035619c3e728a955c02d282917964843d7ca93ac6"


class Bounded:
    """Update an extra positive spread target on the original covariance."""

    def __init__(self):
        self.base = prior.Response()
        self.gap = [0.0] * len(self.base.weights[0])

    def add(self, program, width, observation):
        need(type(observation) is prior.Result, "unknown label")
        x = prior.features(program, width)
        _, variance, z = self.base.moments(program, width)
        target = math.log1p(-observation.worst) - math.log1p(-observation.saving)
        delta = (target - self.base._dot(x, self.gap)) / (1 + variance)
        params = [v + d * delta for v, d in zip(self.gap, z, strict=True)]
        need(all(math.isfinite(v) for v in params), "nonfinite update")
        self.base.add(program, width, observation)
        self.gap = params

    def predict(self, program, width):
        prior_estimate = self.base.predict(program, width)
        value = prior_estimate["saving"]
        gap = self.base._dot(self.gap, prior.features(program, width))
        need(
            math.isfinite(gap)
            and all(math.isfinite(v) for v in prior_estimate.values()),
            "nonfinite state",
        )
        gap = max(0.0, gap)
        need(
            0 <= gap < 64 and math.isfinite(value) and value < 1, "unsafe extrapolation"
        )
        worst = value - (1 - value) * math.expm1(gap)
        new_utility = prior_estimate["score"] + 0.35 * (
            min(0.0, worst) - min(0.0, prior_estimate["worst"])
        )
        result = prior_estimate | {"worst": worst, "score": new_utility}
        need(
            worst <= value and all(math.isfinite(v) for v in result.values()),
            "invalid interval",
        )
        return result

    def state(self):
        return {"version": 1, "ridge": self.base.state(), "log_ratio_gap": self.gap}


def programs(raw):
    need(
        sha(raw["programs340.json"]) == calibration.screen.prior.PROGRAMS,
        "different search domain",
    )
    return {
        i: ir.Program(**v)
        for i, v in enumerate(load(raw, "programs340")["programs"], 1)
    }


@dataclass(frozen=True)
class Seed:
    """A verified offline research seed. No serving keys or activation."""

    options: dict
    rows: dict
    fixed: int

    def verify(self):
        record = {
            "fixed": self.fixed,
            "programs": [[k, asdict(p)] for k, p in sorted(self.options.items())],
            "inputs": [[*k, asdict(v)] for k, v in sorted(self.rows.items())],
        }
        need(
            sha(encode(record))
            == "1af870d8239d692422441b84796b61948a6b36f5656f3365408833a4b830f4b7",
            "stale or changed learner inputs",
        )

    def model(self, bounded, learned):
        model = Bounded() if bounded else prior.Response()
        if learned:
            for (i, k), v in sorted(self.rows.items()):
                model.add(self.options[k], prior.WIDTHS[i], v)
        return model


def restore(raw):
    """Retrain from receipts. Cached matrices never set the research state."""
    need(
        sha(raw["scores342.json"]) == SOURCE
        and sha(raw["model342.json"]) == STATE
        and sha(raw["attest344.json"]) == BOOK,
        "foreign model, scope or learning evidence",
    )
    options = programs(raw)
    scores = load(raw, "scores342")
    history = load(raw, "attest344")
    need(
        scores["protocol"] == calibration.screen.PLAN
        and history["score"] == sha(encode(scores))
        and history["action"] == "require_new_prospective_test"
        and history["labels"] == 48,
        "untrusted calibration",
    )
    rows = prior.matrix(scores)
    model, fixed = prior.train(rows, options)
    same(load(raw, "model342"), model.state())
    need(fixed == 3 and sha(encode(model.state())) == history["model"], "unbound seed")
    result = Seed(options, rows, fixed)
    result.verify()
    return result


def predict(model, options, proposals, width):
    available = sorted(set(options) - set(proposals))
    need(
        available
        and type(width) is int
        and min(prior.WIDTHS) <= width <= max(prior.WIDTHS),
        "unseen regime",
    )
    forecasts = {k: model.predict(options[k], width) for k in available}
    arm = max(available, key=lambda k: (forecasts[k]["score"], -k))
    return arm, forecasts[arm]


def roster(seed, identity, widths):
    """Publish every first forecast and the bounded research support in advance."""
    seed.verify()
    same(identity, calibration.screen.panel.check.identity("stock"))
    need(
        type(widths) is list
        and len(widths) == 12
        and len(set(widths)) == 12
        and not set(prior.WIDTHS) & set(widths),
        "duplicate or trained geometry",
    )
    saved = seed.model(True, True)
    baseline = seed.model(False, True)
    rows = []
    for n in widths:
        k, first = predict(saved, seed.options, {}, n)
        j, old = predict(baseline, seed.options, {}, n)
        rows.append(
            {
                "width": n,
                "bounded": k,
                "forecast": first,
                "reference": j,
                "unbounded": old,
                "catalog": {
                    str(key): saved.predict(p, n) for key, p in seed.options.items()
                },
            }
        )
    return {
        "hardware": identity,
        "programs": calibration.screen.prior.PROGRAMS,
        "model": sha(encode(saved.state())),
        "source": SOURCE,
        "history": BOOK,
        "fixed": seed.fixed,
        "tasks": rows,
        "adopt": False,
        "service": None,
        "usd": 0,
    }
