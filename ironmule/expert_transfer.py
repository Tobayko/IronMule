"""CPU-only transfer with prequential risk calibration for structural trials.

The policy has no evaluator, compiler, watcher, service state or cost authority.
Responses cannot be read in advance. A historical code identity never counts as
a second training example. The exact commit record includes the cold expert.
"""

import json
import math
from copy import deepcopy
from dataclasses import dataclass

from . import warp_coefficient as space
from ._experience_store import encode, sha

HORIZON = 8
EXPERTS = ("cold", "same", "other")
PREFIX = (0, 8, 16, 31)


def require(ok):
    if not ok:
        raise ValueError("unverified structural observation")


@dataclass(frozen=True)
class Action:
    program: space.Program
    correction: str

    def __post_init__(self):
        require(
            type(self.program) is space.Program
            and type(self.correction) is str
            and self.correction in ("legacy", "x", "y")
        )

    @property
    def key(self):
        return self.correction + "_" + self.program.key

    @property
    def estimate(self):
        """Source-only minimum saving against the applicable immediate reference."""
        p = self.program
        saving = 4 * (p.mask.bit_count() + int(p.segmented))
        if self.correction == "legacy":
            return saving
        early = (p.mask & 10).bit_count() if self.correction == "x" else 0
        # 32 high shifts disappear, 16 scale adjustments remain unless a
        # source lane performs one adjustment in place of four consumers.
        return saving + 16 + 6 * early - (16 if p.paired else 12)

    def coordinates(self):
        return self.program.mask + 16 * int(self.program.segmented)


def choices(paired, correction):
    require(type(paired) is bool and correction in ("x", "y"))
    return tuple(
        Action(p, correction) for p in space.corpus().values() if p.paired == paired
    )


@dataclass(frozen=True)
class Label:
    action: Action
    code: str
    sites: tuple[int, ...]
    pressure: int
    lead: tuple[int, ...]
    veto: tuple[str, ...]

    def __post_init__(self):
        require(
            type(self.action) is Action
            and type(self.code) is str
            and len(self.code) == 64
            and set(self.code) <= set("0123456789abcdef")
        )
        require(
            type(self.sites) is type(self.lead) is tuple
            and len(self.sites) == len(self.lead) == 1 + int(self.action.program.paired)
            and all(
                type(q) is int and abs(q) <= 8192 for q in (*self.lead, *self.sites)
            )
        )
        require(
            type(self.pressure) is int
            and abs(self.pressure) < 256
            and type(self.veto) is tuple
            and all(type(r) is str and 0 < len(r) <= 128 for r in self.veto)
            and self.veto == tuple(sorted(set(self.veto)))
        )
        require(
            bool(self.veto)
            or (
                min(self.sites) > 0
                and self.pressure <= 0
                and (self.action.correction == "legacy" or min(self.lead) >= 0)
            )
        )

    @property
    def utility(self):
        return min(self.sites) if not self.veto else 0

    @property
    def rank(self):
        return (
            -self.utility,
            -min(self.sites),
            -sum(self.sites),
            self.pressure,
            self.action.key,
        )

    def record(self):
        return {
            "action": self.action.key,
            "code": self.code,
            "sites": list(self.sites),
            "pressure": self.pressure,
            "lead": list(self.lead),
            "veto": list(self.veto),
        }

    def responses(self):
        # A lead is the signed number of instruction slots over the
        # control's minimum. It is not a time or GPU latency.
        return {
            "saving": min(self.sites),
            "pressure": self.pressure,
            "lead": min(self.lead),
            "eligible": int(not self.veto),
            "utility": self.utility,
        }


def affinity(p, q):
    """Bound similarity by source decisions, never an unseen register or time."""
    hops = (p.program.mask ^ q.program.mask).bit_count() + 2 * (
        p.program.segmented != q.program.segmented
    )
    return 0.25**hops * (1 if p.correction == q.correction else 0.5)


def predict(p, history):
    """Kernel regression over the analytical residual and three failure signals."""
    weights = [affinity(p, r.action) for r in history]
    mass = math.fsum(weights)

    def average(values, base):
        return (
            base + math.fsum(w * v for w, v in zip(weights, values, strict=True))
        ) / (1 + mass)

    saving = p.estimate + average(
        (min(r.sites) - r.action.estimate for r in history), 0
    )
    pressure = average((r.pressure for r in history), 0)
    lead = average((min(r.lead) for r in history), 0)
    probability = average((int(not r.veto) for r in history), 0.5)
    uncertainty = 1 / math.sqrt(1 + mass)
    return {
        "saving": saving,
        "lead": lead,
        "pressure": pressure,
        "probability": probability,
        "uncertainty": uncertainty,
        "utility": probability * max(0, saving),
    }


def loss(estimate, response):
    # All losses are bounded and evaluated *before* inserting the label.
    # Preserve the signed raw errors in the receipt as well.
    brier = (estimate["probability"] - response["eligible"]) ** 2
    raw = {
        k: estimate[k] - response[k] for k in ("pressure", "lead", "saving", "utility")
    }
    bounded = {
        k: min(1, (raw[k] / scale) ** 2)
        for k, scale in (("pressure", 4), ("lead", 24), ("saving", 16), ("utility", 32))
    }
    total = (
        0.40 * brier
        + 0.20 * bounded["utility"]
        + 0.20 * bounded["saving"]
        + 0.10 * (bounded["pressure"] + bounded["lead"])
    )
    require(math.isfinite(total) and 0 <= total <= 1.0000001)
    return {"loss": total, "brier": brier, "errors": raw}


class Learner:
    """Optional historical priors compete with a continuously updated cold start."""

    def __init__(self, paired, correction, training, *, discount=True):
        self.menu = choices(paired, correction)
        require(
            type(training) is tuple
            and type(discount) is bool
            and len(training) % 2 == 0
        )
        size = len(training) // 2
        require(size in PREFIX and all(type(x) is Label for x in training))
        self.known = {}
        self.history = {"cold": []}
        for pos, source in enumerate((paired, not paired)):
            group = training[pos * size : (pos + 1) * size]
            expected = tuple(
                Action(p, "legacy")
                for p in space.corpus().values()
                if p.paired == source and (p.segmented or p.mask)
            )[:size]
            require(tuple(r.action for r in group) == expected)
            if group:
                self.history[EXPERTS[pos + 1]] = list(group)
            for record in group:
                require(record.code not in self.known)
                self.known[record.code] = record
        self.training = sha(encode([x.record() for x in training]))
        self.cumulative = {k: 0.0 for k in self.history}
        self.discount = discount
        self.remaining = list(self.menu)
        self.observed = []
        self.pending = None
        self.purchases = []

    def weights(self):
        values = {
            k: (math.exp(-3.0 * v) if self.discount else 1.0)
            for k, v in self.cumulative.items()
        }
        normal = math.fsum(values.values())
        return {k: x / normal for k, x in values.items()}

    def _forecast(self, p, weights):
        views = {k: predict(p, h) for k, h in self.history.items()}
        mix = {
            k: math.fsum(weights[j] * v[k] for j, v in views.items())
            for k in views["cold"]
        }
        pressure = max(0, mix["pressure"])
        late = max(0, -mix["lead"])
        novelty = 1 / (1 + math.fsum(affinity(p, q) for q in self.purchases))
        explore = len(self.purchases) in (1, 3)
        score = (
            mix["utility"]
            - 1.5 * pressure
            - 0.2 * late
            + (4.0 if explore else 0.5) * mix["uncertainty"] * novelty
        )
        return {
            "experts": views,
            "weights": weights,
            "aggregate": mix,
            "score": score,
            "explore": explore,
        }

    def choose(self):
        require(self.pending is None and len(self.purchases) < HORIZON)
        weights = self.weights()
        estimates = {p: self._forecast(p, weights) for p in self.remaining}
        p = min(
            self.remaining, key=lambda q: (-estimates[q]["score"], -q.estimate, q.key)
        )
        self.pending = p, estimates[p]
        return p

    def observe(self, row):
        require(
            self.pending is not None
            and type(row) is Label
            and self.pending[0] == row.action
        )
        p, estimate = self.pending
        trained = row.code not in self.known
        if not trained:
            old = self.known[row.code]
            require(
                old.action.correction == p.correction
                and old.action.program.paired == p.program.paired
                and (old.sites, old.pressure, old.lead, old.veto)
                == (row.sites, row.pressure, row.lead, row.veto)
            )
        response = row.responses()
        errors = {k: loss(v, response) for k, v in estimate["experts"].items()}
        if trained:
            self.known[row.code] = row
            for key, err in errors.items():
                self.cumulative[key] += err["loss"]
                self.history[key].append(row)
        self.remaining.remove(p)
        self.purchases.append(p)
        self.observed.append(
            {
                "label": row.record(),
                "forecast": estimate,
                "response": response,
                "trained": trained,
                "errors": errors,
                "aggregate": loss(estimate["aggregate"], response),
                "next_weights": self.weights(),
            }
        )
        self.pending = None

    def checkpoint(self):
        require(self.pending is None)
        return {
            "schema": 1,
            "menu": [q.key for q in self.menu],
            "training": self.training,
            "discount": self.discount,
            "history": deepcopy(self.observed),
            "remaining": HORIZON - len(self.observed),
            "production": False,
            "grant": False,
            "device": False,
        }

    def seal(self, subject):
        """Subject is the caller's independent compiler and environment binding."""
        require(
            type(subject) is str
            and len(subject) == 64
            and set(subject) <= set("0123456789abcdef")
        )
        return encode({"scope": subject, "state": self.checkpoint()})

    @classmethod
    def restore(
        cls, paired, correction, training, body, *, subject, expected, discount=True
    ):
        """Reissue the exact historical choices. No deserialized fitted state."""
        require(
            type(body) is bytes
            and 0 < len(body) <= 512 * 1024
            and type(expected) is str
            and sha(body) == expected
        )
        model = cls(paired, correction, training, discount=discount)
        try:
            packet = json.loads(body)
            state = packet["state"]
            rows = state["history"]
            require(
                packet["scope"] == subject
                and state["training"] == model.training
                and type(rows) is list
                and len(rows) <= HORIZON
            )
            for record in rows:
                a = model.choose()
                label = record["label"]
                require(label["action"] == a.key)
                model.observe(
                    Label(
                        a,
                        label["code"],
                        tuple(label["sites"]),
                        label["pressure"],
                        tuple(label["lead"]),
                        tuple(label["veto"]),
                    )
                )
            require(model.seal(subject) == body)
        except (KeyError, TypeError, RecursionError, ValueError) as error:
            raise ValueError("unverified structural replay") from error
        return model
