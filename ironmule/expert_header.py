"""Prediction of a controlled instruction-order intervention from its failures.

An advisory CPU policy for independent structural studies. Old decisions are
never reused. Register cost and each lead margin are predicted as responses
to a change in ordering. The aligned record carries no target observation.
"""

import math
from copy import deepcopy

from . import expert_race as original
from ._experience_store import encode, sha
from .expert_transfer import HORIZON, Label, choices, require

GROUPS = {
    "xs": "15be6a17fa6bfbc82054816a3db8368ad2fc111b61f91a8ed6012e0bf504d9ef",
    "xp": "aa24e47f7d3b13027fbf5a08d6659443bf1cc3bbafe2938dd37ef01eb2951bda",
    "ys": "76fc4ec99ad5978f8a5bd47dfdb4a4fccb29f3a34815bd1cf1dc60ed6edaf2c8",
    "yp": "987dfddea6de798723396266ac8d4f60af0e421f45bfb7b6c643973051f6d83c",
}
PREFIX = (0, 8, 16, 32)
FIXED = "fixed_failures"
ARMS = {f"order_{n}": n for n in PREFIX}


def check_prior(panel, training):
    require(
        type(panel) is str
        and panel in GROUPS
        and type(training) is tuple
        and len(training) == 32
    )
    menu = choices(panel[1] == "p", panel[0])
    require(
        all(
            type(r) is Label and r.action == a and r.veto
            for r, a in zip(training, menu, strict=True)
        )
    )
    require(sha(encode([x.record() for x in training])) == GROUPS[panel])


def fixed(training):
    def rank(r):
        # Only the position of header reads changes in the intervention.
        left = [k for k in r.veto if not k.startswith(("lead_", "late_"))]
        return (
            len(left),
            max(r.pressure, 0),
            -min(r.sites),
            r.pressure,
            -min(r.lead),
            r.action.key,
        )

    return min(training, key=rank).action


def sigmoid(q):
    return 1 / (1 + math.exp(-max(-24.0, min(24.0, q))))


def vector(row):
    return {
        "saving": min(row.sites),
        "pressure": row.pressure,
        **dict(zip(("single", "pair")[: len(row.lead)], row.lead, strict=True)),
    }


def before(a, known):
    if a not in known:
        return {
            "saving": a.estimate,
            "pressure": 0,
            "single": 0,
            **({"pair": 0} if a.program.paired else {}),
        }
    estimate = vector(known[a])
    # Hypothesis in issue slots, not a time. Approximate the read-only load
    # moving past the preparation and issue of four/five independent copies.
    estimate["single"] += 4 * 5
    if a.program.paired:
        estimate["pair"] += 4 * 4
    return estimate


def similar(a, b):
    # A shift in delivery changes register lifetime. Allow partial borrowing
    # across masks and prioritize the location of widened high values.
    p, q = a.program, b.program
    diff = p.mask ^ q.mask
    return (
        0.6 ** diff.bit_count()
        * 0.7 ** (diff & 10).bit_count()
        * (0.2 if p.segmented != q.segmented else 1.0)
    )


def forecast(a, known, history):
    center = before(a, known)
    weighted = [
        (similar(a, r.action), vector(r), before(r.action, known), r) for r in history
    ]
    mass = math.fsum(w for w, _, _, _ in weighted)
    discount = 1.5 if a in known else 1.0
    mean = {
        k: v
        + math.fsum(w * (x[k] - b[k]) for w, x, b, _ in weighted) / (discount + mass)
        for k, v in center.items()
    }
    risk = math.prod(
        sigmoid((mean[k] + 0.5) / 7.0) for k in ("single", "pair") if k in mean
    )
    risk *= sigmoid((0.5 - mean["pressure"]) / 1.15) * sigmoid(
        (mean["saving"] - 0.5) / 3.0
    )
    empirical = math.fsum(w * int(not r.veto) for w, _, _, r in weighted)
    probability = (3 * risk + empirical) / (3 + mass)
    return {
        **mean,
        "probability": probability,
        "utility": probability * max(0.0, mean["saving"]),
        "uncertainty": 1 / math.sqrt(1 + mass),
        "aligned": int(a in known),
    }


def errors(forecast, row):
    expected = vector(row)
    expected.update(utility=row.utility, probability=int(not row.veto))
    raw = {k: forecast[k] - v for k, v in expected.items()}
    dom = {"saving": 16, "pressure": 4, "single": 20, "pair": 20, "utility": 32}
    numeric = math.fsum(
        min(1, (raw[k] / scale) ** 2) for k, scale in dom.items() if k in raw
    ) / (len(raw) - 1)
    brier = raw["probability"] ** 2
    return {"raw": raw, "brier": brier, "loss": 0.6 * numeric + 0.4 * brier}


class Intervention:
    """Prequential experiment with independent calibrated prior and cold heads."""

    def __init__(self, paired, correction, training):
        require(type(training) is tuple and len(training) in PREFIX)
        self.menu = list(choices(paired, correction))
        self.known = {}
        self.codes = {}
        for i, row in enumerate(training):
            require(
                type(row) is Label
                and row.action == self.menu[i]
                and row.veto
                and row.code not in self.codes
            )
            self.known[row.action] = row
            self.codes[row.code] = row
        self.fit = []
        self.receipts = []
        self.pending = None
        self.losses = {"cold": 0.0}
        if training:
            self.losses["aligned"] = 0.0

    def predict(self, a):
        require(a in self.menu)
        heads = {
            k: forecast(a, self.known if k == "aligned" else {}, self.fit)
            for k in self.losses
        }
        mass = {
            k: math.exp(-4 * s) * (2.0 if k == "aligned" else 1.0)
            for k, s in self.losses.items()
        }
        weights = {k: v / math.fsum(mass.values()) for k, v in mass.items()}
        mix = {
            k: math.fsum(weights[j] * h[k] for j, h in heads.items())
            for k in heads["cold"]
        }
        bonus = 1.5 if len(self.receipts) in (1, 3) else 0.25
        # The cost per purchase is precommitted equal. Future clock samples,
        # admissions, vetoes and actual register allocations are unavailable.
        score = (
            mix["utility"]
            + bonus * mix["uncertainty"]
            - 0.35 * max(mix["pressure"], 0.0)
        )
        require(math.isfinite(score))
        return {"heads": heads, "weights": weights, "aggregate": mix, "score": score}

    def choose(self):
        require(self.pending is None and len(self.receipts) < HORIZON)
        predictions = {a: self.predict(a) for a in self.menu}
        action = min(
            self.menu, key=lambda a: (-predictions[a]["score"], -a.estimate, a.key)
        )
        packet = predictions[action]
        packet["commit"] = sha(encode([len(self.receipts), action.key, packet]))
        self.pending = action, packet
        return action, deepcopy(packet)

    def observe(self, row):
        require(
            self.pending is not None
            and type(row) is Label
            and row.action == self.pending[0]
        )
        decision = self.pending[1]
        duplicate = original.alias(self.codes, row)
        each = {k: errors(p, row) for k, p in decision["heads"].items()}
        if not duplicate:
            self.fit.append(row)
            for k, entry in each.items():
                self.losses[k] += entry["loss"]
        result = {
            "observed": row.record(),
            "prior": self.known[row.action].code if row.action in self.known else None,
            "trained": not duplicate,
            "forecast": decision,
            "errors": each,
            "ensemble": errors(decision["aggregate"], row),
            "cumulative": self.losses.copy(),
        }
        self.menu.remove(row.action)
        self.pending = None
        self.receipts.append(result)

    def checkpoint(self):
        require(self.pending is None)
        return {
            "schema": 1,
            "prior": sha(encode([r.record() for r in self.known.values()])),
            "remaining": HORIZON - len(self.receipts),
            "history": deepcopy(self.receipts),
            "device": False,
            "grant": False,
            "activation": False,
        }


def run(panel, name, training, purchase):
    require(name in ARMS or name == FIXED)
    check_prior(panel, training)
    if name == FIXED:
        a = fixed(training)
        r = purchase(a, sha(encode([name, panel, a.key])))
        require(type(r) is Label and r.action == a)
        return [r], None
    agent = Intervention(panel[1] == "p", panel[0], training[: ARMS[name]])
    rows = []
    for _ in range(HORIZON):
        a, before_query = agent.choose()
        r = purchase(a, before_query["commit"])
        agent.observe(r)
        rows.append(r)
    return rows, agent.checkpoint()
