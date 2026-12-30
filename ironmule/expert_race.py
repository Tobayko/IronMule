"""Source-only purchase policies and a finite offline transfer comparison.

Each episode gets only the prior and a per-action purchase interface. There
is no callback in any learner or any route back from scoring to acquisition.
The old policy uses its original features and loss on the expanded menu.
"""

import math
import random

from . import trial_policy
from . import warp_replay as old
from ._experience_store import encode, sha
from .expert_transfer import HORIZON, PREFIX, Label, Learner, choices, require

PRIOR = "e167d158087258cf0297b80971f0354a4265cb988f8f1c5537c8feead5e24595"
PANELS = tuple(k + dispatch for k in ("x", "y") for dispatch in ("s", "p"))
DREAM = {"cold": 0, "static_31": 31, **{f"discount_{n}": n for n in PREFIX if n}}
OTHERS = ("grid", "fixed", "local", "width", "old_31")
ORDERS = tuple(f"random_{i}" for i in range(old.RANDOM))
POLICIES = (*DREAM, *OTHERS, *ORDERS)
BUDGETS = old.SLOTS


def validate(training):
    require(
        type(training) is tuple
        and len(training) == 62
        and all(type(r) is Label for r in training)
    )
    require(sha(encode([x.record() for x in training])) == PRIOR)


def prefix(training, paired, n):
    require(type(n) is int and n in PREFIX and type(paired) is bool)
    same, other = (
        (training[31:], training[:31]) if paired else (training[:31], training[31:])
    )
    return same[:n] + other[:n]


def alias(known, label):
    if label.code not in known:
        known[label.code] = label
        return False
    r = known[label.code]
    require(
        (
            r.action.correction,
            r.action.program.paired,
            r.sites,
            r.pressure,
            r.lead,
            r.veto,
        )
        == (
            label.action.correction,
            label.action.program.paired,
            label.sites,
            label.pressure,
            label.lead,
            label.veto,
        )
    )
    return True


class Previous:
    """V497 ridge policy with both zero-mask actions and a new site reference."""

    def __init__(self, opposite):
        self.model = trial_policy.Policy(len(old.features(opposite[0].action.program)))
        self.known = {}
        self.observed = []
        for r in opposite:
            self._fit(r)

    def _fit(self, row):
        if alias(self.known, row):
            return False
        p = row.action.program
        base = ((708, 722) if row.action.correction == "legacy" else (696, 706))[
            : 1 + int(p.paired)
        ]
        reward = sum(row.sites) / sum(base)
        worst = min(d / b for d, b in zip(row.sites, base, strict=True))
        self.model.observe(
            row.code,
            old.features(p),
            trial_policy.Trial(reward, min(reward, worst), not row.veto, 1),
            HORIZON,
        )
        return True

    def choose(self, remaining):
        estimates = {
            a: self.model.predict(
                old.features(a.program), explore=len(self.observed) in (1, 3)
            )
            for a in remaining
        }
        p = min(
            remaining,
            key=lambda a: (
                -estimates[a]["score"],
                a.program.forecast()["estimated_issue_change"],
                not a.program.segmented,
                a.key,
            ),
        )
        return p, estimates[p]

    def observe(self, row, forecast):
        reward = sum(row.sites) / (1402 if row.action.program.paired else 696)
        self.observed.append(
            {
                "action": row.action.key,
                "trained": self._fit(row),
                "forecast": forecast,
                "reward": reward,
                "error": reward - forecast["saving"],
                "brier": (int(not row.veto) - forecast["probability"]) ** 2,
            }
        )


def coordinate(remaining, attempts):
    if not attempts:
        return next(a for a in remaining if a.coordinates() == 15)
    for result in sorted(attempts, key=lambda x: x.rank):
        changed = [
            a
            for a in remaining
            if (result.action.coordinates() ^ a.coordinates()).bit_count() == 1
        ]
        if changed:
            return min(changed, key=lambda a: a.coordinates())
    return remaining[0]


def learner(training, paired, correction, name):
    return Learner(
        paired,
        correction,
        prefix(training, paired, DREAM[name]),
        discount=name != "static_31",
    )


def episode(training, paired, correction, name, purchase):
    """Offer the prediction to the caller before receiving each label."""
    require(name in POLICIES)
    available = list(choices(paired, correction))
    same = prefix(training, paired, 31)
    attempts = []
    known = {q.code: q for q in training}
    steps = []
    horizon = HORIZON
    policy = learner(training, paired, correction, name) if name in DREAM else None
    prior = Previous(same[31:]) if name == "old_31" else None
    if name == "fixed":
        original = min(same[:31], key=lambda q: q.rank).action.program
        available = [q for q in available if q.program == original]
        horizon = 1
    elif name == "width":
        available.sort(key=lambda q: (-q.estimate, q.key))
    elif name in ORDERS:
        random.Random(int(name.split("_")[1])).shuffle(available)
    for _ in range(horizon):
        if policy:
            action = policy.choose()
            forecast = policy.pending[1]
        elif prior:
            action, forecast = prior.choose(available)
        else:
            action = (
                coordinate(available, attempts) if name == "local" else available[0]
            )
            forecast = None
        require(action in available)
        available.remove(action)
        ticket = sha(encode([name, len(attempts), action.key, forecast]))
        row = purchase(action, ticket)
        require(type(row) is Label and row.action == action)
        steps.append(
            {"ticket": ticket, "action": action.key, "alias": alias(known, row)}
        )
        if policy:
            policy.observe(row)
        if prior:
            prior.observe(row, forecast)
        attempts.append(row)
    trace = (
        policy.checkpoint()
        if policy
        else {"history": prior.observed}
        if prior
        else None
    )
    return steps, attempts, trace


def score(rows, oracle, slot_ns):
    require(type(oracle) is int and type(slot_ns) is int and 0 < slot_ns < 2**60)
    require(0 < len(rows) <= HORIZON and len({r.action for r in rows}) == len(rows))
    running = 0
    first = None
    curve = []
    for i in range(HORIZON):
        if i < len(rows):
            running = max(running, rows[i].utility)
            if running and first is None:
                first = i + 1
        require(0 <= running <= oracle)
        curve.append(running)
    return {
        "curve": curve,
        "area": sum(curve),
        "first": first,
        "reserved_to_first_ns": None if first is None else first * slot_ns,
        "reserved_ns": len(rows) * slot_ns,
        "unused_slots": HORIZON - len(rows),
        "best": {str(k): curve[k - 1] for k in BUDGETS},
        "regret": {str(k): oracle - curve[k - 1] for k in BUDGETS},
    }


def evaluate(training, paired, correction, responses, slot_ns):
    """Complete an episode before making any use of an unpurchased score."""
    validate(training)
    menu = choices(paired, correction)
    require(type(responses) is tuple and len(menu) == len(responses) == 32)
    archive = {}
    known = {x.code: x for x in training}
    for action, r in zip(menu, responses, strict=True):
        require(type(r) is Label and r.action == action)
        alias(known, r)
        archive[action] = r
    bought = {}
    for name in POLICIES:
        bought[name] = episode(
            training, paired, correction, name, lambda p, ticket: archive[p]
        )
    oracle = max(q.utility for q in responses)
    results = {}
    runs = {}
    for name, (steps, rows, trace) in bought.items():
        results[name] = score(rows, oracle, slot_ns)
        runs[name] = {"purchases": steps, "trace": trace}
    return {
        "oracle": oracle,
        "eligible": sum(not r.veto for r in responses),
        "panel": correction + ("p" if paired else "s"),
        "policies": results,
        "slot_ns": slot_ns,
        "n": len(archive),
        "unique": len({v.code for v in responses}),
    }, runs


def summarize(panels):
    require(
        set(panels) == set(PANELS)
        and all(
            v["panel"] == p and set(v["policies"]) == set(POLICIES) and v["n"] == 32
            for p, v in panels.items()
        )
    )
    require(len({v["slot_ns"] for v in panels.values()}) == 1)

    def mean(xs):
        a = list(xs)
        return math.fsum(a) / len(a)

    totals = {}
    for name in (*DREAM, *OTHERS, "random"):
        names = ORDERS if name == "random" else (name,)
        by = {}
        for panel, item in panels.items():
            f = [item["policies"][m] for m in names]
            hits = [t for t in f if t["first"]]
            by[panel] = {
                "area": mean(t["area"] for t in f),
                "hits": len(hits),
                "runs": len(f),
                "mean_first_if_hit": mean(t["first"] for t in hits) if hits else None,
                "best": {str(k): mean(t["best"][str(k)] for t in f) for k in BUDGETS},
                "regret": {
                    str(k): mean(t["regret"][str(k)] for t in f) for k in BUDGETS
                },
            }
        totals[name] = {"area": math.fsum(t["area"] for t in by.values()), "panels": by}
    policy = totals["discount_31"]
    wins = {
        k: policy["area"] > row["area"]
        and all(
            policy["panels"][p]["best"]["8"] >= row["panels"][p]["best"]["8"]
            for p in PANELS
        )
        for k, row in totals.items()
        if k != "discount_31"
    }
    return {
        "policies": totals,
        "strictly_ahead": wins,
        "further_study": all(wins.values()),
        "device": False,
        "service": False,
        "activation": False,
        "grant": False,
        "qualified_gain": None,
    }
