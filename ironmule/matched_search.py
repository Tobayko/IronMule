"""Audit search decisions with two controls and shared preparation costs.

The policy can only choose indices. It never sees the cost, the result, or
an input derived from the compiled body of an unpurchased trial. The caller
must supply predeclared source features, verified receipts and independent
gate decisions. No claim of transfer outside this offline experiment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations, permutations

from . import trial_policy as model
from . import trial_transfer as prior
from ._experience_store import encode, sha

CAP = prior.CAP
SCALE = prior.COST_SCALE_NS


def _check(ok):
    if not ok:
        raise ValueError("invalid matched experiment, receipt or holdout")


@dataclass(frozen=True)
class Experiment:
    """Primary savings vs immediate and direct. Counts keep both controls.

    worker_ns in the primary trial excludes the shared preparation.
    Every auxiliary metric is (immediate, direct, treatment). The gate may
    impose additional independent checks but may never overlook a loss.
    """

    primary: prior.Case
    preparation: str
    prep_ns: int
    coordinates: tuple[int, ...]
    metrics: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        p = self.primary
        _check(type(p) is prior.Case and p.observed[0] == p.observed[1])
        _check(
            type(self.preparation) is str
            and self.preparation.isalnum()
            and 0 < len(self.preparation) <= 64
            and type(self.prep_ns) is int
            and 0 < self.prep_ns < SCALE - p.worker_ns
        )
        _check(
            type(self.coordinates) is tuple
            and 2 <= len(self.coordinates) <= 8
            and all(type(n) is int and 0 <= n < 32 for n in self.coordinates)
        )
        _check(type(self.metrics) is tuple and 0 < len(self.metrics) <= 16)
        for t in self.metrics:
            _check(
                type(t) is tuple
                and len(t) == 3
                and all(type(n) is int and 0 < n < 2**53 for n in t)
            )
            _check(not p.clear or t[2] <= min(t[:2]))
            _check(max(t[2] / a for a in t[:2]) <= 1e6)

    def label(self, cost, side=None):
        x = self.primary.trial()
        if side is None:
            return model.Trial(x.saving, x.worst, x.success, cost)
        a, b, v = self.metrics[side]
        y, z = (a - v) / a, (b - v) / b
        return model.Trial((y + z) * 0.5, min(y, z), False, cost)


def _cost(rows):
    prepared = {v.preparation: v.prep_ns for v in rows}
    return sum(v.primary.worker_ns for v in rows) + sum(prepared.values())


def _check_pairs(left, right):
    _check(
        type(left) is tuple
        and type(right) is tuple
        and len(left) == len(right)
        and len(left) in (4, 6, 8, 10, 12)
    )
    rows = left + right
    _check(all(type(e) is Experiment for e in rows))
    for f in (lambda v: v.primary.arm, lambda v: v.primary.program):
        _check(len({f(v) for v in rows}) == len(rows))
    for f in (
        lambda v: len(v.metrics),
        lambda v: len(v.primary.features),
        lambda v: len(v.coordinates),
    ):
        _check(len({f(v) for v in rows}) == 1)
    _check({e.preparation for e in left}.isdisjoint(e.preparation for e in right))
    for f in (lambda e: e.primary.variant, lambda e: e.coordinates):
        _check(
            len({f(v) for v in left}) == len(left)
            and all(f(a) == f(b) for a, b in zip(left, right, strict=True))
        )
    seen = {}
    relations = []
    for menu in (left, right):
        first = {}
        pattern = []
        for i, v in enumerate(menu):
            _check(seen.setdefault(v.preparation, v.prep_ns) == v.prep_ns)
            pattern.append(first.setdefault(v.preparation, i))
        relations.append(pattern)
    _check(relations[0] == relations[1])


def _observe(agent, v, paid, cost, side=None):
    v_cost = v.primary.worker_ns + (0 if v.preparation in paid else v.prep_ns)
    _check(cost == v_cost)
    agent.observe(v.primary.arm, v.primary.features, v.label(cost, side), SCALE)


def _fit(bank, menu):
    agents = [
        model.Policy(len(bank[0].primary.features))
        for _ in range(1 + len(bank[0].metrics))
    ]
    checkpoints = {}
    forecasts = {}
    paid = set()
    for i in range(len(bank) + 1):
        if i in (0, len(bank) // 2, len(bank)):
            checkpoints[i] = agents[0].branch()
            record = prior._predictions(agents[0], tuple(v.primary for v in menu), i)
            record["training_ns"] = _cost(bank[:i])
            record["auxiliary"] = []
            for j, agent in enumerate(agents[1:]):
                items = []
                for v in menu:
                    guess = agent.predict(v.primary.features)
                    expected = v.label(v.primary.worker_ns, j)
                    items.append(
                        {
                            "id": v.primary.arm,
                            "forecast": guess["saving"],
                            "worst_forecast": guess["worst"],
                            "observed": expected.saving,
                            "worst": expected.worst,
                        }
                    )
                record["auxiliary"].append(
                    {
                        "index": j,
                        "items": items,
                        "state": sha(encode(agent.state())),
                        "mae": math.fsum(
                            abs(m["forecast"] - m["observed"]) for m in items
                        )
                        / len(menu),
                        "worst_mae": math.fsum(
                            abs(m["worst_forecast"] - m["worst"]) for m in items
                        )
                        / len(menu),
                    }
                )
            forecasts[str(i)] = record
        if i < len(bank):
            v = bank[i]
            cost = _cost(bank[: i + 1]) - _cost(bank[:i])
            for j, agent in enumerate(agents):
                _observe(agent, v, paid, cost, None if not j else j - 1)
            paid.add(v.preparation)
    return checkpoints, forecasts


def _rank(obs, index):
    return obs.reward, obs.worst, obs.saving, -index


def _neighbor(coords, labels, available):
    if not labels:
        return available[0]
    best = max(labels, key=lambda i: _rank(labels[i], i))

    def key(i):
        d = tuple(abs(x - y) for x, y in zip(coords[i], coords[best], strict=True))
        return sum(x != 0 for x in d), d, i

    return min(available, key=key)


def _replay(menu, allowance, kind, *, order=(), agent=None):
    coords = [v.coordinates for v in menu]
    features = [v.primary.features for v in menu]
    available = list(range(len(menu)))
    history = []
    tried = {}
    paid = set()
    charges = []
    for step in range(1 if kind == "fixed" else CAP):
        if kind in ("fixed", "random"):
            i = order[step]
        elif kind == "grid":
            i = available[0]
        elif kind == "local":
            i = _neighbor(coords, tried, available)
        else:
            _check(kind == "learn" and agent is not None)
            i = max(
                available,
                key=lambda j: (
                    agent.predict(features[j], explore=not step)["score"],
                    -j,
                ),
            )
        _check(i in available)
        available.remove(i)
        v = menu[i]
        amount = v.primary.worker_ns + (0 if v.preparation in paid else v.prep_ns)
        charges.append(amount)
        history.append(v)
        _check(sum(charges) == _cost(history) <= allowance)
        item = tried[i] = v.label(amount)
        if agent is not None:
            _observe(agent, v, paid, amount)
        paid.add(v.preparation)
        if item.success:
            break
    return {
        "order": [v.primary.arm for v in history],
        "charged_ns": charges,
        "used_ns": sum(charges),
        "steps": len(tried),
        "rejected": len(tried) - int(item.success),
        "structural_hit": item.success,
        "reward": item.reward,
    }


def _fold(bank, menu, allowance):
    fits, forecasts = _fit(bank, menu)
    fixed = max(range(len(bank)), key=lambda i: _rank(bank[i].primary.trial(), i))
    target = max(v.primary.trial().reward for v in menu)
    runs = {
        "random": [
            _replay(menu, allowance, "random", order=t)
            for t in permutations(range(len(menu)), CAP)
        ],
        "fixed": [_replay(menu, allowance, "fixed", order=(fixed,))],
        "grid": [_replay(menu, allowance, "grid")],
        "local": [_replay(menu, allowance, "local")],
    }
    for k, i in zip(("cold", "partial", "full"), fits, strict=True):
        runs[k] = [_replay(menu, allowance, "learn", agent=fits[i].branch())]
    scores = {name: prior._summarize(rows, target) for name, rows in runs.items()}
    for name, rows in runs.items():
        scores[name]["only_charges_ns"] = (
            rows[0]["charged_ns"] if len(rows) == 1 else None
        )
        scores[name]["prior_ns"] = (
            _cost(bank)
            if name in ("fixed", "full")
            else (_cost(bank[: len(bank) // 2]) if name == "partial" else 0)
        )
    errors = [forecasts[str(i)]["mean_absolute_error"] for i in fits]
    reduced = errors[2] < min(errors[:2])
    gain = {
        k: prior._improved(scores["full"], v) for k, v in scores.items() if k != "full"
    }
    return {
        "training": [v.primary.arm for v in bank],
        "withheld": [v.primary.arm for v in menu],
        "forecasts": forecasts,
        "scores": scores,
        "available_structural_hits": sum(v.primary.clear for v in menu),
        "structural_ceiling_in_menu": target,
        "vs_full": gain,
        "lower_held_out_error": reduced,
        "advantage": bool(target > 0 and reduced and all(gain.values())),
    }


def compare(axes):
    """Cross-fit each matched split. One trial ledger, one search allowance."""
    _check(type(axes) is dict and 1 <= len(axes) <= 4)
    reference = None
    for name, split in axes.items():
        _check(
            type(name) is str
            and name.isidentifier()
            and len(name) <= 32
            and type(split) is tuple
            and len(split) == 2
        )
        _check_pairs(*split)
        canonical = {
            v.primary.arm: (
                v.primary.program,
                v.primary.baseline,
                v.primary.observed,
                v.primary.features,
                v.primary.clear,
                v.primary.worker_ns,
                v.metrics,
                v.preparation,
                v.prep_ns,
            )
            for side in split
            for v in side
        }
        if reference is None:
            reference = canonical
        _check(reference == canonical)
    first, second = next(iter(axes.values()))
    allowance = max(
        _cost(group)
        for split in axes.values()
        for menu in split
        for group in combinations(menu, CAP)
    )
    folds = {
        k: [_fold(x, y, allowance), _fold(y, x, allowance)]
        for k, (x, y) in axes.items()
    }
    hits = sum(v.primary.clear for v in first + second)
    return {
        "protocol": 1,
        "cap": CAP,
        "cost_scale_ns": SCALE,
        "budget_ns": allowance,
        "unique_worker_ns": _cost(first + second),
        "unique_preparations": len({v.preparation for v in first + second}),
        "axes": folds,
        "structural_hits": hits,
        "pause_without_hit": hits == 0,
        "within_panel_advantage": all(
            f["advantage"] for pair in folds.values() for f in pair
        ),
        "new_tasks": None,
        "new_hardware": None,
        "time_to_service_gain": None,
        "usd_per_qualified_gain": None,
        "service_labels": 0,
        "device_access": False,
        "policy_promoted": False,
        "g2": False,
    }
