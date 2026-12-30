"""Replay a finite experiment search when programming interventions have matched peers.

All times are charged worker time, not measured serving latency. These
short-lived ridge models see counts instead of durations as their first
two labels. Never load these states into a serving model or Watcher.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations

from . import trial_policy as model
from ._experience_store import encode, sha

CAP = 3
SIZES = (0, 4, 8)
# The maximum individual receipt is fixed by the child supervisor.
# Never scale model features by an observed cost on the held-out side.
COST_SCALE_NS = 21 * 121_000_000_000


def _check(ok):
    if not ok:
        raise ValueError("unmatched or incomplete compiler experiment")


@dataclass(frozen=True)
class Case:
    arm: str
    program: str
    variant: tuple[int, int]
    features: tuple[int, ...]
    baseline: tuple[int, int]
    observed: tuple[int, int]
    clear: bool
    worker_ns: int

    def __post_init__(self):
        _check(type(self.arm) is str and 0 < len(self.arm) <= 64 and self.arm.isalnum())
        _check(
            type(self.program) is str
            and len(self.program) == 64
            and all(c in "0123456789abcdef" for c in self.program)
        )
        _check(
            type(self.worker_ns) is int
            and 0 < self.worker_ns < COST_SCALE_NS
            and type(self.clear) is bool
        )
        for t in (self.observed, self.baseline):
            _check(
                type(t) is tuple
                and len(t) == 2
                and all(type(n) is int and 0 < n < 2**53 for n in t)
            )
        _check(
            type(self.variant) is tuple
            and len(self.variant) == 2
            and all(type(n) is int and 0 <= n < 32 for n in self.variant)
        )
        _check(
            type(self.features) is tuple
            and 1 < len(self.features) <= 64
            and self.features[0] == 1
            and all(type(x) is int and -1 <= x <= 1 for x in self.features)
        )
        _check(
            not self.clear
            or all(x < y for x, y in zip(self.observed, self.baseline, strict=True))
        )

    def trial(self):
        rewards = [
            (a - b) / a for a, b in zip(self.baseline, self.observed, strict=True)
        ]
        return model.Trial(
            math.fsum(rewards) / 2, min(rewards), self.clear, self.worker_ns
        )


def _learn(bank):
    agent = model.Policy(len(bank[0].features))
    output = {}
    for i, case in enumerate(bank):
        if i in SIZES:
            output[i] = agent.branch()
        agent.observe(case.arm, case.features, case.trial(), COST_SCALE_NS)
    output[len(bank)] = agent
    return output


def _predictions(agent, menu, ordinal):
    state = agent.state()
    _check(
        len(state["samples"]) == ordinal
        and not set(state["samples"]) & {case.arm for case in menu}
    )
    items = []
    for case in menu:
        pred = agent.predict(case.features, explore=True)
        measured = case.trial()
        items.append(
            {
                "id": case.arm,
                "forecast": pred,
                "observed_fraction": measured.saving,
                "observed_worst": measured.worst,
                "structural_hit": case.clear,
                "error": abs(pred["saving"] - measured.saving),
                "squared_probability_error": (pred["probability"] - int(case.clear))
                ** 2,
            }
        )
    return {
        "model": sha(encode(state)),
        "labels": ordinal,
        "mean_absolute_error": math.fsum(t["error"] for t in items) / len(items),
        "brier": math.fsum(t["squared_probability_error"] for t in items) / len(items),
        "items": items,
    }


def _local(order, labels, variants, untried):
    if not order:
        return untried[0]
    best = max(order, key=lambda i: (labels[i].worst, labels[i].saving, -i))
    a, b = variants[best]

    def distance(i):
        x, y = variants[i]
        return (int(x != a) + int(y != b), abs(y - b), abs(x - a), i)

    return min(untried, key=distance)


def _pick(kind, fixed, agent, metadata, untried, path, labels, random):
    if kind == "random":
        return random[len(path)]
    if kind == "grid":
        return untried[0]
    if kind == "local":
        return _local(path, labels, [t[0] for t in metadata], untried)
    if kind == "fixed":
        return fixed

    def score(i):
        return agent.predict(metadata[i][1], explore=not path)["score"], -i

    return max(untried, key=score)


def _loop(menu, allowance, kind, *, fixed=None, agent=None, random=()):
    metadata = [(c.variant, c.features) for c in menu]
    charged = 0
    labels = {}
    path = []
    available = list(range(len(menu)))
    reward = 0.0
    hit = False
    for _ in range(1 if kind == "fixed" else CAP):
        i = _pick(kind, fixed, agent, metadata, available, path, labels, random)
        _check(i in available)
        path.append(i)
        available.remove(i)
        # No cost or outcome is exposed until the choice is final.
        case = menu[i]
        item = case.trial()
        charged += item.elapsed
        _check(charged <= allowance)
        labels[i] = item
        if agent is not None:
            agent.observe(case.arm, case.features, item, COST_SCALE_NS)
        if item.success:
            reward = item.reward
            hit = True
            break
    return {
        "order": [menu[i].arm for i in path],
        "used_ns": charged,
        "steps": len(path),
        "rejected": len(path) - int(hit),
        "structural_hit": hit,
        "reward": reward,
    }


def _summarize(replays, target):
    n = len(replays)
    hits = [row for row in replays if row["structural_hit"]]
    cost = sum(row["used_ns"] for row in replays)
    return {
        "traces": n,
        "hit_fraction": len(hits) / n,
        "attempts": sum(row["steps"] for row in replays) / n,
        "unsuccessful_attempts": sum(row["rejected"] for row in replays) / n,
        "charged_ns": cost / n,
        "first_hit_ns_given_hit": sum(row["used_ns"] for row in hits) / len(hits)
        if hits
        else None,
        "worker_ns_per_hit": cost / len(hits) if hits else None,
        "regret": math.fsum(target - t["reward"] for t in replays) / n,
        "trace_digest": sha(encode(replays)),
        "only_order": replays[0]["order"] if n == 1 else None,
    }


def _improved(x, y):
    win = (
        x["hit_fraction"] - y["hit_fraction"],
        y["charged_ns"] - x["charged_ns"],
        y["regret"] - x["regret"],
    )
    return min(win) >= 0 and max(win) > 0


def _side(bank, menu, allowance):
    fits = _learn(bank)
    before = {str(n): _predictions(fits[n], menu, n) for n in SIZES}
    top = max(case.trial().reward for case in menu)
    fixed = max(
        range(len(bank)),
        key=lambda i: (
            bank[i].trial().reward,
            bank[i].trial().worst,
            bank[i].trial().saving,
            -i,
        ),
    )
    trials = {
        "random": [
            _loop(menu, allowance, "random", random=seq)
            for seq in permutations(range(len(menu)), CAP)
        ]
    }
    for nm in ("grid", "fixed", "local"):
        trials[nm] = [_loop(menu, allowance, nm, fixed=fixed)]
    for nm, n in zip(("cold", "partial", "full"), SIZES, strict=True):
        trials[nm] = [_loop(menu, allowance, nm, agent=fits[n].branch())]
    scores = {name: _summarize(rows, top) for name, rows in trials.items()}
    prediction = before["8"]["mean_absolute_error"] < min(
        before[str(n)]["mean_absolute_error"] for n in (0, 4)
    )
    better = {k: _improved(scores["full"], v) for k, v in scores.items() if k != "full"}
    return {
        "withheld": [c.arm for c in menu],
        "training": [c.arm for c in bank],
        "available_structural_hits": sum(t.clear for t in menu),
        "structural_ceiling_in_menu": top,
        "scores": scores,
        "forecasts": before,
        "vs_full": better,
        "lower_held_out_error": prediction,
        "advantage": bool(top > 0 and prediction and all(better.values())),
    }


def compare(first, second):
    """Both menus have the same treatment coordinates and disjoint bodies."""
    _check(
        type(first) is tuple
        and type(second) is tuple
        and len(first) == len(second) == 8
    )
    rows = first + second
    _check(
        all(type(c) is Case for c in rows)
        and len({len(c.features) for c in rows}) == 1
        and len({c.arm for c in rows}) == len({c.program for c in rows}) == 16
    )
    _check(
        len({c.variant for c in first}) == 8
        and all(a.variant == b.variant for a, b in zip(first, second, strict=True))
    )
    allowance = sum(sorted((c.worker_ns for c in rows), reverse=True)[:CAP])
    folds = [_side(first, second, allowance), _side(second, first, allowance)]
    return {
        "source": "isolated_issue_counts",
        "budget_ns": allowance,
        "cost_scale_ns": COST_SCALE_NS,
        "distinct_experiments": CAP,
        "folds": folds,
        "within_compiler_advantage": all(v["advantage"] for v in folds),
        "new_tasks": None,
        "new_hardware": None,
        "time_to_service_gain": None,
        "usd_per_qualified_gain": None,
        "g2": False,
        "policy_promoted": False,
        "service_labels": 0,
        "device_access": False,
    }
