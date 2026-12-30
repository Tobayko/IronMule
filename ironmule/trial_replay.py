"""Bounded evaluation of CPU experiment choices, without running a kernel.

Selectors see the public task descriptor and only responses they have
bought. Ranking the possible outcomes belongs to a later evaluation step.
No serving policy, model register or hardware command is available here.
"""

from __future__ import annotations

from dataclasses import asdict
from itertools import permutations
from statistics import mean

from ._experience_store import encode, sha
from .trial_evidence import Panel, Study
from .trial_history import Conditions, History, integer, require
from .trial_tree import Planner

METHODS = ("plan", "one", "fixed", "grid", "coordinate", "random")


def _selector(bank, task, attempts, method):
    return Planner(
        bank,
        task,
        hardware=bank.hardware,
        design=bank.design,
        attempts=attempts,
        allowance_ns=task.unit_ns * attempts,
        lookahead=method == "plan",
    )


def first_choices(bank: History, task: Conditions, attempts: int):
    """Seal both first proposals without receiving any validation response."""
    result = {}
    for method in ("plan", "one"):
        model = _selector(bank, task, attempts, method)
        result[method] = model.choose(
            remaining_ns=task.unit_ns * attempts, attempts_left=attempts
        )
    return result


def _reference(method, seen, available, anchor, order):
    if method == "fixed":
        return anchor
    if method == "random":
        return order[len(seen)]
    if method == "coordinate" and seen:
        best = max(seen, key=lambda k: (seen[k].success, seen[k].saving, -k))
        return min(available, key=lambda a: (((best - 1) ^ (a - 1)).bit_count(), a))
    return min(available)


def _path(method, bank, task, attempts, buy, anchor, order=()):
    cap = remaining = task.unit_ns * attempts
    choices, seen = [], {}
    first = None
    best = 0.0
    stop = "limit"
    model = (
        _selector(bank, task, attempts, method) if method in ("plan", "one") else None
    )
    for step in range(1 if method == "fixed" else attempts):
        available = set(bank.arms).difference(seen)
        if not remaining or not available:
            break
        forecast = None
        if model is not None:
            action = model.choose(remaining_ns=remaining, attempts_left=attempts - step)
            if action is None:
                stop = model.stop_reason
                break
            arm, forecast = action
        else:
            arm = _reference(method, seen, available, anchor, order)
        require(arm in available)
        obs = buy(arm, remaining)
        if model is not None:
            model.feedback(arm, obs)
        choice = {"arm": arm, "forecast": forecast, "remaining_ns": remaining}
        choices.append(choice)
        if obs is None:
            choice["timeout"] = True
            stop = "timeout"
            remaining = 0
            break
        require(obs.elapsed <= remaining)
        remaining -= obs.elapsed
        seen[arm] = obs
        choice["result"] = asdict(obs)
        if forecast is not None:
            choice["errors"] = {
                "saving": obs.saving - forecast["saving"],
                "worst": obs.worst - forecast["worst"],
                "brier": (float(obs.success) - forecast["probability"]) ** 2,
                "cost": obs.elapsed / task.unit_ns - forecast["expected_cost_fraction"],
                "gain": max(0.0, obs.reward - best) - forecast["expected_gain"],
            }
        best = max(best, obs.reward)
        if first is None and obs.success:
            first = [step + 1, cap - remaining]
    return {
        "choices": choices,
        "first": first,
        "spent_ns": cap - remaining,
        "cap_ns": cap,
        "reward": best,
        "stop": stop,
    }


def _statistics(paths):
    hits = [x["first"] for x in paths if x["first"] is not None]
    errors = [a["errors"] for x in paths for a in x["choices"] if "errors" in a]
    cost = sum(x["spent_ns"] for x in paths)
    return {
        "paths": len(paths),
        "hits": len(hits),
        "hit_rate": len(hits) / len(paths),
        "attempts": mean(len(x["choices"]) for x in paths),
        "timeouts": sum(x["stop"] == "timeout" for x in paths),
        "first_trials": mean(x[0] for x in hits) if hits else None,
        "first_ns": mean(x[1] for x in hits) if hits else None,
        "censored_ns": mean(
            x["first"][1] if x["first"] else x["cap_ns"] for x in paths
        ),
        "spent_ns": mean(x["spent_ns"] for x in paths),
        "total_per_hit_ns": cost / len(hits) if hits else None,
        "strict_regret": mean(x["regret"] for x in paths),
        "strict_reward": mean(x["reward"] for x in paths),
        "predictions": len(errors),
        "brier": mean(x["brier"] for x in errors) if errors else None,
        "mae": mean(abs(x["saving"]) for x in errors) if errors else None,
        "worst_mae": mean(abs(x["worst"]) for x in errors) if errors else None,
        "cost_mae": mean(abs(x["cost"]) for x in errors) if errors else None,
        "gain_mae": mean(abs(x["gain"]) for x in errors) if errors else None,
    }


def _task(bank, panel: Panel, attempts, frozen, anchor):
    # The replay evaluator owns the full panel. Keep every search local to
    # one policy and one task. Only a paid response can enter the selector.
    labels = tuple(v.label() for v in panel.responses)

    def pay(arm, remaining):
        obs = labels[arm - 1]
        return obs if obs.elapsed <= remaining else None

    paths = {}
    for method in METHODS:
        orders = permutations(bank.arms, attempts) if method == "random" else [()]
        paths[method] = [
            _path(method, bank, panel.task, attempts, pay, anchor, seq)
            for seq in orders
        ]
    for method, expected in frozen.items():
        choices = paths[method][0]["choices"]
        actual = (choices[0]["arm"], choices[0]["forecast"]) if choices else None
        require(encode(actual) == encode(expected))
    optimum = max(x.reward for x in labels)
    for group in paths.values():
        for path in group:
            path["regret"] = optimum - path["reward"]
    return paths


def replay(study: Study, *, count=None):
    """Evaluate an immutable forward prefix. No fitting on that prefix."""
    require(type(study) is Study)
    if count is None:
        count = len(study.validation)
    require(integer(count, 1, len(study.validation)))
    training = study.history()
    bank = History.restore(
        training.dump(),
        expected=sha(training.dump()),
        hardware=study.hardware,
        design=study.design,
    )
    cap = min(3, len(bank.arms))
    anchor = bank.anchor
    commitments = [first_choices(bank, x.task, cap) for x in study.validation]
    traces = []
    pooled = {k: [] for k in METHODS}
    for panel, initial in zip(
        study.validation[:count], commitments[:count], strict=True
    ):
        groups = _task(bank, panel, cap, initial, anchor)
        for k, paths in groups.items():
            pooled[k].extend(paths)
        traces.append(
            {
                "sample": panel.task.sample,
                "controls": panel.controls,
                "commitment": initial,
                "paths": {k: x[0] for k, x in groups.items() if k != "random"},
                "uniform": {
                    "metrics": _statistics(groups["random"]),
                    "digest": sha(encode(groups["random"])),
                },
            }
        )
    return {
        "measurement": False,
        "activation_allowed": False,
        "g2": False,
        "source": "offline_cpu_operator_replay",
        "programs": study.training[0].programs,
        "attempt_limit": cap,
        "fixed_arm": anchor,
        "training_tasks": len(study.training),
        "validation_tasks": len(study.validation),
        "completed": count,
        "complete": count == len(study.validation),
        "history_sha256": sha(bank.dump()),
        "first_choices_sha256": sha(encode(commitments)),
        "traces_sha256": sha(encode(traces)),
        "metrics": {k: _statistics(rows) for k, rows in pooled.items()},
    }, traces
