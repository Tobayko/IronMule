"""Prospective learning curves on fully observed 2 x 2 x 2 CPU screens.

Each task starts from the same immutable prefix. Fit only to training
groups, forecast *all* arms before buying, and charge complete reference
pairs. The final comparison has no path to a serving or budget decision.
"""

from __future__ import annotations

from dataclasses import asdict
from statistics import mean

from . import trial_replay as replay
from ._experience_store import encode, sha
from .trial_coverage import Coverage
from .trial_evidence import Study
from .trial_history import Conditions, History, digest, require
from .trial_policy import Policy

SIZES = ("cold", "half_a", "half_b", "full")
ARMS = tuple(range(1, 9))
CAP = 3
METHODS = (*SIZES, "coverage", *replay.METHODS)


def _features(task, arm):
    """Reuse the eight orthogonal contrasts of both original studies."""
    require(type(task) is Conditions and len(task.load) == 4 and task.load[0] == 1)
    a, b, c = (1 if (arm - 1) & bit else -1 for bit in (4, 2, 1))
    return tuple(
        v * f for v in task.load for f in (1, a, b, c, a * b, b * c, a * c, a * b * c)
    )


def _identity(task, arm):
    return sha(encode([task.sample, arm]))


def _fit(bank):
    require(type(bank) is History and bank.arms == ARMS and len(bank.samples) <= 64)
    groups = sorted({x.group for x, _ in bank.samples})
    require(len(groups) >= 4)
    masks = ((), groups[::2], groups[1::2], groups)
    fits, training = {}, {}
    for size, keep in zip(SIZES, masks, strict=True):
        model = Policy(32)
        spent = rows = 0
        for task, labels in bank.samples:
            if task.group in keep:
                rows += 1
                for arm, trial in enumerate(labels, 1):
                    model.observe(
                        _identity(task, arm), _features(task, arm), trial, task.unit_ns
                    )
                    spent += trial.elapsed
        fits[size] = model
        training[size] = {
            "groups": list(keep),
            "tasks": rows,
            "trials": 8 * rows,
            "acquisition_ns": spent,
            "fit_sha256": sha(encode(model.state())),
        }
    return fits, training


def _coverage(bank, task):
    return Coverage(
        bank,
        task,
        hardware=bank.hardware,
        design=bank.design,
        attempts=CAP,
        allowance_ns=task.unit_ns * CAP,
    )


def _forecast(model, task, available):
    return {str(a): model.predict(_features(task, a)) for a in available}


def _best(predictions):
    return max(
        (int(a) for a in predictions), key=lambda a: (predictions[str(a)]["score"], -a)
    )


def freeze(bank, targets):
    """The interface admits target descriptors, never validation responses."""
    fits, training = _fit(bank)
    require(
        type(targets) is tuple
        and 2 <= len(targets) <= 64
        and all(type(t) is Conditions for t in targets)
    )
    require(
        len({t.sample for t in targets}) == len(targets)
        and len({t.group for t in targets}) >= 2
    )
    entries = []
    for target in targets:
        cap = target.unit_ns * CAP
        require(cap < 2**63)
        search = _coverage(bank, target)
        initial = search.choose(remaining_ns=cap, attempts_left=CAP)
        forecasts = {k: _forecast(v, target, ARMS) for k, v in fits.items()}
        entries.append(
            {
                "target": asdict(target),
                "cap": cap,
                "forecasts": forecasts,
                "first": {k: _best(v) for k, v in forecasts.items()},
                "coverage": initial,
                "paired": replay.first_choices(bank, target, CAP),
            }
        )
    return {
        "schema": 1,
        "hardware": bank.hardware,
        "design": bank.design,
        "history": sha(bank.dump()),
        "training": training,
        "fixed": bank.anchor,
        "validation": entries,
        "attempts": CAP,
        "activation_allowed": False,
        "g2": False,
    }


def _buy(model, task, pay):
    cap = remaining = task.unit_ns * CAP
    available = list(ARMS)
    first = None
    stop = "limit"
    choices = []
    best = 0.0
    is_cover = type(model) is Coverage
    for step in range(CAP):
        if not remaining:
            break
        if is_cover:
            pair = model.choose(remaining_ns=remaining, attempts_left=CAP - step)
            if pair is None:
                stop = model.stop_reason
                break
            arm, guess = pair
        else:
            predictions = _forecast(model, task, available)
            arm = _best(predictions)
            guess = predictions[str(arm)]
        require(arm in available)
        available.remove(arm)
        trial = pay(arm, remaining)
        if is_cover:
            model.feedback(arm, trial)
        item = {"arm": arm, "forecast": guess, "remaining_ns": remaining}
        choices.append(item)
        if trial is None:
            item["timeout"] = True
            stop = "timeout"
            remaining = 0
            break
        require(0 < trial.elapsed <= remaining)
        remaining -= trial.elapsed
        item["result"] = asdict(trial)
        predicted_gain = (
            guess["first_gain"]
            if is_cover
            else max(0.0, guess["saving"] - best) * guess["probability"]
        )
        item["errors"] = {
            "saving": trial.saving - guess["saving"],
            "worst": trial.worst - guess["worst"],
            "brier": (float(trial.success) - guess["probability"]) ** 2,
            "cost": trial.elapsed / task.unit_ns - guess["expected_cost_fraction"],
            "gain": max(0.0, trial.reward - best) - predicted_gain,
        }
        if not is_cover:
            model.observe(
                _identity(task, arm), _features(task, arm), trial, task.unit_ns
            )
        if trial.success and first is None:
            first = [step + 1, cap - remaining]
        best = max(best, trial.reward)
    return {
        "choices": choices,
        "first": first,
        "spent_ns": cap - remaining,
        "cap_ns": cap,
        "reward": best,
        "stop": stop,
    }


def _run(bank, fits, panel, committed):
    task = panel.task
    labels = tuple(v.label() for v in panel.responses)

    def pay(arm, remaining):
        label = labels[arm - 1]
        return label if label.elapsed <= remaining else None

    result = replay._task(bank, panel, CAP, committed["paired"], bank.anchor)
    optimum = max(x.reward for x in labels)
    for name in (*SIZES, "coverage"):
        if name == "coverage":
            model = _coverage(bank, task)
            expected = committed["coverage"]
        else:
            model = fits[name].branch()
            a = committed["first"][name]
            expected = (a, committed["forecasts"][name][str(a)])
        path = _buy(model, task, pay)
        acts = path["choices"]
        actual = (acts[0]["arm"], acts[0]["forecast"]) if acts else None
        require(encode(actual) == encode(expected))
        path["regret"] = optimum - path["reward"]
        result[name] = [path]
    require(len(result["random"]) == 336)
    for paths in result.values():
        for path in paths:
            actions = path["choices"]
            require(
                len(actions) == len({x["arm"] for x in actions}) <= CAP
                and 0 <= path["spent_ns"] <= path["cap_ns"] == committed["cap"]
                and path["regret"] >= 0
            )
    return result


def _panel_errors(plan, validation):
    """Use all programs. Conditioning on purchases would hide missed winners."""
    scores = {}
    for name in SIZES:
        rows = []
        for row, panel in zip(plan["validation"], validation, strict=True):
            for a, x in enumerate(panel.responses, 1):
                label = x.label()
                guess = row["forecasts"][name][str(a)]
                rows.append(
                    {
                        "brier": (float(label.success) - guess["probability"]) ** 2,
                        "mae": abs(label.saving - guess["saving"]),
                        "worst_mae": abs(label.worst - guess["worst"]),
                        "cost_mae": abs(
                            label.elapsed / panel.task.unit_ns
                            - guess["expected_cost_fraction"]
                        ),
                    }
                )
        scores[name] = {
            "n": len(rows),
            **{k: mean(r[k] for r in rows) for k in rows[0]},
        }
    return scores


def _contrast(by_task):
    result = {}
    for method in METHODS:
        rows = [r[method] for r in by_task]
        result[method] = {
            k: mean(x[k] for x in rows)
            for k in ("strict_regret", "hit_rate", "censored_ns")
        }
    full = result["full"]
    return {
        k: {
            "regret_reduction": v["strict_regret"] - full["strict_regret"],
            "hit_rate_change": full["hit_rate"] - v["hit_rate"],
            "time_saved_ns": v["censored_ns"] - full["censored_ns"],
            "ahead": full["strict_regret"] < v["strict_regret"]
            and full["hit_rate"] >= v["hit_rate"]
            and full["censored_ns"] <= v["censored_ns"],
        }
        for k, v in result.items()
        if k != "full"
    }


def evaluate(study, plan, expected):
    """Rebuild the complete pre-purchase plan, even when resuming from JSON."""
    require(
        type(study) is Study
        and type(plan) is dict
        and digest(expected)
        and sha(encode(plan)) == expected
    )
    bank = study.history()
    targets = tuple(p.task for p in study.validation)
    require(encode(plan) == encode(freeze(bank, targets)))
    fits, _ = _fit(bank)
    paths = {k: [] for k in METHODS}
    traces = []
    by_task = []
    for panel, item in zip(study.validation, plan["validation"], strict=True):
        result = _run(bank, fits, panel, item)
        metrics = {k: replay._statistics(rows) for k, rows in result.items()}
        for k, rows in result.items():
            paths[k].extend(rows)
        by_task.append(metrics)
        traces.append(
            {
                "sample": panel.task.sample,
                "group": panel.task.group,
                "paths": {k: rows[0] for k, rows in result.items() if k != "random"},
                "random": metrics["random"],
                "random_sha256": sha(encode(result["random"])),
            }
        )
    metrics = {k: replay._statistics(v) for k, v in paths.items()}
    for k, m in metrics.items():
        key = (
            k
            if k in SIZES
            else "cold"
            if k in ("coordinate", "grid", "random")
            else "full"
        )
        prior = plan["training"][key]["acquisition_ns"]
        tasks = len(targets)
        expected_hits = tasks * m["hit_rate"]
        total = prior + tasks * m["spent_ns"]
        m.update(
            history_ns=prior,
            history_plus_search_ns=total,
            with_history_per_hit_ns=total / expected_hits if expected_hits else None,
        )
    folds = {
        g: _contrast([v for t, v in zip(targets, by_task, strict=True) if t.group != g])
        for g in sorted({t.group for t in targets})
    }
    pooled = _contrast(by_task)
    supported = {
        k: all(test[k]["ahead"] for test in (pooled, *folds.values())) for k in pooled
    }
    scores = _panel_errors(plan, study.validation)
    calibration = all(
        scores["full"]["brier"] < scores[k]["brier"]
        and scores["full"]["mae"] <= scores[k]["mae"]
        for k in SIZES[:-1]
    )
    passed = calibration and all(supported.values())
    return {
        "measurement": False,
        "activation_allowed": False,
        "g2": False,
        "hardware_transfer": False,
        "usd": 0,
        "source": "cpu_history_ablation",
        "attempt_limit": CAP,
        "training": plan["training"],
        "validation_tasks": len(targets),
        "validation_groups": len(folds),
        "fixed_arm": plan["fixed"],
        "metrics": metrics,
        "initial_forecast": scores,
        "initial_better": calibration,
        "comparison": pooled,
        "without_group": folds,
        "consistent_advantage": supported,
        "history_helped": passed,
        "decision": "require_independent_replication" if passed else "pause",
        "plan_sha256": expected,
        "traces_sha256": sha(encode(traces)),
    }, traces
