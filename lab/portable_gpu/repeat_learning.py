"""Predict a second direct probe from six cold observations. Never start or skip a trial.

Each host has three investigations. Each compares the same six settings
forward and in reverse. Only relative costs within a pass cross hosts.
No target timing, host ID, HTTP outcome or confirmation enters the features.
"""
from __future__ import annotations

from statistics import fmean

import numpy as np

from ironmule import layout_policy, ttft_policy, wave_policy
from ironmule._experience_store import encode, sha

ACTIONS = tuple((stripe, packed) for stripe in (8, 16, 32) for packed in (0, 1))
METRICS = ("four_tail", "mixed_tail", "stagger_tail", "four_elapsed", "mixed_elapsed",
           "two_decode", "four_decode", "wide_decode")


def _require(ok):
    if not ok:
        raise ValueError("inconsistent mirrored CUDA probes")


def _cost(sample):
    mixed = sample["mixed"]
    extra = mixed["stagger"]
    # Fixed output counts within each wave. Keep measured elapsed times
    # separate from decode time per step. No 12-to-120 token projection.
    return [max(sample["p95"][2:4]),
            max(*sample["p95"][-2:], *(max(row) for row in mixed["first_ms"])),
            max(extra["first_ms"]), sum(sample["elapsed"][2:4]),
            sum(sample["elapsed"][-2:] + mixed["elapsed"]) + extra["elapsed"],
            fmean(sample["decode"][:2]), fmean(sample["decode"][2:4]), fmean(sample["decode"][4:8])]


def extract(screen, parent):
    """Use only the incumbent bracket and six uniform matched plan pairs."""
    _require(screen["protocol"] == layout_policy.PROTOCOL and screen["champion"] == sha(encode(parent))
             and screen["wave"]["load"] == wave_policy.LOAD and screen["wave"]["stagger"] == 7
             and encode(screen["baseline"]) == encode(ttft_policy.DEFAULT))
    plans = ttft_policy._load_design(screen)
    baseline = screen["baseline"]
    rows = screen["rows"][:14]
    _require(len(rows) == 14 and len(plans) == 6)
    passes = [{}, {}]
    for i, (row, plan) in enumerate(zip(rows, [baseline, *plans, *reversed(plans), baseline], strict=True)):
        _require(row.keys() == {"plan", "sample"} and encode(row["plan"]) == encode(plan))
        sample = row["sample"]
        ttft_policy.check_sample(sample, rows[0]["sample"])
        ttft_policy.check_dispatch(sample, plan)
        _require(sample["mixed"]["stagger"]["split"] == 7 and sample["mixed"]["split"] == [2, 10])
        layout_policy.execution(sample, plan, parent["binary"] if i in (0, 13) else screen["screen_binary"])
        if 0 < i < 13:
            action = (plan["stripe_map"][0], plan["packed"])
            _require(action in ACTIONS and plan["stripe_map"] == [action[0]] * 3)
            passes[int(i > 6)][action] = _cost(sample)
    _require(all(len(p) == 6 for p in passes))
    return [[[float(x) for x in p[a]] for a in ACTIONS] for p in passes]


def _relative(matrix):
    _require(type(matrix) is list and len(matrix) == len(ACTIONS)
             and all(type(row) is list and len(row) == len(METRICS)
                     and all(type(t) in (float, int) and 0 < t < 1e6 for t in row) for row in matrix))
    logs = np.log(np.array(matrix, dtype=float))
    return logs - logs.mean(axis=0)


def _fit(pairs):
    """Fit one slope and six action offsets per metric, regularized by one probe block."""
    first, reverse = (np.stack(group) for group in zip(*pairs, strict=True))
    offsets, slopes = [], []
    for k in range(len(METRICS)):
        x, y = first[:, :, k], reverse[:, :, k]
        scale = max(1e-8, float(np.sqrt(np.mean(x ** 2))))
        design = np.column_stack((np.tile(np.eye(len(ACTIONS)), (len(pairs), 1)), x.flatten() / scale))
        coefficients = np.linalg.solve(design.T @ design + np.eye(design.shape[1]), design.T @ y.flatten())
        offsets.append(coefficients[:-1].tolist())
        slopes.append(float(coefficients[-1] / scale))
    return {"offsets": offsets, "slopes": slopes, "blocks": len(pairs)}


def _predict(model, first):
    return np.array(model["offsets"]).T + first * np.array(model["slopes"])


def _risks(values):
    """Largest log cost gap to the best measured setting on any one metric."""
    return (values - values.min(axis=0)).max(axis=1)


def _choice(values):
    return int(np.argmin(_risks(values)))


def _assess(forecast, actual):
    # The repeat is only consulted after selection, never to change it.
    choice = _choice(forecast)
    risk = _risks(actual)
    return {"choice": list(ACTIONS[choice]), "best": list(ACTIONS[_choice(actual)]),
            "absolute_log_errors": np.abs(forecast - actual).mean(axis=0).tolist(),
            "excess_log_cost": float(risk[choice] - min(risk))}


def _summary(rows):
    errors = [fmean(group) for group in zip(*(row["absolute_log_errors"] for row in rows), strict=True)]
    return {"absolute_log_error": fmean(errors), "per_metric": dict(zip(METRICS, errors, strict=True)),
            "excess_log_cost": fmean(r["excess_log_cost"] for r in rows),
            "best_choices": sum(r["choice"] == r["best"] for r in rows)}


def _prepare(studies, seen):
    _require(type(studies) is list and studies)
    result = []
    for host in studies:
        _require(type(host) is list and len(host) == 3)
        blocks = []
        for pair in host:
            _require(type(pair) is list and len(pair) == 2)
            for matrix in pair:
                key = sha(encode(np.asarray(matrix, dtype=float).tolist()))
                _require(key not in seen)
                seen.add(key)
            blocks.append(tuple(map(_relative, pair)))
        result.append(blocks)
    return result


def compare(training, held_out):
    """Leave every test host out of all fits. Score each later confirmation once."""
    seen = set()
    prior = _prepare(training, seen)
    _require(len(prior) >= 2)
    models = {"first": _fit(prior[0]), "recent": _fit(prior[-1]),
              "pooled": _fit([block for study in prior for block in study])}
    later = _prepare(held_out, seen)
    results = {name: [] for name in ("repeat_first", "flat", *models)}
    for study in later:
        for first, reverse in study:
            forecasts = {"repeat_first": first, "flat": np.zeros_like(first)}
            forecasts.update({name: _predict(model, first) for name, model in models.items()})
            for name, prediction in forecasts.items():
                results[name].append(_assess(prediction, reverse))
    scores = {name: {"overall": _summary(rows), "blocks": rows,
                     "studies": [_summary(rows[i:i+3]) for i in range(0, len(rows), 3)]}
              for name, rows in results.items()}
    # Fail closed on any test host where extra training worsens a decision,
    # even if it helps predict individual cells on average.
    learned = scores["pooled"]
    blockers = [name for name, score in scores.items() if name != "pooled" and (
        learned["overall"]["absolute_log_error"] >= score["overall"]["absolute_log_error"]
        or learned["overall"]["excess_log_cost"] >= score["overall"]["excess_log_cost"]
        or any(a["excess_log_cost"] > b["excess_log_cost"]
               for a, b in zip(learned["studies"], score["studies"], strict=True)))]
    return {"training_studies": len(prior), "test_studies": len(later), "models": models, "scores": scores,
            "metrics": list(METRICS), "actions": list(map(list, ACTIONS)),
            "offline_comparison_blockers": blockers, "scope": "mirrored-direct-probes-only",
            "performance_evidence": False, "serving_authorized": False}
