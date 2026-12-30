"""Training-only, nested device holdouts for a direct-risk ranking challenger.

The search, the execution budget and the independent HTTP decision stay fixed.
Only the final choice among the same four observed settings is eligible to change.
"""

from __future__ import annotations

from statistics import fmean

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_learning as learn

TRAINING = "d7e7793f394022cf1e6b0ce01082173d14aa765987db33b0280d5fd4bbc52c00"
VERSION = "dream-rank-v1"
BUDGET = 4
DENY = {**learn.DENY, "launch_authorized": False, "performance_evidence": False}


def _ridge(training):
    """Regress worst-axis log regret relative to action zero.

    Full reverse frontiers supply training labels only. Per-action offsets
    capture systematic differences. The shared slope fits how each of the
    eight first-sweep costs predicts risk. Each card contributes unit mass
    to the loss, with one unit of ridge regularization on all coefficients.
    """
    x, y = [], []
    for host in training:
        for first, reverse in host:
            values = learn._values(dict(enumerate(first)))
            x.extend(values[i] for i in learn.ALL[1:])
            risk = learn._risk(learn._logs(reverse))
            y.extend(risk[1:] - risk[0])
    x = np.asarray(x)
    scale = np.maximum(np.sqrt((x**2).mean(axis=0)), 1e-8)
    offsets = np.tile(np.eye(len(learn.ALL) - 1), (len(training) * 3, 1))
    design = np.column_stack((offsets, x / scale))
    regularizer = np.eye(design.shape[1]) * (len(y) / len(training))
    coef = np.linalg.solve(design.T @ design + regularizer, design.T @ y)
    return {
        "offsets": [0.0, *coef[: offsets.shape[1]].tolist()],
        "slopes": (coef[offsets.shape[1] :] / scale).tolist(),
        "training_sha256": sha(encode(training)),
    }


def _rank(ridge, opened):
    values = learn._values(opened)
    scores = {
        i: ridge["offsets"][i] + row @ ridge["slopes"] for i, row in values.items()
    }
    return min(scores, key=lambda i: (scores[i], i))


def _commit(incumbent, ridge, first):
    opened = {}
    while len(opened) < BUDGET:
        i = learn.next_test(incumbent, opened)
        learn.require(i in learn.ALL and i not in opened, "invalid search path")
        opened[i] = first[i]
    return {
        "order": list(opened),
        "incumbent": learn.forecast(incumbent, opened)["choice"],
        "challenger": _rank(ridge, opened),
    }


def _fold(training, held):
    """Refit both models from scratch, including priors and scaling."""
    incumbent = learn.fit(training)
    ridge = _ridge(training)
    learn.require(
        incumbent["training_sha256"] == ridge["training_sha256"], "different training"
    )
    plans = [_commit(incumbent, ridge, first) for first, _ in held]
    targets = [learn._logs(reverse) for _, reverse in held]
    risks = [learn._risk(y) for y in targets]

    def score(name):
        choices = [p[name] for p in plans]
        return {
            "mean_excess": fmean(
                float(r[i] - min(r)) for r, i in zip(risks, choices, strict=True)
            ),
            "above_anchor": sum(
                int(max(y[i]) > 0) for y, i in zip(targets, choices, strict=True)
            ),
        }

    return {
        "training_sha256": ridge["training_sha256"],
        "plans": plans,
        "incumbent": score("incumbent"),
        "challenger": score("challenger"),
    }


def _gate(folds, method):
    improved = 0
    for fold in folds:
        old, new = fold["incumbent"], fold[method]
        delta = old["mean_excess"] - new["mean_excess"]
        if delta < 0 or new["above_anchor"] > old["above_anchor"]:
            return False
        improved += int(delta > learn.EPS)
    return improved >= 2


def _leave_one_out(rows):
    for i, held in enumerate(rows):
        yield rows[:i] + rows[i + 1 :], held


def _fit(training):
    learn.require(
        type(training) is list and len(training) >= 4, "insufficient ranking hosts"
    )
    learn.mirror._prepare(training, set())
    folds = []
    for pool, held in _leave_one_out(training):
        inner = [_fold(train, valid) for train, valid in _leave_one_out(pool)]
        selected = "challenger" if _gate(inner, "challenger") else "incumbent"
        # The outer card was absent from every inner fit and choice.
        outer = _fold(pool, held)
        folds.append(
            {
                **outer,
                "inner": inner,
                "inner_choice": selected,
                "selected": outer[selected],
            }
        )
    refit = _gate(folds, "challenger")
    audit = _gate(folds, "selected")
    report = {
        "version": VERSION,
        "training_sha256": sha(encode(training)),
        "training_devices": len(training),
        "eligible_openings": BUDGET,
        "outer_folds": folds,
        "refit_gate": refit,
        "nested_gate": audit,
        "choice": "challenger" if refit and audit else "incumbent",
        **DENY,
    }
    model = {
        "incumbent": learn.fit(training),
        "ridge": _ridge(training),
        "report": report,
        **DENY,
    }
    return {**model, "sha256": sha(encode(model))}


def fit(training):
    """Run the fixed experiment on the exact four V65 training cards."""
    learn.require(sha(encode(training)) == TRAINING, "changed training split")
    return _fit(training)


def _check(model):
    body = {k: v for k, v in model.items() if k != "sha256"}
    learn.require(
        model.get("sha256") == sha(encode(body))
        and model["report"]["version"] == VERSION
        and model["incumbent"]["training_sha256"]
        == model["ridge"]["training_sha256"]
        == model["report"]["training_sha256"],
        "changed ranking model",
    )


def challenger(model, opened):
    """Ungated ablation on the caller's exact paid prefix, including timeouts."""
    _check(model)
    return _rank(model["ridge"], opened)


def choose(model, opened):
    """Fall back on unsupported prefixes, partial designs and failed validation."""
    _check(model)
    if model["report"]["choice"] == "challenger" and set(opened) in (
        {0, 1, 2, 3},
        {0, 1, 4, 5},
    ):
        return _rank(model["ridge"], opened)
    return learn.forecast(model["incumbent"], opened)["choice"]
