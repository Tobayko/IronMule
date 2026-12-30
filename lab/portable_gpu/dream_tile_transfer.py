"""Read-only selection firewall for the next projection study.

The sealed V90 study is immutable. New decisions validate both folds before
scoring, reconcile the branch, then explain calibration error per task family.
"""

from fractions import Fraction

from ironmule._experience_store import encode, sha

from . import dream_tile_branch as branch
from .dream_match import need

p = branch.p
predict = branch.memory.predict
PARENT = "e7377f4f7191967b003a9c5d041cd454a8970e0dd9f819cdd61a13aaa3989b91"


def forecast(training):
    # Validate even the initially held-out row before taking a single quotient.
    predict.fit(training)
    return predict.forecast(training)


def calibration(prior, rows):
    """Separate the error due to a fixed forecast from within-pair variability."""
    need(
        len(rows) == 3 and type(prior) is Fraction and 0 <= prior <= 1,
        "group size or prior",
    )
    predict.fit(rows)
    rates = [Fraction(sum(k for k, _ in row), sum(n for _, n in row)) for row in rows]
    error = sum((q - prior) ** 2 for q in rates) / len(rows)
    variance = sum(q * (1 - q) for q in rates) / len(rows)
    observed = sum(predict.loss(row, [prior] * 3) for row in rows) / len(rows)
    need(observed == error + variance, "unexplained error")
    threshold = (prior + Fraction(1, 2)) / 2
    return {
        "rates": list(map(str, rates)),
        "mean": str(sum(rates) / 3),
        "squared_bias_by_pair_mean": str(error),
        "within_pair": str(variance),
        "loss": str(observed),
        "tie_with_half_at": str(threshold),
        "losses_vs_half": [
            i
            for i, q in enumerate(rates)
            if (prior - q) ** 2 >= (Fraction(1, 2) - q) ** 2
        ],
    }


def assess(edge, lesson, evidence, plan):
    need(
        sha(encode(edge)) == PARENT and edge == branch.derive(lesson, evidence, plan),
        "unrecognized branch",
    )
    prior = forecast(plan["forecast"]["rows"])
    need(prior == plan["forecast"] and prior["model"] == "pooled", "wrong prior")
    report = evidence["report"]
    groups = {}
    for start, g in zip((0, 3), report["groups"], strict=True):
        rows = [
            [predict.sample(h) for h in r["histograms"]]
            for r in report["cases"][start : start + 3]
        ]
        d = calibration(Fraction(prior["scores"]["pooled"][0]), rows)
        need(
            d["loss"] == g["loss"]["pooled"]
            and [start + i for i in d["losses_vs_half"]] == g["exceptions"],
            "bias mismatch",
        )
        groups[g["family"]] = d
    need(
        lesson["selection_prior_retired"]
        and not report["replay"]["prior_supported"]
        and edge["sensitivity"]["pooled"]["same_actions"] == 36,
        "no basis for a veto",
    )
    return {
        "parent": PARENT,
        "diagnostic_only": True,
        "calibration": groups,
        "rejected_policy": sha(encode(prior)),
        "reason": ["task_family_regression", "no_gain_over_cold_ucb"],
        "selection": None,
        "fallback": "preserve_qualified_parent",
        "next": edge["next"],
        **p.plan.DENY,
    }


def inspect(store):
    """A missing record is never a reason to reuse an old score."""
    with p.locked(store) as db:
        records = [
            p.plan.record(db, "tile_" + k)
            for k in ("branch", "lesson", "evidence", "claim")
        ]
        need(all(records), "missing decision history")
        edge, lesson, proof, claim = records
        deps, prior = predict.proposal(db)
        need(
            edge["dependencies"] == [v["id"] for v in records[1:]]
            and lesson["dependencies"] == [proof["id"], claim["id"], *deps]
            and proof["dependencies"] == [claim["id"], *deps]
            and claim["dependencies"] == deps
            and prior == claim["payload"]["forecast"],
            "broken history",
        )
        return assess(*(v["payload"] for v in records))
