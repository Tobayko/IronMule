"""Check a preselected recency policy after adding training observations.

Only the counterfactual Q4_K weight layout is evaluated. Require exactly
the same check inputs in the two ordered panels and both previously
committed rankings. Exposure and a hindsight bound are separate from
the preselected policies. No configuration is loaded or installed.
"""

import json
from fractions import Fraction

from . import expert_residency as resident
from ._experience_store import encode, sha
from .trial_history import digest, require


def _fraction(q):
    return [q.numerator, q.denominator]


def _judge(sample, k):
    require(type(sample) is tuple and len(sample) == 3 and digest(sample[2]))
    blob, identity, commit = sample
    _, prior, checks = resident._vectors(blob, identity)
    plan = resident._select(prior, k)
    require(sha(encode(plan)) == commit)
    return prior, checks, plan


def _score(sample, k, prior, checks, plan):
    blob, identity, commit = sample
    report = resident.report(blob, identity, k)
    require(report["plan_sha256"] == commit and plan == report["plan"])
    picks = plan["choices"]["recent"]
    recent = prior[len(prior) // 2 :]
    expected = Fraction(
        sum(
            sum(benefit[i] for i in picks)
            for benefit in (resident._benefits(row) for _, row in recent)
        )
        * len(checks),
        len(recent),
    )
    current = report["methods"]["recent"]
    warm = Fraction(*current["warm_regions"])
    cold = Fraction(*current["cold_net_regions"])
    other = {
        name: Fraction(*m["cold_net_regions"])
        for name, m in report["methods"].items()
        if name not in ("hindsight_bound", "recent")
    }
    margin = {n: _fraction(cold - v) for n, v in other.items()}
    return {
        "plan_sha256": commit,
        "training_graphs": len(prior),
        "recent_graphs": len(recent),
        "forecast": _fraction(expected),
        "actual_minus_expected": _fraction(warm - expected),
        "recent": current,
        "margin": margin,
        "above_controls": all(cold > x for x in other.values()),
        "positive_after_conversion": cold > 0,
        "report_sha256": sha(encode(report)),
    }


def compare(small, extended, k):
    """Samples are (panel bytes, panel SHA-256, known discovery plan SHA-256)."""
    older, test, first = _judge(small, k)
    full, later, second = _judge(extended, k)
    require(len(older) < len(full) and older == full[: len(older)] and test == later)
    left, right = (json.loads(item[0])["observations"] for item in (small, extended))
    require(
        left[: len(older)] == right[: len(older)]
        and left[len(older) :] == right[len(full) :]
    )
    a = _score(small, k, older, test, first)
    b = _score(extended, k, full, later, second)
    loss = Fraction(*a["recent"]["loss_to_hindsight"]) - Fraction(
        *b["recent"]["loss_to_hindsight"]
    )
    gain = Fraction(*b["recent"]["warm_regions"]) - Fraction(
        *a["recent"]["warm_regions"]
    )
    require(loss == gain)
    return {
        "schema": "ironmule.residency-curve/1",
        "fixed_policy": "recent",
        "capacity": k,
        "objective": resident.GOAL,
        "check_order": sha(encode(test)),
        "graphs": len(test),
        "small": a,
        "extended": b,
        "regret_reduction": _fraction(loss),
        "next": "independent_replication"
        if loss > 0 and b["above_controls"] and b["positive_after_conversion"]
        else "pause",
        "inferred_time": None,
        "modelled_only": True,
        "transfer_grant": False,
        "launch_authorized": False,
        "service_qualification": False,
        "device_execution": False,
        "adopt": False,
        "g2": False,
    }
