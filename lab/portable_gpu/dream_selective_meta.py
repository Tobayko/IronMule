"""Audit transfer after the selective CPU trial. No retuning or launch authority."""

import argparse
import fcntl
import os
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_selective_study as study

trial = study.trial
need = trial.need
PIN = "caf34fe256339f724be124baa77665cd79559d3bc5f1e712f86699b0a97aeeff"


def random_tail(groups, metric):
    """Exact random path distribution conditional on these observed task groups."""
    ways = Counter({0: 1})
    observed = 0
    margins = []
    for group in groups:
        paths = group["methods"]
        (actual,) = paths["dream"]
        pool = [p[metric] for p in paths["random"]]
        need(
            len(pool) == 6
            and all(type(v) is int and v in (0, 1) for v in [actual[metric], *pool]),
            "random replay",
        )
        observed += actual[metric]
        margins.append(6 * actual[metric] - sum(pool))
        ways = Counter(
            {
                k: ways[k] * (6 - sum(pool)) + ways[k - 1] * sum(pool)
                for k in range(len(ways) + 1)
            }
        )
    need(
        len(groups) == len(trial.SEEDS) and sum(ways.values()) == 6 ** len(groups),
        "random coverage",
    )
    tail = Fraction(
        sum(n for k, n in ways.items() if k >= observed), sum(ways.values())
    )
    return {
        "dream": observed,
        "random_at_least_as_many": [tail.numerator, tail.denominator],
        "ahead_after_each_omission": all(sum(margins) > m for m in margins),
    }


def decompose(cell, arm):
    """Time before activation, first call, remaining work. No additivity assumption across runs."""
    lead = cell["lead"]
    arms = cell["arms"]
    chosen = arms[arm]
    ref = min(("A", "X"), key=lambda k: arms[k]["clock"]["elapsed"])
    baseline = arms[ref]
    offsets = [
        a - b
        for a, b in zip(chosen["first_call_ns"], baseline["first_call_ns"], strict=True)
    ]
    delta = chosen["clock"]["elapsed"] - baseline["clock"]["elapsed"]
    affected = sum(t * b for t, b in zip(offsets, trial.POLICY[arm], strict=True))
    other = sum(offsets) - affected
    rest = delta - sum(offsets)
    need(
        delta == affected + other + rest
        and (delta > 0) == ("elapsed" in cell["outcomes"][arm]["losses"]),
        "elapsed attribution",
    )
    untouched = not trial.POLICY[arm][lead]
    first = "first" + trial.WIDTHS[lead]
    before_loss = untouched and first in cell["outcomes"][arm]["losses"]
    return {
        "seed": cell["seed"],
        "lead": lead,
        "order": cell["order"],
        "control": ref,
        "elapsed_delta_ns": delta,
        "enabled_delta_ns": affected,
        "other_call_delta_ns": other,
        "residual_delta_ns": rest,
        "prior_event": untouched,
        "prior_event_loss": before_loss,
        "enabled_faster_but_lost_elapsed": affected < 0 and delta > 0,
        "passed": not cell["outcomes"][arm]["losses"],
    }


def stability(cells, arm):
    rows = [decompose(c, arm) for c in cells]
    repetitions = []
    for seed in trial.SEEDS:
        for lead in (0, 1):
            a, b = (r for r in rows if (r["seed"], r["lead"]) == (seed, lead))
            need(a["order"] == b["order"][::-1], "reversal")
            repetitions.append(int(a["passed"]) + int(b["passed"]))
    lost = [r for r in rows if r["enabled_faster_but_lost_elapsed"]]
    return {
        "by_cell": rows,
        "pass_both": repetitions.count(2),
        "pass_one": repetitions.count(1),
        "pass_neither": repetitions.count(0),
        "prior_events": sum(r["prior_event"] for r in rows),
        "prior_losses": sum(r["prior_event_loss"] for r in rows),
        "faster_call_lost_pair": len(lost),
        "residual_median_when_lost_ns": median(r["residual_delta_ns"] for r in lost)
        if lost
        else None,
    }


def diagnose(result):
    need(
        result["receipts"] == PIN
        and result["report"]["result"] == "reject"
        and result["plan"]["sweeps"] == 1
        and not result["lessons"]["same_sweep_allowed"]
        and not any(result[k] for k in trial.DENY),
        "scope",
    )
    cells = result["report"]["cells"]
    replay = study.search.compare(result["plan"], cells)
    need(encode(replay) == encode(result["search"]), "changed path")
    sensitivity = {
        k: random_tail(replay["per_seed"], k)
        for k in ("first_best", "first_pass", "best_seen", "any_pass")
    }
    checks = {k: stability(cells, k) for k in trial.POLICY}
    # Learn which V70 signals lost their advantage under the actual gate.
    # An untested zero prediction is never counted as supporting evidence.
    forecast = result["report"]["arms"]["S"]
    signals = {}
    for metric in study.grade.METRICS:
        pairs = [
            (
                forecast["forecast"][lead][metric],
                forecast["against_faster"][lead][metric],
            )
            for lead in trial.WIDTHS
            if forecast["forecast"][lead][metric]["estimate"] != 1
        ]
        if not pairs:
            continue
        need(
            all(p["estimate"] == q["estimate"] for p, q in pairs), "prediction mismatch"
        )
        midpoint = all(p["mae"] < p["null_mae"] for p, _ in pairs)
        faster = all(q["mae"] < q["null_mae"] for _, q in pairs)
        need(
            (midpoint and faster)
            == result["lessons"]["lower_mae_both_denominators"]["S"][metric],
            "sensitivity",
        )
        signals[metric] = {
            "midpoint": midpoint,
            "faster": faster,
            "withhold": not (midpoint and faster),
        }
    reasons = []
    if checks["S"]["prior_losses"]:
        reasons.append("loss_before_intervention")
    if checks["S"]["faster_call_lost_pair"]:
        reasons.append("enabled_gain_offset_elsewhere")
    if any(v["withhold"] for v in signals.values()):
        reasons.append("forecast_failed_transfer")
    if not sensitivity["any_pass"]["ahead_after_each_omission"]:
        reasons.append("unstable_search_advantage")
    return {
        "receipt": PIN,
        "routes": checks,
        "signals": signals,
        "search": sensitivity,
        "reasons": reasons,
        "ranking_update": False,
        "repeat_allowed": False,
        "next_diagnostic": "measure_control_variation_before_dispatch"
        if checks["S"]["prior_losses"]
        else "profile_remaining_time",
        "scope": "cpu_only",
        **trial.DENY,
    }


def audit(model, store):
    result = study.review(model, store)
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        anchor = study._record(db, "result")
        need(
            encode(result) == encode(anchor["payload"])
            and sha(db.read_artifact(anchor["id"], "pairs.json")) == PIN,
            "result",
        )
        payload = diagnose(result)
        scope = {"meta": sha(Path(__file__).read_bytes()), "receipts": PIN}
        prior = study._record(db, "diagnosis")
        if prior is None:
            db.append(
                "selective.diagnosis", scope, payload, dependencies=[anchor["id"]]
            )
        row = study._record(db, "diagnosis")
        need(
            row["scope"] == scope
            and not row["artifacts"]
            and row["dependencies"] == [anchor["id"]]
            and encode(row["payload"]) == encode(payload),
            "changed diagnosis",
        )
        db.verify()
        return payload
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    print(encode(audit(args.model, args.store)).decode())
