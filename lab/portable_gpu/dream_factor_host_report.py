"""Audit clocks and paired changes for a fixed W8 native Q4_K experiment."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from statistics import median

from . import dream_factor_host_review as review

PIN = "31244997f14239afe897976dd93e9b06c8a056ec0f3e5448210659f4a0a1aea8"
DATA = Path(__file__).parent / "results/q4k-host-factors-20261230.json"
ACTIONS = review.program.ACTIONS
need = review.need


def matched(trials):
    """Align the clocks and control positions of distinct B arms.

    Each B uses its own A calls. The ratios describe packed work on these
    inputs. They cannot establish a CPU instruction cost or a serving gain.
    """
    lookup = {}
    for trial in trials:
        lookup[trial["arm"]] = {
            (r["order"], r["clock"], r["control"]): Fraction(
                r["candidate_ns"][0], r["control_ns"][0]
            )
            for r in trial["checks"]
        }
    a, b, c, d = (lookup[k] for k in ACTIONS[1:])
    need(
        a.keys() == b.keys() == c.keys() == d.keys() and len(a) == 8,
        "unmatched controls",
    )
    changes = {
        "shuffle_with_scalar": [b[k] / a[k] for k in a],
        "shuffle_with_packed": [d[k] / c[k] for k in a],
        "packed_with_scalar": [c[k] / a[k] for k in a],
        "packed_with_shuffle": [d[k] / b[k] for k in a],
        "interaction": [d[k] * a[k] / (b[k] * c[k]) for k in a],
    }
    return {
        k: {
            "lower": sum(x < 1 for x in runs),
            "higher": sum(x > 1 for x in runs),
            "min": [min(runs).numerator, min(runs).denominator],
            "max": [max(runs).numerator, max(runs).denominator],
        }
        for k, runs in changes.items()
    }


def margin(trial):
    checks = trial["checks"]
    median_pass = all(r["candidate_ns"][0] < r["control_ns"][0] for r in checks)
    tails = all(
        r["candidate_ns"][j] <= r["control_ns"][j] for r in checks for j in (1, 2)
    )
    need(trial["strict"] == (median_pass and tails), "inconsistent verdict")
    return (
        "pass"
        if median_pass and tails
        else "tail"
        if median_pass
        else "median"
        if tails
        else "both"
    )


def inspect(raw):
    need(type(raw) is bytes and review.d.digest(raw) == PIN, "changed public archive")
    doc = review.strict(raw)
    rows = review.replay(doc)
    need(sum(r["calls"] for r in doc["rows"]) == 4384, "missing controls")
    reports = {}
    for name, ids in (("52", range(4)), ("110", range(4, 8)), ("other", range(8, 16))):
        rows_in_group = [r for r in rows if r["panel"] in ids]
        need(len(rows_in_group) == len(ids), "missing panel")
        panel_summary = {}
        for pos, label in enumerate(ACTIONS[1:]):
            trials = [r["trials"][pos] for r in rows_in_group]
            reasons = [margin(t) for t in trials]
            medians = [t["worst_ppm"] for t in trials]
            panel_summary[label] = {
                "n": len(trials),
                "worst_medians_ppm": medians,
                "median_ppm": median(medians),
                "worst_ppm": max(medians),
                "counts": {
                    k: reasons.count(k) for k in ("pass", "tail", "median", "both")
                },
            }
        reports[name] = panel_summary
    panels = [
        {
            "id": r["panel"],
            "ablation": matched(r["trials"]),
            "decision": [margin(v) for v in r["trials"]],
        }
        for r in rows
    ]
    return {
        "schema": "ironmule.q4-factors-report/1",
        "study": PIN,
        "elapsed_ns": doc["elapsed_ns"],
        "primary": "joint",
        "summary": reports,
        "panels": panels,
        "max_proposals": 0,
        "cause_confirmed": False,
        **review.GUARDS,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            inspect(DATA.read_bytes()), sort_keys=True, allow_nan=False, indent=2
        )
    )
