"""Recheck the recorded isolated Q4_K CPU measurements without private tensors."""

from __future__ import annotations

import json
from pathlib import Path

from . import dream_column_forecast as model

audit = model.audit
d, need = audit.d, audit.need
PIN = "b64b8db3bef911b9f2ccd0e710ad6361a3d0c725c5181d244104b571027a7d1a"


def materialize(x):
    return d.encode(x) + b"\n"


def review(raw):
    need(d.digest(raw) == PIN, "changed public archive")
    doc = audit.strict(raw)
    expected = {
        "schema": "ironmule.column-experiment/1",
        "scope": "isolated-cpu",
        "processor": "EPYC 9V74",
        "compiler": "GCC 14.2.0",
        "threads": 1,
        "weights": "Qwen3.5-35B-A3B Q4_K_M",
        "synthetic_routes": True,
        "synthetic_inputs": True,
        **audit.NOT_RUN,
    }
    need(
        set(doc) == {*expected, "preflight", "train", "holdout", "forecast", "ranking"}
        and d.encode({k: doc[k] for k in expected}) == d.encode(expected),
        "incorrect scope",
    )
    train, held, fore = (materialize(doc[k]) for k in ("train", "holdout", "forecast"))
    pre = doc["preflight"]
    scores = model.score(train, held, pre, fore)
    need(d.encode(scores) == d.encode(doc["ranking"]), "rank audit failed")
    rows = audit.replay(train, pre, held=False) + audit.replay(held, pre, held=True)
    return rows, scores


def summarize(rows, scores):
    """Report worst-case medians separately from the all-tail decision."""
    from fractions import Fraction as F
    from statistics import median

    groups = {}
    for key, ids in (
        ("joint52", range(4)),
        ("joint110", range(4, 8)),
        ("new", range(8, 16)),
    ):
        group = [row for row in rows if row["panel"] in ids]
        need(len(group) == len(ids), "wrong shape group")
        part = {}
        for j, arm in enumerate(audit.actions[1:]):
            trials = [r["trials"][j] for r in group if r["trials"][j]["distinct"]]
            margins = [r["worst"] for r in trials]
            part[arm] = {
                "distinct": len(trials),
                "strict": sum(r["strict"] for r in trials),
                "typical_worst_median_ppm": median(margins) if trials else None,
                "worst_median_ppm": max(margins, default=None),
            }
        cross = [r["reuse_vs_both"] for r in group if r["reuse_vs_both"]]
        part["reuse_vs_both"] = {
            "distinct": len(cross),
            "all_checks": sum(all(u["pass"] for u in runs) for runs in cross),
            "worst_median_ppm": [
                max(u["median_delta_ppm"] for u in runs) for runs in cross
            ],
        }
        groups[key] = part

    def display(entries):
        def summary(metrics):
            return {
                k: float(F(*v)) if v is not None else None for k, v in metrics.items()
            }

        return {k: [summary(m) for m in r] for k, r in entries.items()}

    return {
        "schema": "ironmule.column-audit/1",
        "panels": len(rows),
        "groups": groups,
        "forecast_mae": {k: float(F(*v)) for k, v in scores["mae"].items()},
        "decision_metrics": display(scores["metrics"]),
        "where_choice_exists": display(scores["choice_metrics"]),
        "evidence_of_advantage": scores["evidence_of_advantage"],
        **audit.NOT_RUN,
    }


def _veto(trial):
    """Distinguish a tail veto from a failure of typical cost, without resampling."""
    failures = {"median": [], "tail": []}
    for check in trial["checks"]:
        b, a = check["candidate_ns"], check["control_ns"]
        position = [check["order"], check["clock"], check["control"]]
        if b[0] >= a[0]:
            failures["median"].append(position)
        if b[1] > a[1] or b[2] > a[2]:
            failures["tail"].append(position)
    reason = "+".join(k for k, v in failures.items() if v) or "pass"
    need(trial["strict"] == (reason == "pass"), "changed independent verdict")
    return {"reason": reason, **failures}


def _interaction(trials):
    """Describe the 2x2 change relative to multiplicative median effects."""
    from fractions import Fraction

    if set(trials) != {1, 2, 3, 4}:
        return None

    # Match the order, clock and position of A. Each B has its own A calls.
    def ratios(arm):
        return {
            (r["order"], r["clock"], r["control"]): Fraction(
                r["candidate_ns"][0], r["control_ns"][0]
            )
            for r in trials[arm]["checks"]
        }

    small, paired, both = map(ratios, (1, 2, 3))
    need(
        small.keys() == paired.keys() == both.keys() and len(both) == 8,
        "missing contrast",
    )
    delta = [both[k] / (small[k] * paired[k]) - 1 for k in both]
    return {
        "below_product": sum(v < 0 for v in delta),
        "above_product": sum(v > 0 for v in delta),
        "min_delta": model.pack(min(delta)),
        "max_delta": model.pack(max(delta)),
    }


def explain(raw):
    """Read-only error attribution on the completed archive, never a new forecast."""
    rows, score = review(raw)
    forecast = audit.strict(raw)["forecast"]
    details = []
    counts = {
        s: {"median": 0, "tail": 0, "median+tail": 0, "pass": 0}
        for s in ("train", "holdout")
    }
    by_id = {x["panel"]: x for x in forecast["predictions"]}
    for row in rows:
        i = row["panel"]
        split = "holdout" if i in by_id else "train"
        trials = {r["arm"]: r for r in row["trials"] if r["distinct"]}
        outcomes = {audit.actions[k]: _veto(t) for k, t in trials.items()}
        for outcome in outcomes.values():
            counts[split][outcome["reason"]] += 1
        detail = {
            "panel": i,
            "split": split,
            "outcomes": outcomes,
            "interaction": _interaction(trials),
        }
        if split == "holdout":
            step = by_id[i]
            first = step["strategy"]["learned"][0]
            estimates = dict(
                zip(step["arms"], step["predictions"]["learned"], strict=True)
            )
            tied = [
                audit.actions[k] for k, n in estimates.items() if n == estimates[first]
            ]
            best = max(t["gain"] for t in trials.values())
            detail["decision"] = {
                "first": audit.actions[first],
                "tied": tied if len(tied) > 1 else [],
                "forgone_ppm": best - trials[first]["gain"],
                "reference": audit.actions[step["strategy"]["no_history"][0]],
            }
        details.append(detail)
    return {
        "evidence": "retrospective observation",
        "counts": counts,
        "panels": details,
        "forecast": score["prediction"],
        "cause_confirmed": False,
        "max_proposals": 0,
        "question": "Measure tail risk on fresh routes"
        if counts["holdout"]["tail"]
        else "Verify median ranking on fresh routes",
        **audit.NOT_RUN,
    }


def main():
    record = Path(__file__).parent / "results/q4k-host-race-20261230.json"
    print(
        json.dumps(
            summarize(*review(record.read_bytes())),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
