"""Stress the tile hypothesis against the actual p95 constraints on both clocks.

This retrospective sensitivity analysis cannot rank a GPU or change a
decision. The router excerpts and service times are different observations.
"""

from __future__ import annotations

import json
from fractions import Fraction
from math import isfinite

from ironmule import critical_path, expert_tiles

from . import dream_slack as slack
from . import expert_fold_subset_review as review
from .dream_match import need


def ratios():
    """The pooled tile ratio is a scenario. Retain every prompt separately."""
    base = review.base
    rows = review.previous.read(base.FOLD_MAPS, base.FOLD_PIN)["serial"]["149"]
    work = review.previous.read(review.DATA, review.PIN)["model"]["work"]["serial_149"]
    need(len(rows) == 4 and all(len(prompt) == 3 for prompt in rows), "router coverage")
    counts = []
    for layers in rows:
        need(all(expert_tiles.size(tuple(h)) == 149 for h in layers), "router length")
        experts = [k for h in layers for k in h]
        stock = sum((k + 7) // 8 for k in experts)
        counts.append({"stock": stock, "full": sum((k + 15) // 16 for k in experts),
                       "subset": stock - sum(9 <= k <= 16 for k in experts)})
    pooled = {k: sum(c[k] for c in counts) for k in counts[0]}
    need(all(pooled[k] == work[k] for k in pooled), "tile drift")
    return {"pooled": pooled, **{f"prompt_{i}": c for i, c in enumerate(counts)}}


def sensitivity(wave, stock, changed):
    """Both requests start at one barrier. Never sum their overlapping waits."""
    need(type(changed) is type(stock) is int and 0 < changed < stock, "tile counts")
    jobs = wave["jobs"]
    need(len(jobs) == 2 and all(r["kind"] == "split" for r in jobs), "joint call is out of scope")
    clocks = [(r["first"]["B"], r["end"]["B"]) for r in jobs]
    gaps = [slack.required(a, b, wave["caps"]) for a, b in clocks]
    last = max(a for a, _ in clocks)
    share = Fraction(changed, stock)

    def estimate(wall, window, gap):
        # This is deliberately optimistic. Assign the entire prefix to
        # critical work and apply zero overhead. No new scheduling effects.
        wall_ns, exposed = round(wall * 1e6), round(window * 1e6)
        model = critical_path.amdahl(wall_ns, exposed, share)
        saving = (wall_ns - model["projected_ns"]) / 1e6
        need(isfinite(saving) and saving > 0, "unresolved clocks")
        return {"required_ms": gap, "window_ms": window, "optimistic_ms": saving,
                "required_window_fraction": gap / saving, "residual_ms": max(0.0, gap - saving)}

    first = [estimate(a, a, g["first_ms"]) for (a, _), g in zip(clocks, gaps, strict=True)]
    # Even the earlier starter can wait behind its peer's prefill after its first token.
    end = [estimate(b, min(last, b), g["end_ms"]) for (_, b), g in zip(clocks, gaps, strict=True)]
    return {
        "first": first, "completion": end,
        "max_required_fraction": max(v["required_window_fraction"] for v in first + end),
        "remaining_ms": max(v["residual_ms"] for v in first + end),
    }


def audit():
    groups = ratios()
    blocks = slack.collect()
    waves = [w for block in blocks for w in block["waves"][:-1]]
    diagnostic = slack.summary(blocks)
    misses = diagnostic["two_copy_excess"]
    need(len(waves) == 168 and len(misses) == 2 and
         diagnostic["first_gap_ms"]["joint"]["waves"] == 166 and
         all(w["jobs"][0]["kind"] == "split" for w in misses), "historical coverage")
    cases = []
    for wave in misses:
        scenarios = {k: {arm: sensitivity(wave, v["stock"], v[arm]) for arm in ("full", "subset")}
                     for k, v in groups.items()}
        cases.append({
            **{k: wave[k] for k in ("source", "wave", "order", "seed", "caps")},
            "scenarios": scenarios,
        })
    return {
        "scope": "Conditional sensitivity of two historical copy-pair p95 metrics only",
        "history": slack.history.DIGEST, "supplement": slack.data.PIN,
        "router": review.base.FOLD_PIN, "tiles": groups, "build": review.PIN,
        "waves": len(waves), "orders": len(blocks), "joint_unaffected": 166, "misses": cases,
        "assumption": "Linear time per nonempty tile, no overhead, unchanged arrivals and downstream work",
        "measured_gain": None, "post_hoc": True, **review.base.maps.study.DENY,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), allow_nan=False, sort_keys=True, indent=2))
