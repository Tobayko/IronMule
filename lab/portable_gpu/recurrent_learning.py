"""Dream's bounded experiment selection for hybrid verification.

This ranks *experiments*. It never activates a window or votes on a generation.
Learn from calibration only. The output timestamps serve as observed costs,
never as a replacement for another comparison on the current machine.
"""

from __future__ import annotations

from statistics import median

from ironmule._experience_store import encode, sha

from . import recurrent_panel as p
from .recurrent_replay import replay


def _costs(examples):
    # A two-token verification step has three rows per stream in one
    # native call. Take its elapsed time once, irrespective of how many
    # output tokens happen to be correct.
    prices = {}
    for example in examples:
        for start, stop, rows, outputs in example["B"]["calls"]:
            if rows == outputs:
                prices.setdefault(rows, []).append(stop - start)
    return {k: round(median(values)) for k, values in prices.items()}


def fit(calibration, stops):
    """Choose one match length by worst-order call savings on clean controls."""
    plan = p.design("calibration")
    p.require([(x["order"], x["name"]) for x in calibration]
              == [(i, name) for i in range(2) for name in p.TRAIN], "training split")
    prices = _costs(calibration)
    p.require(all(k in prices for k in (1, 2, 3, 6)), "unpriced verification")
    grid = []
    for match in range(3, 13):
        projected = [0, 0]
        calls = [0, 0]
        misses = [0, 0]
        tried = [0, 0]
        coverage = 0
        pair = []
        for ex in calibration:
            i = ex["order"]
            a, b, aa = (ex[k] for k in ("A", "B", "AA"))
            labels = [[(r["reason"], r["tokens"]) for r in arm["rows"]] for arm in (a, b, aa)]
            p.require(labels[0] == labels[1] == labels[2]
                      and all(r["correct"] for arm in (a, b, aa) for r in arm["rows"]), "training quality")
            what = replay(ex["inputs"], [r["tokens"] for r in a["rows"]],
                          ex["limits"], 0, plan, plan["depth"], match, stops)
            stats = what["verification"]
            calls[i] += len(what["shapes"])
            misses[i] += stats["rollbacks"]
            tried[i] += stats["proposed"]
            coverage += int(bool(stats["steps"]))
            # Unseen intermediate widths pay the next larger measured price.
            # Keep all observed non-decode time of the faster control.
            base = min((a, aa), key=lambda x: x["elapsed"])
            old = sum(end - start for start, end, rows, out in base["calls"] if rows == out)
            new = sum(prices[min(k for k in prices if k >= rows)]
                      for rows, out in what["shapes"] if rows == out)
            projected[i] += base["elapsed"] - old + new
            if ex["name"] == "copy_2":
                pair.append({"order": i, "control_ns": base["elapsed"],
                             "expected_ns": base["elapsed"] - old + new,
                             "calls": len(what["shapes"])})
        grid.append({"match": match, "calls": calls, "expected_ns": projected, "corrections": misses,
                     "proposals": tried, "waves": coverage, "pair": pair})
    # Reject rules that introduce any wrong guess on the training traces.
    # Among the rest minimize the worst-order number of target invocations.
    # A tie pays the lower measured cost, then requires the longer match.
    viable = [r for r in grid if max(r["corrections"]) == 0 and min(r["proposals"]) and r["waves"] >= 4]
    best = min(viable, key=lambda x: (max(x["calls"]), max(x["expected_ns"]), -x["match"]), default=None)
    return {"selected": best["match"] if best else None, "grid": grid,
            "prices_ns": {str(k): v for k, v in prices.items()},
            "training_sha256": sha(encode(calibration)), "simulated": True, **p.DENY}
