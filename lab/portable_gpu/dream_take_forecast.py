"""One-way predictions from the first CPU block, frozen before the other seed."""

from __future__ import annotations

from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_take as design
from . import dream_take_review as grade


def _events(cell):
    return {
        "group_restored": cell["restored"],
        "ttft_lower": all(
            cell["arms"]["B"]["ttft_ns"] < cell["arms"][arm]["ttft_ns"]
            for arm in ("A", "AA")
        ),
        "throughput_kept": "throughput" not in cell["losses"],
        "all_checks": not cell["losses"]
        and (
            cell["delay_us"] is None or (cell["restored"] and cell["both_tails_faster"])
        ),
    }


def freeze(first):
    """One Beta(1,1) prior per binary outcome. No clocks from later runs."""
    grade.need(
        [(r["seed"], tuple(r["order"]), r["delay_us"]) for r in first]
        == [(44021, ("A", "B", "AA"), d) for d in grade.WIDTHS],
        "forecast origin",
    )
    rows = []
    for r in first:
        events = _events(r)
        rows.append(
            {
                "delay_us": r["delay_us"],
                "probabilities": {k: (1 + int(v)) / 3 for k, v in events.items()},
            }
        )
    return {
        "source": sha(encode(first)),
        "targets": [[44117, list(o)] for o in grade.ORDERS],
        "prior": 0.5,
        "by_delay": rows,
        **design.DENY,
    }


def check(plan, report):
    cells = report["cells"]
    grade.need(encode(plan) == encode(freeze(cells[:5])), "different CPU forecast")
    targets = cells[10:]
    grade.need(
        len(cells) == 20
        and [(r["seed"], tuple(r["order"]), r["delay_us"]) for r in targets]
        == [(44117, o, d) for o in grade.ORDERS for d in grade.WIDTHS],
        "forecast targets",
    )
    results = []
    for r, trial in zip(targets, plan["by_delay"] * 2, strict=True):
        truth = _events(r)
        results.append(
            {
                "order": r["order"],
                "delay_us": trial["delay_us"],
                "truth": truth,
                "squared_error": {
                    k: (trial["probabilities"][k] - int(v)) ** 2
                    for k, v in truth.items()
                },
            }
        )
    scores = {
        k: fmean(r["squared_error"][k] for r in results) for k in results[0]["truth"]
    }
    return {
        "predictions": plan,
        "outcomes": results,
        "brier": scores,
        "unlearned_brier": 0.25,
        "same_cpu": True,
        "independent_devices": 0,
        **design.DENY,
    }
