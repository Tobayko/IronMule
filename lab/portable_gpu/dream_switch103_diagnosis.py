"""Preserve vetoes while distinguishing unresolved margins from separated losses."""

from statistics import median

from .dream_match import need
from .dream_switch103_contrast import ARMS, CLOCKS, WAVES


def margin(block, w, k):
    """The two sides of each measured range are observations, not confidence limits."""
    controls = (block["open"][w][k], block["close"][w][k])
    trials = [(block["first"][a][w][k], block["reverse"][a][w][k]) for a in ARMS]
    worst = min(map(max, trials)) - min(controls)
    best = min(map(min, trials)) - max(controls)
    adjacent = min(max(a - controls[0], b - controls[1]) for a, b in trials)
    need(best <= adjacent <= worst, "broken bracket")
    return {
        "blocked": worst > 0,
        "no_pair_passes_adjacent": adjacent > 0,
        "separated_loss": best > 0,
        "minimum_excess_ms": worst,
        "lower_excess_ms": best,
        "control_span_ms": abs(controls[0] - controls[1]),
        "median_repeat_span_ms": median(abs(a - b) for a, b in trials),
    }


def range_audit(cards, diagnosis):
    findings = []
    for wave in WAVES:
        for clock in CLOCKS:
            rows = [[margin(b, wave, clock) for b in card] for card in cards]
            events = [row for card in rows for row in card if row["blocked"]]
            need(
                len(events) == diagnosis["no_action_per_clock"][wave][clock],
                "inconsistent failure masks",
            )
            counts = {}
            for key in ("blocked", "no_pair_passes_adjacent", "separated_loss"):
                counts[key] = [sum(m[key] for m in device) for device in rows]
            findings.append(
                {
                    "wave": wave,
                    "clock": clock,
                    "counts": counts,
                    "vetoes": len(events),
                    "repeat_on_all_three": sum(i == 3 for i in counts["blocked"]),
                    "disjoint_on_all_three": sum(
                        i == 3 for i in counts["separated_loss"]
                    ),
                    "conditional_medians": {
                        k: median(r[k] for r in events)
                        for k in (
                            "minimum_excess_ms",
                            "lower_excess_ms",
                            "control_span_ms",
                            "median_repeat_span_ms",
                        )
                    }
                    if events
                    else None,
                }
            )
    return {"cells": findings, "post_hoc": True, "overrides": 0}


def lesson(report, audit):
    comparison = {}
    for k, item in report["results"].items():
        values = item["mean"]
        dream = values["dream"]
        losses = {
            m: dream["regret"] - values[m]["regret"]
            for m in ("grid", "random", "coordinate", "constant", "no_rank", "no_order")
        }
        comparison[k] = {
            "extra_loss": losses,
            "selection_loss_exceeds_coverage": dream["misrank"] > dream["missed"],
            "false_clear": round(12 * dream["false_clear"]),
            "device_checks": item["strict_device_checks"],
            "lower_forecast_error_than_constant": dream["mae"]
            < values["constant"]["mae"],
        }
    d = report["diagnosis"]
    repeated = any(x["three_blocks"] for x in d["separated_recurrence"])
    supported = repeated and all(
        all(comparison[k]["device_checks"]) for k in ("count", "clock")
    )
    target = max(audit["cells"], key=lambda x: x["vetoes"])
    return {
        "comparison": comparison,
        "most_frequent_blocker": [target["wave"], target["clock"]],
        "post_hoc_target": True,
        "recurrent_crossover": repeated,
        "require_new_family": not supported,
        "next": "require_fresh_replication"
        if supported
        else "isolate_repeated_clock_before_action_search"
        if target["disjoint_on_all_three"]
        else "separate_order_drift_from_candidate_effect",
        "selection_prior": None,
        "switch_measured": False,
    }
