"""Prespecified analysis for the CPU-only expert strip study.

Positive parts-per-million values mean a reduction in time. Keep signed
interaction contrasts separate from any service acceptance decision.
"""

from fractions import Fraction
from statistics import median

from . import dream_tiles265 as trial
from .dream_match import need

PPM = 1_000_000


def group(row):
    if row["set"] == "synthetic":
        return "synthetic"
    if row["tag"].startswith("equal-"):
        return "equal"
    return "mixed_pairs" if row["pairs"] else "mixed_none"


def percentile(values):
    return sorted(values)[(95 * len(values) - 1) // 100]


def stats(values):
    return {
        "median": round(median(values)),
        "p95": percentile(values),
        "min": min(values),
        "max": max(values),
    }


def comparisons(runs, i, *, n_arms=3, rounds=trial.ROUNDS):
    """No pooling across arms, clocks, maps, controls, or orders."""
    contrasts = []
    for arm in range(1, n_arms + 1):
        slots = []
        for order in range(2):
            for clock in range(2):
                samples = [
                    [runs[j][i, arm, order, role][clock] for role in (0, 1, 2)]
                    for j in rounds
                ]
                a, b, aa = [median(v) for v in zip(*samples, strict=True)]
                speed = Fraction(b, min(a, aa))
                slots.append(
                    {
                        "order": order,
                        "clock": clock,
                        "medians_ns": [a, b, aa],
                        "gain_ppm": round(PPM * (1 - speed)),
                        "better_than_both": b < min(a, aa),
                        "worse_than_both": b > max(a, aa),
                        "control_gap_ppm": round(
                            PPM * Fraction(abs(a - aa), min(a, aa))
                        ),
                        "strict_in_all_rounds": all(
                            y < min(x, z) for x, y, z in samples
                        ),
                        "beats_control_gap": min(a, aa) - b > abs(a - aa),
                    }
                )
        contrasts.append(slots)
    return contrasts


def panel(row, arms, *, labels=trial.ARMS[1:]):
    overview = {}
    for name, pairs in zip(labels, arms, strict=True):
        overview[name] = {
            "worst_ppm": min(v["gain_ppm"] for v in pairs),
            "best_ppm": max(v["gain_ppm"] for v in pairs),
            "max_gap_ppm": max(v["control_gap_ppm"] for v in pairs),
            "strict": all(v["better_than_both"] for v in pairs),
            "all_rounds": all(v["strict_in_all_rounds"] for v in pairs),
            "clear_of_gap": all(v["beats_control_gap"] for v in pairs),
            "any_loss": any(v["worse_than_both"] for v in pairs),
            "consistent_loss": all(v["worse_than_both"] for v in pairs),
            "order_conflict": any(
                (pairs[c]["better_than_both"] and pairs[2 + c]["worse_than_both"])
                or (pairs[c]["worse_than_both"] and pairs[2 + c]["better_than_both"])
                for c in range(2)
            ),
            "cells": pairs,
        }
    interaction = []
    if labels == trial.ARMS[1:]:
        interaction = _factorial(arms)
    return {
        "case": row["tag"],
        "group": group(row),
        "set": row["set"],
        "arms": overview,
        "interaction": interaction,
    }


def _factorial(arms):
    interaction = []
    for cell in zip(*arms, strict=True):
        need(
            len({(v["clock"], v["order"]) for v in cell}) == 1, "mismatched interaction"
        )
        p, k, pk = [
            Fraction(b, min(a, aa)) for a, b, aa in (v["medians_ns"] for v in cell)
        ]
        interaction.append(
            {
                "pair_given_K_ppm": round(PPM * (1 - pk / k)),
                "K_given_pair_ppm": round(PPM * (1 - pk / p)),
                "excess_over_product_ppm": round(PPM * (1 - pk / (p * k))),
            }
        )
    return interaction


def summarize(items, *, labels=trial.ARMS[1:]):
    result = {"count": len(items)}
    for arm in labels:
        profiles = [r["arms"][arm] for r in items]
        cells = [v["cells"] for v in profiles]
        aggregate = {
            k: sum(v[k] for v in profiles)
            for k in (
                "strict",
                "all_rounds",
                "clear_of_gap",
                "any_loss",
                "consistent_loss",
                "order_conflict",
            )
        }
        aggregate.update(
            worst_ppm=stats([v["worst_ppm"] for v in profiles]),
            maximum_gap_ppm=stats([v["max_gap_ppm"] for v in profiles]),
        )
        table = []
        for i, col in enumerate(zip(*cells, strict=True)):
            need(
                all(v["clock"] == i % 2 and v["order"] == i // 2 for v in col),
                "clock drift",
            )
            role_stats = [
                stats(list(v))
                for v in zip(*(s["medians_ns"] for s in col), strict=True)
            ]
            table.append(
                {
                    "clock": trial.CLOCKS[i % 2],
                    "order": trial.ORDERS[i // 2],
                    "duration_ns_A_B_AA": role_stats,
                    "gain_ppm": stats([s["gain_ppm"] for s in col]),
                }
            )
        aggregate["cells"] = table
        result[arm] = aggregate
    if labels != trial.ARMS[1:]:
        return result
    for name in ("pair_given_K_ppm", "K_given_pair_ppm", "excess_over_product_ppm"):
        values = [[c[name] for c in r["interaction"]] for r in items]
        result[name] = {
            "all_positive": sum(min(v) > 0 for v in values),
            "all_negative": sum(max(v) < 0 for v in values),
            "worst": stats([min(v) for v in values]),
        }
    return result


def analyze(book, runs):
    need(
        set(runs) == set(trial.ROUNDS)
        and all(len(r) == 18 * trial.PANELS for r in runs.values()),
        "incomplete rounds",
    )
    rows = [panel(row, comparisons(runs, i)) for i, row in enumerate(book["panels"])]
    groups = {}
    for name in ("equal", "mixed_pairs", "mixed_none", "synthetic"):
        items = [r for r in rows if r["group"] == name]
        groups[name] = summarize(items)
        if name != "synthetic":
            for split in ("fit", "reserved"):
                groups[name + "_" + split] = summarize(
                    [r for r in items if r["set"] == split]
                )
    need(
        [
            groups[k]["count"]
            for k in ("equal", "mixed_pairs", "mixed_none", "synthetic")
        ]
        == [24, 16, 8, 12],
        "changed strata",
    )
    clocks = []
    for j in trial.ROUNDS:
        pairs = list(runs[j].values())
        clocks.append(
            {
                "round": j,
                "wall_ns": sum(w for w, _ in pairs),
                "thread_ns": sum(c for _, c in pairs),
                "clock_difference_ns": stats([w - c for w, c in pairs]),
                "negative_clock_differences": sum(w < c for w, c in pairs),
            }
        )
    overview = {
        "counts": {
            "panels": len(rows),
            "checked": 4 * len(rows),
            "warmups": 12 * len(rows),
            "measured": sum(map(len, runs.values())),
        },
        "groups": groups,
        "timing": clocks,
        "arms": list(trial.ARMS[1:]),
        "passing_service_arms": None,
        "adopt": False,
        "service_transfer": False,
        "gpu_timing": None,
        "cost_usd": 0,
    }
    return rows, overview
