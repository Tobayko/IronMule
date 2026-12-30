"""Factorial CPU measurements. Keep all signed contrasts and the losing arms."""


from . import dream_tiles266 as base
from . import dream_vertical300 as verify
from .dream_match import need

design = verify.design
data = verify.data
PPM = base.PPM
CAP = 1_000_000_000
TRAIN = data.TRAIN
SMALL = (*range(12), *range(18, 30), 48, 49, 50, 60, 61, 62)
PRELEARN = "3241cf59a349b71f316b3cd4815ee60b243739c7950f38afd9b26d05097e8ea1"


def all_costs(costs):
    need(tuple(sorted(costs)) == design.ROUNDS, "missing setup")
    names = ("allocate", "transpose", "verify")
    result = {}
    for c, name in enumerate(("wall", "thread")):
        ns = [sum(costs[j][k][c] for k in names) for j in design.ROUNDS]
        result[name] = {
            k: base.stats([costs[j][k][c] for j in design.ROUNDS]) for k in names
        }
        result[name]["total"] = base.stats(ns)
    return result


def detail(runs, i, arm, slots, setup):
    # Four independent comparisons. No averaging of different clocks or orders.
    full = []
    cost = cpu = 0
    limits = []
    fails = [0, 0]
    for cell in slots:
        o, c = cell["order"], cell["clock"]
        raw = [
            [runs[j][i, arm, o, role][c] for role in (0, 1, 2)] for j in design.ROUNDS
        ]
        if c:
            cpu += sum(map(sum, raw))
        else:
            cost += sum(map(sum, raw))
        for a, b, aa in raw:
            fails[c] += int(b >= min(a, aa))
        a, b, aa = cell["medians_ns"]
        saved = min(a, aa) - b
        if saved > 0:
            limit = setup[("wall", "thread")[c]]["total"]["max"] // saved + 1
            limits.append(limit)
        values = list(zip(*raw, strict=True))
        full.append(
            {
                **cell,
                "p95_ns": [base.percentile(v) for v in values],
                "max_ns": [max(v) for v in values],
                "min_ns": [min(v) for v in values],
                "min_saved_ns": min(min(x, z) - y for x, y, z in raw),
                "signed_saved_ns": saved,
                "worst_trial_ppm": min(
                    PPM * (min(x, z) - y) // min(x, z) for x, y, z in raw
                ),
            }
        )
    weak = min(c["gain_ppm"] for c in full)
    all_won = all(c["strict_in_all_rounds"] for c in full)
    clear = all(c["beats_control_gap"] for c in full)
    regression = any(c["worse_than_both"] for c in full)
    medians = all(c["better_than_both"] for c in full)
    need(
        all_won == (sum(fails) == 0) and (not all_won or medians),
        "contradictory contrast",
    )
    reasons = []
    if regression:
        reasons.append("slower_than_both_medians")
    if not medians:
        reasons.append("no_two_control_median_win")
    if not clear:
        reasons.append("not_clear_of_control_gap")
    if not all_won:
        reasons.append("single_round_veto")
    if cost > CAP:
        reasons.append("over_search_cap")
    return {
        "cells": full,
        "weak_ppm": weak,
        "strong_ppm": max(c["gain_ppm"] for c in full),
        "strict": all_won,
        "median_win": medians,
        "any_loss": regression,
        "clear": clear,
        "lost_triples": fails,
        "cost_ns": cost,
        "cpu_ns": cpu,
        "pack_crossover": max(limits) if len(limits) == 4 else None,
        "score": max(0, weak) if all_won else 0,
        "warnings": reasons,
    }


def effects(arms):
    """Factorial differences of the weakest matched reductions.

    A contrast at fixed values of the other factors estimates a local effect.
    It cannot separate differences in how the compiler schedules instructions.
    """
    contrasts = {}
    for name, bit in zip(("width", "operation", "reuse"), (4, 2, 1), strict=True):
        contrasts[name] = [
            arms[i | bit]["weak_ppm"] - arms[i]["weak_ppm"]
            for i in range(8)
            if not i & bit
        ]
    for x, y in ((4, 2), (4, 1), (2, 1)):
        contrasts[f"{x}x{y}"] = [
            arms[i | x | y]["weak_ppm"]
            - arms[i | x]["weak_ppm"]
            - arms[i | y]["weak_ppm"]
            + arms[i]["weak_ppm"]
            for i in range(8)
            if not i & (x | y)
        ]
    return contrasts


def panel(runs, i, setup):
    need(
        type(i) is int and 0 <= i < data.COUNT and tuple(sorted(runs)) == design.ROUNDS,
        "wrong panel",
    )
    comparisons = base.comparisons(
        runs, i, n_arms=len(design.LABELS), rounds=design.ROUNDS
    )
    arms = [detail(runs, i, j, group, setup) for j, group in enumerate(comparisons, 1)]
    return {"panel": i, "arms": arms, "effects": effects(arms)}


def summarize(rows):
    need(
        rows and len(rows) == len({r["panel"] for r in rows}), "empty or duplicate data"
    )
    result = {}
    for i, label in enumerate(design.LABELS):
        group = [r["arms"][i] for r in rows]
        cross = [g["pack_crossover"] for g in group if g["pack_crossover"] is not None]
        times = [
            [min(a, aa), b]
            for g in group
            for cell in g["cells"]
            if not cell["clock"]
            for a, b, aa in [cell["medians_ns"]]
        ]
        result[label] = {
            "weak_ppm": base.stats([g["weak_ppm"] for g in group]),
            "worst_round_ppm": min(
                c["worst_trial_ppm"] for g in group for c in g["cells"]
            ),
            "worst_control_gap_ppm": max(
                c["control_gap_ppm"] for g in group for c in g["cells"]
            ),
            **{
                name: sum(g[name] for g in group)
                for name in ("strict", "median_win", "any_loss", "clear")
            },
            "wall_control_medians_ns": base.stats([a for a, _ in times]),
            "wall_candidate_medians_ns": base.stats([b for _, b in times]),
            "amortized_count": len(cross),
            "pack_crossover": base.stats(cross) if cross else None,
            "wall_cost_ns": sum(g["cost_ns"] for g in group),
            "thread_cost_ns": sum(g["cpu_ns"] for g in group),
        }
    diffs = {
        k: [
            base.stats([row["effects"][k][j] for row in rows])
            for j in range(len(values))
        ]
        for k, values in rows[0]["effects"].items()
    }
    return {"number": len(rows), "arms": result, "effects_ppm": diffs}


def grouped(all_rows):
    need(
        [row["panel"] for row in all_rows] == list(range(data.COUNT)), "panel coverage"
    )
    return {
        name: summarize([all_rows[i] for i in indices])
        for name, indices in (
            ("all", range(96)),
            ("train", TRAIN),
            ("equal", (*range(18), *range(36, 42))),
            ("equal_fit", range(18)),
            ("equal_related", range(36, 42)),
            ("short", (*range(18, 36), *range(42, 48))),
            ("short_related", range(42, 48)),
            ("synthetic_seen", range(48, 72)),
            ("joined", range(72, 78)),
            ("alternate", range(78, 84)),
            ("length", range(84, 96)),
            ("related", data.SEEN),
            ("novel", data.NEW),
        )
    }
