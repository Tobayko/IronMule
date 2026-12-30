"""Matched controls for native Q8_K. No pooling of times across unlike calls."""

from fractions import Fraction

from . import dream_packed309 as verify
from . import dream_tiles266 as paired
from .dream_match import need

gen = verify.gen
data = gen.data
ACTIONS = gen.LABELS[1:]
CODES = tuple(range(1, 8))
GROUPS = {
    "real": tuple(data.REAL),
    "equal": tuple(range(12, 24)) + tuple(range(36, 48)),
    "short": tuple(range(12)) + tuple(range(24, 36)),
    "joined": tuple(data.JOIN),
    "fit": tuple(data.TRAIN),
    "novel": tuple(data.BLIND),
    "all": tuple(range(data.PANEL)),
}
CV = tuple(data.TRAIN)
SMALL = CV[:18]
HELD = (*data.REAL, *data.JOIN, *data.BLIND)
SEAL = "27f502114016f2c56ca29213e99f738ceec58e6b898078218e8d90234842036a"
CPUBUDGET = 2_000_000_000
PPM = paired.PPM


def rows_for(trials, panel, code, cells):
    """Update strict reward and tail diagnostics without modifying a raw time."""
    veto = []
    gaps = []
    sides = []
    cost = thread = 0
    for cell in cells:
        o, c = cell["order"], cell["clock"]
        comparisons = [
            [trials[t][panel, code, o, r][c] for r in range(3)] for t in gen.ROUNDS
        ]
        total = sum(map(sum, comparisons))
        if c == 0:
            cost += total
        else:
            thread += total
        worst = PPM
        for t, (a, b, aa) in zip(gen.ROUNDS, comparisons, strict=True):
            worst = min(worst, PPM * (min(a, aa) - b) // min(a, aa))
            if b >= min(a, aa):
                veto.append([t, o, c, int(b >= a), int(b >= aa)])
        tail = [paired.percentile(col) for col in zip(*comparisons, strict=True)]
        sides.append(
            {
                **cell,
                "p95_ns": tail,
                "max_ns": [max(col) for col in zip(*comparisons, strict=True)],
                "worst_trial_ppm": worst,
                "tail_veto": tail[1] >= min(tail[0], tail[2]),
            }
        )
        gaps.append(cell["control_gap_ppm"])
    weak = min(c["gain_ppm"] for c in sides)
    medians = all(c["better_than_both"] for c in sides)
    need(
        bool(veto) == any(not s["strict_in_all_rounds"] for s in sides)
        and (veto or medians),
        "inconsistent veto",
    )
    return {
        "cells": sides,
        "arm": gen.LABELS[code],
        "weak_ppm": weak,
        "max_gap_ppm": max(gaps),
        "strong_ppm": max(c["gain_ppm"] for c in sides),
        "strict": not veto,
        "score": 0 if veto else max(0, weak),
        "both_medians": medians,
        "slower_both": any(c["worse_than_both"] for c in sides),
        "all_slower": all(c["worse_than_both"] for c in sides),
        "clear": all(c["beats_control_gap"] for c in sides),
        "failed": veto,
        "cost_ns": cost,
        "cpu_ns": thread,
        "tail_loss": any(c["tail_veto"] for c in sides),
    }


def panel(runs, i):
    need(
        type(i) is int and i in GROUPS["all"] and tuple(sorted(runs)) == gen.ROUNDS,
        "incomplete campaign",
    )
    comparisons = paired.comparisons(runs, i, n_arms=len(CODES), rounds=gen.ROUNDS)
    arms = [
        rows_for(runs, i, code, slots)
        for code, slots in zip(CODES, comparisons, strict=True)
    ]
    y = [0] + [v["weak_ppm"] for v in arms]
    marginal = {}
    for mask in CODES:
        # Inclusion/exclusion with held values fixed outside the chosen subcube.
        values = []
        for start in range(8):
            if start & mask:
                continue
            values.append(
                sum(
                    (-1) ** ((mask ^ sub).bit_count()) * y[start | sub]
                    for sub in range(8)
                    if sub & mask == sub
                )
            )
        marginal[gen.LABELS[mask]] = values
    return {"panel": i, "arms": arms, "contrasts": marginal}


def summary(rows):
    need(
        rows and len(rows) == len({r["panel"] for r in rows}), "empty or duplicate data"
    )
    details = {}
    for code in CODES:
        series = [r["arms"][code - 1] for r in rows]
        label = gen.LABELS[code]
        need(all(c["arm"] == label for c in series), "wrong intervention")
        masks = [{(t, o, c) for t, o, c, _, _ in s["failed"]} for s in series]
        clock = [
            sum(
                (t, o, c) in m and (t, o, 1 - c) not in m
                for m in masks
                for t in gen.ROUNDS
                for o in range(2)
            )
            for c in (0, 1)
        ]
        times = [
            [min(a, aa), b]
            for item in series
            for cell in item["cells"]
            if not cell["clock"]
            for a, b, aa in [cell["medians_ns"]]
        ]
        details[label] = {
            "gain_ppm": paired.stats([v["weak_ppm"] for v in series]),
            "worst_trial_ppm": min(
                t["worst_trial_ppm"] for v in series for t in v["cells"]
            ),
            "worst_gap_ppm": max(v["max_gap_ppm"] for v in series),
            "clock_only_vetoes": clock,
            "wall_control_medians_ns": paired.stats([a for a, _ in times]),
            "wall_candidate_medians_ns": paired.stats([b for _, b in times]),
            **{
                k: sum(v[k] for v in series)
                for k in (
                    "both_medians",
                    "clear",
                    "strict",
                    "slower_both",
                    "tail_loss",
                    "all_slower",
                    "cost_ns",
                    "cpu_ns",
                )
            },
            "contrasts_ppm": [
                paired.stats([r["contrasts"][label][j] for r in rows])
                for j in range(len(rows[0]["contrasts"][label]))
            ],
        }
    return {"cases": len(rows), "arms": details}


def evaluate(rows, book):
    need([v["panel"] for v in rows] == list(GROUPS["all"]), "missing panel")
    for group, n in (("equal", 110), ("short", 52), ("joined", 81)):
        need(
            all(book["inputs"][i]["tokens"] == n for i in GROUPS[group]),
            "unexpected label",
        )
    result = {
        name: summary([rows[i] for i in indices]) for name, indices in GROUPS.items()
    }
    for tag in data.NAMES:
        subset = [rows[i] for i in data.BLIND if book["inputs"][i]["case"][0] == tag]
        need(len(subset) == 6, "novel family")
        result["blind_" + tag] = summary(subset)
    return result


def ceiling(measured, design):
    """Amdahl bound of the previous profile; not a new inference result."""
    span, change = design["prior_prefill_ns"], design["prior_matrix_ns"]
    need(
        0 < change < span
        and measured["eligible"]
        and 0 < measured["median_saving"] < 1,
        "profile mismatch",
    )
    gain = Fraction(str(measured["median_saving"]))
    return {
        "absolute_elimination_ppm": round(PPM * Fraction(change, span)),
        "prior_scale_assumption_half_again_ppm": round(
            PPM * Fraction(change, span) * (1 - gain) / 2
        ),
        "extrapolate_to_service": False,
    }
