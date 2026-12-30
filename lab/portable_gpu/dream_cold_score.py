"""Timing only, after task and token verification. A clear cell grants no approval.

The 16 slot clocks include global first output and finish for slots 6/7.
Leader and follower are relative to the six-job boundary. All clocks are ns.
Throughput is 40 visible tokens divided by elapsed time, so strict improvement
is tested exactly on integer elapsed, never on a displayed rate or ratio.
"""

from collections import Counter
from fractions import Fraction
from itertools import product
from statistics import median

from . import dream_prompt_forecast as model
from . import dream_ready_calls as native

CELLS = tuple(product((0, 1), (26, 55), "SJ", (0, 1)))
WAVE = {"arm", "elapsed", "boundary", "jobs", "order", "counts", "calls", "profile"}


def _need(ok, what):
    if not ok:
        raise ValueError(f"cold timing: {what}")


def _times(wave, layout, width):
    elapsed, mark = wave["elapsed"], wave["boundary"]
    order, jobs = wave["order"], wave["jobs"]
    paired = 8 if layout == "J" else 6
    _need(
        set(wave) == WAVE
        and wave["arm"] == layout
        and wave["profile"] == wave["calls"] == []
        and type(elapsed) is type(mark) is int
        and 0 < mark < elapsed
        and type(order) is list
        and len(order) == len(set(order)) == 8
        and all(type(k) is str and k for k in order)
        and all(type(v) is int for v in wave["counts"].values())
        and jobs.keys() == set(order)
        and wave["counts"]
        == {
            "calls": paired // 2,
            "prompts": paired,
            "rows": 156 + (paired - 6) * width,
        },
        "wave",
    )
    out = {}
    for i, k in enumerate(order):
        job = jobs[k]
        native._job(job, elapsed)
        _need(
            job["slot"] == i
            and job["batch"] == job["admit"] == 0
            and job["reason"] == "eos"
            and len(job["tokens"]) == 6
            and (job["ticks"][0] < mark if i < 6 else job["first"] > mark),
            "slot or boundary",
        )
        out[f"slot{i}_first"] = job["ticks"][0]
        out[f"slot{i}_done"] = job["finished"]
    return {**model.clocks(wave), **out}


def _cell(cell, arms):
    _need(
        type(arms) is dict
        and set(arms) == set("ACX")
        and arms["C"]["order"] == arms["A"]["order"] == arms["X"]["order"],
        "arms",
    )
    t = {a: _times(arms[a], cell[2], cell[1]) for a in "ACX"}
    veto = {
        a: [
            k
            for k, v in t["C"].items()
            if v > t[a][k] or k == "elapsed" and v == t[a][k]
        ]
        for a in "AX"
    }
    for clocks in t.values():
        clocks["tok_s"] = 40_000_000_000 / clocks["elapsed"]
    return {
        "cell": list(cell),
        "times": t,
        "vetoes": veto,
        "clear": not any(veto.values()),
    }


def _compare(rows, control):
    worst = Fraction(-1)
    elapsed = []
    for row in rows:
        t = row["times"]
        for k in t["A"]:
            if k == "tok_s":
                continue
            left, right = ("C", control) if control else ("A", "X")
            if not control and t[left][k] < t[right][k]:
                left, right = right, left
            ratio = Fraction(t[left][k], t[right][k])
            if k == "elapsed":
                elapsed.append(ratio)
            if ratio > worst or ratio == worst and k == "elapsed":
                worst = ratio
                outlier = {
                    "cell": row["cell"],
                    "metric": k,
                    "arms": left + right,
                    "ns": [t[left][k], t[right][k]],
                    "ratio": float(ratio),
                }
    result = {"worst": outlier, "median_elapsed_ratio": float(median(elapsed))}
    if control:
        result.update(
            clear=sum(not r["vetoes"][control] for r in rows),
            elapsed_wins=sum(v < 1 for v in elapsed),
            vetoes=dict(Counter(k for r in rows for k in r["vetoes"][control])),
        )
    return result


def score(table):
    """Compare C/A and C/X. Spread is the symmetric slower/faster A/X ratio."""
    _need(type(table) is list and len(table) == len(CELLS), "coverage")
    by_key = {}
    try:
        for record in table:
            cell = record["cell"]
            p, w, layout, d = cell
            _need(
                type(cell) is list
                and type(p) is type(w) is type(d) is int
                and tuple(cell) in CELLS
                and tuple(cell) not in by_key,
                "cell",
            )
            by_key[tuple(cell)] = _cell(cell, record["arms"])
    except (TypeError, KeyError, AttributeError, IndexError) as exc:
        raise ValueError("malformed cold timing") from exc
    rows = [by_key[k] for k in CELLS]
    medians = {}
    for width, layout in product((26, 55), "SJ"):
        group = [r["times"] for r in rows if r["cell"][1:3] == [width, layout]]
        medians[f"{width}{layout}"] = {
            a: {
                k: median(t[a][k] for t in group)
                for k in (
                    *model.AXES,
                    "slot6_first",
                    "slot7_first",
                    "slot6_done",
                    "slot7_done",
                    "tok_s",
                )
            }
            for a in "ACX"
        }
    clear = sum(r["clear"] for r in rows)
    return {
        "cells": len(rows),
        "clear": clear,
        "all_clear": clear == len(rows),
        "vs": {a: _compare(rows, a) for a in "AX"},
        "spread": _compare(rows, None),
        "medians": medians,
        "details": rows,
    }
