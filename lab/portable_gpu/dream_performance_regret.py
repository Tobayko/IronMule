"""Decompose search failure without turning hindsight into a new strategy.

For any frozen path, full reverse regret splits exactly into two nonnegative
terms: missing a better action in the paid subset and not choosing the best
within it. Re-ranking a paid path is an offline ablation only.
"""

from __future__ import annotations

from itertools import permutations
from math import isclose, isfinite
from statistics import fmean

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_performance_race as race

PAIRED = ("learned", "previous", "cold")
check = race.check


def split(values, order, pick):
    check(
        type(values) in (tuple, list)
        and len(values) == race.pc.N
        and all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in values)
    )
    check(
        type(order) is list
        and 1 <= len(order) <= race.SLOTS
        and order[0] == 0
        and all(type(i) is int and i in race.old.ALL for i in order)
        and len(set(order)) == len(order)
        and type(pick) is int
        and pick in order
    )
    best = min(values)
    available = min(values[i] for i in order)
    choice = values[pick]
    return {
        "total": choice - best,
        "search": available - best,
        "ranking": choice - available,
        "can_win": int(available == best),
        "won": int(choice == best),
    }


def cross(models, offer, frame):
    """Keep cost and paid subset fixed. No reverse timing may be supplied."""
    check(encode(frame) == encode(race.plan(models, offer, frame["mode"])))
    target = {}
    frozen = race._frozen(models[4])
    for name in PAIRED:
        (path,) = frame["paths"][name]
        opened = {i: offer["forward"][i] for i in path["order"]}
        picks = {}
        for policy in PAIRED:
            model = models[0 if policy == "cold" else 4]
            pick, _ = race._nominate(policy, opened, model, frozen)
            check(pick in opened and (name != policy or pick == path["pick"]))
            picks[policy] = pick
        target[name] = {
            "picks": picks,
            "order": path["order"],
            "used_ms": path["used_ms"],
            "source": sha(encode(path)),
        }
    return target


def attribution(frame, variants, unsealed):
    y = race.old._logs(unsealed["reverse"])
    full = race.old._risk(y).tolist()
    partial = [
        race.old._risk(np.delete(y, k, axis=1)).tolist() for k in range(race.pc.M)
    ]
    original = {}
    for policy, paths in frame["paths"].items():
        if policy == "random":
            check(
                len(paths) == 120
                and all(
                    p["order"] == [0, *order][: len(p["order"])]
                    for p, order in zip(paths, permutations(range(1, 6)), strict=True)
                )
            )
        else:
            check(len(paths) == 1)
        original[policy] = race._mean(
            [split(full, p["order"], p["pick"]) for p in paths]
        )
        s = original[policy]
        check(isclose(s["search"] + s["ranking"], s["total"], abs_tol=1e-14, rel_tol=0))
    swapped = {}
    check(set(variants) == set(PAIRED))
    for name, run in variants.items():
        (path,) = frame["paths"][name]
        check(
            sha(encode(path)) == run["source"]
            and path["order"] == run["order"]
            and set(run["picks"]) == set(PAIRED)
            and run["picks"][name] == path["pick"]
        )
        for policy, pick in run["picks"].items():
            swapped[name + "/" + policy] = split(full, path["order"], pick)["total"]
    a = variants["learned"]
    decisions = [split(v, a["order"], a["picks"]["learned"]) for v in partial]
    winner = min(range(len(full)), key=lambda i: full[i])
    return {
        "component": original,
        "crossed": swapped,
        "planned": sha(encode(frame)),
        "changed_winner": [
            race.old.METRICS[i] for i, v in enumerate(partial) if v[winner] > min(v)
        ],
        "axis_removed": decisions,
        "new_vs_cold": a["order"] == variants["cold"]["order"],
        "permission": False,
    }


def diagnose(hosts, evaluation):
    check(len(hosts) == 4 and all(len(h) == 3 for h in hosts))
    all_rows = [r for host in hosts for r in host]
    summary = {
        k: race._mean([x["component"][k] for x in all_rows]) for k in race.POLICIES
    }
    for k, s in summary.items():
        check(
            isclose(
                s["total"],
                evaluation["summary"][k]["excess_log_cost"],
                abs_tol=1e-14,
                rel_tol=0,
            )
        )
    counts = {
        metric: sum(metric in r["changed_winner"] for r in all_rows)
        for metric in race.old.METRICS
    }
    parts = summary["learned"]
    return {
        "summary": summary,
        "rerank": race._mean([x["crossed"] for x in all_rows]),
        "same_as_cold": sum(r["new_vs_cold"] for r in all_rows),
        "winner_changes_by_omission": counts,
        "fraction_unavailable": parts["search"] / parts["total"]
        if parts["total"]
        else None,
        "priority": "acquisition"
        if parts["search"] > parts["ranking"]
        else "ranking"
        if parts["ranking"] > parts["search"]
        else "undetermined",
        "erroneous_trial_fraction": fmean(
            1 - r["component"]["learned"]["won"] for r in all_rows
        ),
        "cause": None,
        "diagnostic_only": True,
        **race.DENY,
    }
