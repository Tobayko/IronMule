"""Fit once on panel one, then check every sign, loss and counterexample."""

from itertools import combinations
from math import log
from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_cross as plan

need = plan.need
ARMS = "ETJ"
AXES = (
    "leaders_first",
    "leaders_done",
    "followers_first",
    "followers_done",
    "all_first",
    "all_done",
    "duration",
)


def performance(waves, load):
    """No timing subtraction. Each endpoint must beat its own stronger control."""
    rows = {(w["arm"], w["direction"]): w for w in waves}
    need(
        len(rows) == len(waves) == 10
        and all(
            w["load"] == load
            and not w["errors"]
            and w["tokens"] == 80
            and set(w["axes"]) == set(AXES)
            and all(type(v) is int and v > 0 for v in w["axes"].values())
            for w in waves
        )
        and set(rows) == {(k, d) for k in "AX" + ARMS for d in (0, 1)},
        "panel cells",
    )
    out = {}
    for k in ARMS:
        orders = []
        for d in (0, 1):
            times = rows[k, d]["axes"]
            best = {a: min(rows[c, d]["axes"][a] for c in "AX") for a in AXES}
            ratios = {a: times[a] / best[a] for a in AXES}
            losses = [a for a in AXES if times[a] > best[a]]
            orders.append(
                {
                    "ratios": ratios,
                    "losses": losses,
                    "clear": not losses and times["duration"] < best["duration"],
                }
            )
        out[k] = {
            "orders": orders,
            "clear": all(d["clear"] for d in orders),
            "worst": max(max(d["ratios"].values()) for d in orders),
        }
    return out


def fit(rows):
    measured = performance(rows, "fit")
    return {
        "panel": sha(encode(rows)),
        "scores": measured,
        "choice": "".join(sorted(ARMS, key=lambda k: measured[k]["worst"])[:2]),
        "predictor": "copy_fit_log_ratios",
        "update_from_holdout": False,
        **plan.DENY,
    }


def search(training, target):
    # All policies may inspect two distinct routes in both directions.
    need(set(training) == set(target) == set(ARMS), "search universe")
    chosen = "".join(sorted(ARMS, key=lambda k: training[k]["worst"])[:2])
    best = min(target[k]["worst"] for k in ARMS)

    def score(picks):
        need(
            len(picks) == len(set(picks)) == 2 and set(picks) <= set(ARMS),
            "search budget",
        )
        cost = min(target[k]["worst"] for k in picks)
        return {
            "opened": picks,
            "regret": cost / best - 1,
            "hit": cost == best,
            "clear": any(target[k]["clear"] for k in picks),
        }

    random = [score("".join(pair)) for pair in combinations(ARMS, 2)]
    errors = {}
    for name, weight in (("transfer", 1), ("half", 0.5), ("no_change", 0)):
        errors[name] = fmean(
            abs(
                log(target[k]["orders"][d]["ratios"][a])
                - weight * log(training[k]["orders"][d]["ratios"][a])
            )
            for k in ARMS
            for d in (0, 1)
            for a in AXES
        )
    return {
        "dream": score(chosen),
        "grid": score("EJ"),
        "coordinate_forward": score("ET"),
        "coordinate_reverse": score("JT"),
        "uniform": random,
        "uniform_mean_regret": fmean(r["regret"] for r in random),
        "uniform_hit": fmean(r["hit"] for r in random),
        "mean_absolute_log_error": errors,
        "training_waves": 6,
        "held_out_waves_per_method": 4,
        "shared_control_waves": 8,
        "exhaustive_target_worst": best,
        "prospective": False,
    }


def check(waves):
    cells = {w["arm"]: w for w in waves}
    need(len(cells) == len(waves) == 5, "arm count")
    e, t, j = [cells[k] for k in ARMS]
    return {
        "staging_reduces_queue": e["queue"] < min(cells[c]["queue"] for c in "AX"),
        "cross_advances_first_follower": j["compute_start"]
        < min(cells[c]["compute_start"] for c in "AXE"),
        "pair_saves_one_prompt_call": j["topology"]["prefill_calls"] + 1
        == t["topology"]["prefill_calls"],
        "pair_delays_last_leader": j["axes"]["leaders_first"]
        > t["axes"]["leaders_first"],
    }


def diagnose(report, design):
    out = {
        "raw_assessment": sha(encode(report)),
        "forecast": design["forecast"],
        "no_causal_claim": True,
        "fresh_qualification_required": True,
        **plan.DENY,
    }
    if report["stopped"]:
        return {**out, "next": "diagnose_" + report["stopped"], "no_timing": True}
    waves = report["waves"]
    need(
        len(waves) == 24
        and report["http"] == 384
        and not report["reference_errors"]
        and not any(report[k] for k in plan.DENY),
        "incomplete sweep",
    )
    # Keep target measurements out of both the fit and the selection function.
    training = fit([w for w in waves if w["load"] == "fit"])
    target = performance([w for w in waves if w["load"] == "transfer"], "transfer")
    budget = search(training["scores"], target)
    need(training["choice"] == budget["dream"]["opened"], "transfer leakage")
    checks = [
        check([r for r in waves if (r["load"], r["direction"]) == (load, d)])
        for load in ("fit", "transfer")
        for d in (0, 1)
    ]
    need(
        all(set(row) == set(design["forecast"]) for row in checks)
        and all(x is True for x in design["forecast"].values()),
        "forecast drift",
    )
    results = {
        k: {
            "tested": len(checks),
            "supported": sum(row[k] for row in checks),
            "survived": all(row[k] for row in checks),
        }
        for k in design["forecast"]
    }
    isolated = [
        k for k in ARMS if training["scores"][k]["clear"] and target[k]["clear"]
    ]
    if isolated:
        follow = "seek_independent_replication"
    elif results["pair_delays_last_leader"]["survived"]:
        follow = "inspect_per_request_completion_inside_pair"
    else:
        follow = "isolate_decode_cost_after_prefill"
    return {
        **out,
        "checks": results,
        "observed": checks,
        "training": training,
        "transfer": target,
        "search": budget,
        "diagnostic_survivors": isolated,
        "next": follow,
    }
