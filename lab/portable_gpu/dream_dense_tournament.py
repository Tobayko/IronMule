"""Budgeted, forward-only replay for tasks absent from the acquisition model."""

import itertools
from statistics import mean

from ironmule._experience_store import encode, sha

from . import dream_dense_bound as bounded
from .dream_match import need

prior = bounded.prior
same = bounded.same

METHODS = (
    "bounded",
    "posterior",
    "no_prior",
    "cold_bounded",
    "fixed",
    "coordinate",
    "grid",
    "random",
)
CAP = 3


def run(method, seed, task, buy, permutation=()):
    """The callback is the sole channel through which a new label arrives."""
    need(method in METHODS, "unknown search method")
    options = seed.options
    if method == "random":
        need(
            len(permutation) == len(set(permutation)) == CAP
            and set(permutation) <= set(options),
            "bad random prefix",
        )
    width = task["width"]
    learner = method in ("bounded", "posterior", "no_prior", "cold_bounded")
    policy = (
        seed.model(
            method in ("bounded", "cold_bounded"), method in ("bounded", "posterior")
        )
        if learner
        else None
    )
    clock = prior.quantum(width) * CAP
    remaining = clock
    results = {}
    attempts = []
    first = None
    for _ in range(1 if method == "fixed" else CAP):
        if learner:
            arm, forecast = bounded.predict(policy, options, results, width)
        else:
            arm, forecast = prior.choose(
                method, options, width, results, None, seed.fixed, permutation
            )
        need(
            arm in options and arm not in results and remaining > 0, "invalid purchase"
        )
        if not attempts and method in ("bounded", "posterior"):
            a, b = (
                ("bounded", "forecast")
                if method == "bounded"
                else ("reference", "unbounded")
            )
            same([arm, forecast], [task[a], task[b]])
        action = {"arm": arm, "forecast": forecast, "remaining": remaining}
        attempts.append(action)
        value = buy(arm, remaining)
        if value is None:
            action["timeout"] = True
            remaining = 0
            break
        need(type(value) is prior.Result and value.elapsed <= remaining, "overdraft")
        remaining -= value.elapsed
        action.update(
            saving=value.saving,
            worst=value.worst,
            success=value.success,
            elapsed=value.elapsed,
        )
        if learner:
            action.update(
                error=value.saving - forecast["saving"],
                worst_error=value.worst - forecast["worst"],
                incoherent=forecast["worst"] > forecast["saving"],
                brier=(float(value.success) - forecast["probability"]) ** 2,
            )
            policy.add(options[arm], width, value)
        if value.success and first is None:
            first = [len(attempts), clock - remaining]
        results[arm] = value
        if not remaining:
            break
    return {
        "actions": attempts,
        "spent": clock - remaining,
        "cap": clock,
        "first": first,
        "best": max([0.0, *(v.saving for v in results.values())]),
        "strict": max([0.0, *(v.saving for v in results.values() if v.success)]),
    }


def outcomes(paths):
    hits = [r["first"] for r in paths if r["first"] is not None]
    errors = [a for r in paths for a in r["actions"] if "error" in a]
    costs = sum(r["spent"] for r in paths)
    return {
        "cases": len(paths),
        "hits": len(hits),
        "hit_rate": len(hits) / len(paths),
        "timeouts": sum(any(a.get("timeout") for a in r["actions"]) for r in paths),
        "actions": mean(len(r["actions"]) for r in paths),
        "first_trials": mean(h[0] for h in hits) if hits else None,
        "first_ns": mean(h[1] for h in hits) if hits else None,
        "censored_ns": mean(r["first"][1] if r["first"] else r["cap"] for r in paths),
        "total_per_hit_ns": costs / len(hits) if hits else None,
        "regret": mean(r["regret"] for r in paths),
        "strict_regret": mean(r["strict_regret"] for r in paths),
        "mae": mean(abs(a["error"]) for a in errors) if errors else None,
        "worst_mae": mean(abs(a["worst_error"]) for a in errors) if errors else None,
        "brier": mean(a["brier"] for a in errors) if errors else None,
        "incoherent": sum(a["incoherent"] for a in errors),
        "predictions": len(errors),
    }


def assess(scores):
    """Require a win over each baseline, robust to one omitted task.

    The old learner is a separate ablation. Enforcing the order constraint
    should never be enough to claim a benefit from historical labels.
    """
    refs = ("no_prior", "cold_bounded", "grid", "coordinate", "random", "fixed")

    def dominates(a, b):
        return (
            a["strict_regret"] < b["strict_regret"]
            and a["hit_rate"] >= b["hit_rate"]
            and a["censored_ns"] <= b["censored_ns"]
        )

    ahead = [all(dominates(v["bounded"], v[key]) for key in refs) for v in scores]
    stats = scores[0]
    new, old = stats["bounded"], stats["posterior"]
    improved = (
        new["incoherent"] == 0
        and new["worst_mae"] is not None
        and old["worst_mae"] is not None
        and new["worst_mae"] < old["worst_mae"]
        and new["strict_regret"] <= old["strict_regret"]
        and new["hit_rate"] >= old["hit_rate"]
        and new["censored_ns"] <= old["censored_ns"]
    )
    return {
        "all_comparators": ahead[0],
        "leave_one_out": ahead[1:],
        "improved_bound": improved,
        "decision": "seek_independent_hardware"
        if improved and all(ahead)
        else "retain_reference_and_pause",
        "production_update": False,
        "service_qualification": None,
    }


def replay(seed, roster, table):
    seed.verify()
    tasks = roster["tasks"]
    need(
        len(tasks) == 12
        and set(table) == set(itertools.product(range(12), range(1, 9))),
        "incomplete outcome matrix",
    )
    records = {}
    summary = {}
    scores = [{} for _ in range(len(tasks) + 1)]
    for method in METHODS:
        runs = []
        for i, task in enumerate(tasks):

            def buy(k, left, i=i):
                value = table[i, k]
                return value if value.elapsed <= left else None

            choices = (
                itertools.permutations(sorted(seed.options), CAP)
                if method == "random"
                else [()]
            )
            for perm in choices:
                route = run(method, seed, task, buy, perm)
                # Independent scoring after the run. No oracle in the learner.
                oracle = [table[i, k] for k in seed.options]
                best = max([0.0, *(r.saving for r in oracle)])
                strict = max([0.0, *(r.saving for r in oracle if r.success)])
                route.update(
                    task=i,
                    regret=best - route["best"],
                    strict_regret=strict - route["strict"],
                )
                runs.append(route)
        need(len(runs) == 12 * (336 if method == "random" else 1), "unequal study")
        for idx in range(len(tasks) + 1):
            scores[idx][method] = outcomes([r for r in runs if r["task"] != idx - 1])
        summary[method] = scores[0][method]
        records[method] = (
            runs
            if method != "random"
            else {
                "sha256": sha(encode(runs)),
                "per_task": [
                    outcomes([r for r in runs if r["task"] == i])
                    for i in range(len(tasks))
                ],
            }
        )
    return {
        "methods": summary,
        "robustness": sha(encode(scores)),
        "paths": sha(encode(records)),
        "criteria": assess(scores),
        "mode": "forward_task_split_offline_equal_clock_and_proposal_caps",
        "usd": 0,
        "adopt": False,
        "g2": False,
        "device_transfer": None,
    }, records
