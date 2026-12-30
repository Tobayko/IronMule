"""Reconcile economic choice, first-token delay and operator timing separately."""

from itertools import product
from math import log
from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_prompt as plan
from . import dream_prompt_forecast as model
from . import dream_prompt_gpu as archive

need = plan.need


def score(targets, choice):
    need(
        type(choice) is str and len(choice) == 2 and set(choice) <= set("SJ"), "policy"
    )
    need(
        len(targets) == 2
        and all(
            set(panel) == {"26", "55"}
            and all(
                set(arms) == {"S", "J"} and all(len(d) == 2 for d in arms.values())
                for arms in panel.values()
            )
            for panel in targets
        ),
        "incomplete policy",
    )
    results = []
    for panel in targets:
        for width, action in zip(plan.WIDTHS, choice, strict=True):
            arms = panel[str(width)]
            worst = {k: max(t["worst"] for t in arms[k]) for k in "SJ"}
            optimum = min(worst.values())
            results.append(
                (
                    worst[action] == optimum,
                    worst[action] / optimum - 1,
                    all(t["clear"] for t in arms[action]),
                )
            )
    return {
        "choice": choice,
        "hits": sum(t[0] for t in results),
        "regret": fmean(t[1] for t in results),
        "clear": sum(t[2] for t in results),
        "cases": len(results),
    }


def transfer(waves, forecast, design):
    need(len(waves) == 48, "search budget")
    need(encode(forecast) == encode(model.fit(waves[:16], design)), "unknown selection")
    tests = [
        model.cells(waves[start : start + 16], i) for start, i in ((16, 1), (32, 2))
    ]
    fixed = {a: score(tests, a) for a in ("SS", "SJ", "JS", "JJ")}
    mae = {}
    for name, gain in (("transfer", 1), ("no_shrinkage", 2), ("zero", 0)):
        mae[name] = fmean(
            abs(log(target["ratios"][k]) - gain * prediction[k])
            for panel, width, arm in product(tests, ("26", "55"), "SJ")
            for target, prediction in zip(
                panel[width][arm], forecast["prediction"][width][arm], strict=True
            )
            for k in model.AXES
        )
    return {
        "choice": forecast["choice"],
        "fit_slots": 8,
        "holdout_slots": 8,
        "shared_controls": 24,
        "threads": 2,
        "actual_elapsed_identical": False,
        "targets": tests,
        "dream": fixed[forecast["choice"]],
        "fixed": fixed,
        "uniform": {
            k: fmean(s[k] for s in fixed.values()) for k in ("hits", "regret", "clear")
        },
        "mae": mae,
        "retire_predictor": mae["transfer"] >= min(mae["zero"], mae["no_shrinkage"]),
        "allow_update": False,
    }


def contrast(stock, serial, joint):
    """Uninstrumented first content and the independent profile bound.

    The bound keeps all untargeted intervals fixed. Never subtract a profiled
    interval from wall time observed on the uninstrumented binary.
    """
    s = serial[0]["wall"]
    j = joint["wall"]
    gap = j - s
    need(len(serial) == 2 and 0 < joint["focus"] <= joint["matmul"] <= j, "shape")

    def slower(k):
        return stock["J"][k] / max(stock[c][k] for c in "AX")

    def vs_best(k):
        return stock["J"][k] / min(stock[c][k] for c in "AX")

    return {
        "leader_vs_slow": slower("leader"),
        "leader_vs_fast": vs_best("leader"),
        "last_vs_fast": vs_best("follower"),
        "duration_vs_fast": vs_best("elapsed"),
        "profile_call_delta": gap,
        "profile_combined_delta": j - s - serial[1]["wall"],
        "focus_ns": joint["focus"],
        "call_ns": j,
        "joint_focus_share": joint["focus"] / j,
        "joint_matmul_share": joint["matmul"] / j,
        "required_call_fraction": max(0, gap) / j,
        "required_matmul_fraction": max(0, gap) / joint["matmul"],
        "after_focus_removal_gap": gap - joint["focus"],
        "stock_control_spread": max(stock[c]["leader"] for c in "AX")
        / min(stock[c]["leader"] for c in "AX")
        - 1,
        "forecast": {
            "joint_delays_leader": slower("leader") > 1,
            "joint_finishes_prompts_earlier": vs_best("follower") < 1,
            "focus_is_largest": joint["unique_leader"],
            "focus_alone_insufficient": gap > joint["focus"],
        },
    }


def diagnose(stock, profile, raw, design):
    need(
        not stock["stopped"]
        and not profile["stopped"]
        and stock["answers"] == 384
        and profile["answers"] == 192
        and not any(row[k] for row in (stock, profile) for k in plan.DENY),
        "incomplete evidence",
    )
    clock = {tuple(r["cell"]): r["times"] for r in stock["runs"]}
    measured = {tuple(r["cell"]): r["shapes"] for r in profile["runs"]}
    need(len(clock) == 48 and len(measured) == 24, "missing arm")
    rows = []
    for i, w, d in product(range(3), plan.WIDTHS, (0, 1)):
        times = {a: clock[i, w, d, a] for a in "AXSJ"}
        (pair,) = measured[i, w, d, "P"]
        outcome = contrast(times, measured[i, w, d, "R"], pair)
        need(
            set(outcome["forecast"]) == set(design["forecast"])
            and all(x is True for x in design["forecast"].values()),
            "forecast drift",
        )
        rows.append({"index": i, "width": w, "direction": d, **outcome})
    checks = {
        k: {
            "tested": len(rows),
            "supported": sum(row["forecast"][k] for row in rows),
            "survived": all(row["forecast"][k] for row in rows),
        }
        for k in design["forecast"]
    }
    search = transfer(raw["waves"], stock["forecast"], design)
    if checks["focus_alone_insufficient"]["survived"]:
        follow = (
            "profile_multiple_matrix_shapes"
            if all(0 < r["required_matmul_fraction"] < 1 for r in rows)
            else "inspect_non_matrix_time"
        )
    elif checks["joint_delays_leader"]["survived"]:
        follow = "bound_joint_savings_by_width"
    else:
        follow = "separate_contention_from_grouping"
    return {
        "stock": sha(encode(stock)),
        "profile": sha(encode(profile)),
        "checks": checks,
        "rows": rows,
        "search": search,
        "next": follow,
        "archived_gpu": archive.analyze(),
        "new_gpu": False,
        "generalizes": False,
        "fresh_qualification_required": True,
        **plan.DENY,
    }
