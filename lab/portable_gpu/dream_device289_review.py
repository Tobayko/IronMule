"""Score a frozen static/learned ordering under complete-triple budgets."""

from fractions import Fraction as Q

from . import dream_device289 as m

d, need = m.d, m.need


def options(records, i):
    group = {}
    for arm in m.NAMES:
        info = {order: m.measured(records[i, arm, order]) for order in d.ORDERS}
        group[arm] = {
            "cost": sum(r["cost_ns"] for r in info.values()),
            "passed": all(r["passed"] for r in info.values()),
            "loss": max(r["loss"] for r in info.values()),
            "median_loss": max(r["median_loss"] for r in info.values()),
            "orders": info,
        }
    return group


def utility(record):
    return max(0, -record["median_loss"]) if record["passed"] else 0


def trial(group, order, limit, *, coordinate=False):
    """Stop when a prefix is censored. Do not query another candidate with leftover credit."""
    need(
        len(order) in (1, 2)
        and len(set(order)) == len(order)
        and all(p in m.NAMES for p in order)
        and limit in (None, m.LIMIT)
        and (not coordinate or tuple(order) == ("separate",)),
        "noncommitted search",
    )
    cost = 0
    history = []
    i = 0
    censored = None
    work = list(order)
    while i < len(work):
        arm = work[i]
        value = group[arm]
        i += 1
        if limit is not None and value["cost"] + cost > limit:
            censored = arm
            cost = limit
            break
        cost += value["cost"]
        history.append((arm, cost, value["passed"]))
        if coordinate and i == 1:
            work.append("permuted" if history[0][-1] else "packed")
    need(i <= 2 and (limit is None or cost <= limit), "over budget")
    first = next(
        ((j + 1, t) for j, (_, t, success) in enumerate(history) if success), None
    )
    frontier = max(map(utility, group.values()))
    realized = max((utility(group[a]) for a, _, _ in history), default=0)
    return {
        "attempts": i,
        "finished": len(history),
        "queried": [a for a, _, _ in history],
        "spent_ns": cost,
        "unfinished": censored,
        "first_probe": first[0] if first else None,
        "first_ns": first[1] if first else None,
        "found": int(first is not None),
        "frontier_ppm": frontier,
        "utility_ppm": realized,
        "regret_ppm": frontier - realized,
        "best_observed_loss_ppm": min(
            (group[a]["loss"] for a, _, _ in history), default=None
        ),
        "first_arm_loss_ppm": group[history[0][0]]["loss"] if history else None,
    }


def designs(pos, plan, group, limit):
    entries = {}
    for config in plan["fit"]:
        name = {0: "cold", 2: "learn2", 4: "learn4", 8: "dream"}[config["size"]]
        blind = config["policy"][pos]["blind"]
        entries[name] = [trial(group, blind, limit)]
    entries["grid"] = [trial(group, plan["grid"], limit)]
    entries["coordinate"] = [trial(group, ["separate"], limit, coordinate=True)]
    entries["fixed"] = [trial(group, [plan["fit"][-1]["constant"]], limit)]
    entries["random"] = [trial(group, pair, limit) for pair in plan["ordered_pairs"]]
    return entries


def calibration(pos, plan, group):
    rows = []
    for config in plan["fit"][1:]:
        pred = config["policy"][pos]["prediction"]
        abs_error = []
        signed = []
        missed = 0
        covered = 0
        for arm in m.NAMES:
            for order in d.ORDERS:
                y = group[arm]["orders"][order]
                forecast, uncertainty = pred[arm][order]
                error = y["loss"] - forecast
                abs_error.append(abs(error))
                signed.append(error)
                missed += int((forecast < 0) != y["passed"])
                covered += int(abs(error) <= uncertainty)
        rows.append(
            {
                "trained": config["size"],
                "n": len(signed),
                "wrong_sign": missed,
                "inside_loo_band": covered,
                "abs_error_ppm": round(m.mean(abs_error)),
                "bias_ppm": round(m.mean(signed)),
            }
        )
    return rows


def aggregate(cases, key, name):
    """Exact random expectation without treating twenty paths as twenty new tasks."""
    total = {}
    for case in cases:
        paths = case[key][name]
        weight = Q(1, len(paths))
        for path in paths:
            values = {
                **{
                    k: path[k]
                    for k in (
                        "found",
                        "spent_ns",
                        "attempts",
                        "finished",
                        "frontier_ppm",
                        "regret_ppm",
                        "utility_ppm",
                    )
                },
                "first_ns": path["first_ns"] or 0,
                "first_probe": path["first_probe"] or 0,
                "censored": int(path["unfinished"] is not None),
                "complete_first": int(path["first_arm_loss_ppm"] is not None),
                "first_loss_sum_ppm": path["first_arm_loss_ppm"] or 0,
            }
            for k, v in values.items():
                total[k] = total.get(k, Q()) + weight * v
    count = total["found"]
    result = {
        k: str(v)
        for k, v in total.items()
        if k not in ("first_ns", "first_probe", "first_loss_sum_ppm")
    }
    for k in ("first_ns", "first_probe", "spent_ns"):
        result["conditional_" + k if k != "spent_ns" else "cost_ns_per_discovery"] = (
            str(total[k] / count) if count else None
        )
    finished = total["complete_first"]
    result["mean_first_loss_ppm"] = (
        str(total["first_loss_sum_ppm"] / finished) if finished else None
    )
    return result


def score(plan, spec, records):
    need(set(records) == m.keys(m.TRAIN + m.TEST), "missing shape")
    fresh = m.freeze(spec, {k: v for k, v in records.items() if k[0] in m.TRAIN})
    need(d.encode(plan) == d.encode(fresh), "retrained after opening holdout")
    cases = []
    for pos, i in enumerate(m.TEST):
        group = options(records, i)
        cases.append(
            {
                "i": i,
                "outcomes": group,
                "calibration": calibration(pos, plan, group),
                "count": designs(pos, plan, group, None),
                "time": designs(pos, plan, group, m.LIMIT),
            }
        )
    return {
        "schema": "ironmule.sm86-shadow-outcomes/1",
        "plan": d.digest(d.encode(plan)),
        "cases": cases,
        "summary": {
            key: {name: aggregate(cases, key, name) for name in cases[0][key]}
            for key in ("count", "time")
        },
        "qualified": False,
        "service": False,
        "transfer": False,
        "use_for_dispatch": False,
        "billing_comparison": False,
    }
