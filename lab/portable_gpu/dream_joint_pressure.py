"""Necessary work per rejected and passing arm on a measured, disjoint timeline.

No cross-run clock substitution. The time in a sparse region includes the
unchanged tiled route and is therefore only an upper bound. Even successful
sensitivity checks cannot be used as evidence for deployment.
"""

from collections import Counter
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_deadline_pressure as math
from . import dream_joint_study as study
from .dream_match import need

UNIT = math.UNIT
same = study.same
live = study.live
NATIVE = ("dense", "sparse", "parent", "residual")


def ledger(entry, trial):
    need(entry["arm"] == "both", "missing combined intervention")
    wave = entry["wave"]
    start, stop = wave["run"]
    calls = wave["calls"]
    totals = Counter()
    first = {k: [0] * len(wave["first"]) for k in NATIVE}
    cursor = start
    for j, c in enumerate(calls[:-1]):
        a, b = c["window"][:2]
        need(cursor <= a < b <= stop and c["prefill"], "noncausal native interval")
        costs, proof, _ = live.account(c, "both", entry["dense"][j], entry["sparse"][j])
        need(not proof and sum(costs[k] for k in NATIVE) == b - a, "unbalanced work")
        for slot, t in enumerate(wave["first"]):
            need(start < t <= stop and not a < t < b, "delivery during compute")
            if b <= t:
                for k in NATIVE:
                    first[k][slot] += costs[k]
        totals.update(costs)
        cursor = b
    same(dict(totals), trial["clocks"][1])
    same([totals[k] for k in NATIVE], [trial["partitions"][1][k] for k in NATIVE])
    a, b = calls[-1]["window"][:2]
    need(
        cursor <= max(wave["first"]) <= a < b <= min(wave["finish"]) <= stop
        and not calls[-1]["prefill"]
        and b - a <= trial["elapsed"]["decode"][1],
        "late first token or ambiguous decode",
    )
    for slot, t in enumerate(wave["first"]):
        need(
            t - start == trial["elapsed"][f"first{slot}"][1]
            and sum(v[slot] for v in first.values()) < t - start,
            "borrowed a later request's clock",
        )
    for k in NATIVE:
        same(max(first[k]), totals[k])
    need(
        sum(totals[k] for k in NATIVE) < trial["elapsed"]["prefill"][1]
        and stop - start == trial["elapsed"]["wall"][1],
        "invalid prefill exposure",
    )
    return {
        "by_first_ns": first,
        "work_ns": {k: totals[k] for k in NATIVE},
        "decode_ns": b - a,
    }


def requirement(trial, limits):
    """Minimum further proportional cost removal at one ppm resolution."""
    times = trial["elapsed"]
    tested = limits["by_first_ns"]
    work = limits["work_ns"]
    scope = {
        "by_first_ns": tested["residual"],
        "remaining_prefill_ns": work["residual"],
        "decode_ns": limits["decode_ns"],
    }
    same(math.deficits(times, scope, 0, 0), sorted(trial["violations"]))
    answers = {}
    blocked = {}
    for name in NATIVE:
        term = scope | {"by_first_ns": tested[name], "remaining_prefill_ns": work[name]}
        blocked[name] = math.deficits(times, term, UNIT, 0)
        answers[name] = math.crossing(
            lambda v, term=term: math.deficits(times, term, v, 0)
        )
        need((answers[name] is None) == bool(blocked[name]), "wrong crossing")
    answers["decode"] = math.crossing(lambda v: math.deficits(times, scope, 0, v))
    answers["residual_floor"] = math.crossing(
        lambda v: math.deficits(times, scope, v, UNIT)
    )
    answers["residual_and_decode"] = math.crossing(
        lambda v: math.deficits(times, scope, v, v)
    )
    blocked["decode"] = math.deficits(times, scope, 0, UNIT)
    blocked["residual_and_decode"] = math.deficits(times, scope, UNIT, UNIT)
    if not trial["violations"]:
        route = "passed"
    elif answers["residual_and_decode"] is None:
        route = "outside_remaining_work"
    elif answers["residual"] is None:
        route = "both_required" if answers["decode"] is None else "decode_required"
    elif answers["decode"] is None:
        route = "prefill_required"
    else:
        route = "either"
    # All unconditional experiments start at the actual clocks. The floor
    # already grants free decode, so its zero point is a different trial.
    # It can be zero on a finish-only miss, never on a first-token miss.
    floor = answers["residual_floor"]
    combined = answers["residual_and_decode"]
    need(
        all(
            (v == 0) == (route == "passed")
            for key, v in answers.items()
            if key != "residual_floor"
        )
        and (answers["decode"] is None) == bool(blocked["decode"])
        and (floor == 0) == (answers["decode"] is not None)
        and (floor is None)
        == (combined is None)
        == bool(blocked["residual_and_decode"])
        and (floor is None or floor <= combined)
        and (
            answers["residual"] is None
            or (combined is not None and combined <= answers["residual"])
        ),
        "inconsistent sensitivity",
    )
    return {"needed_ppm": answers, "unresolved_at_zero_cost": blocked, "route": route}


def summaries(items):
    failed = [v for v in items if v["route"] != "passed"]
    measures = {}
    for name in (*NATIVE, "decode", "residual_floor", "residual_and_decode"):
        costs = [
            r["needed_ppm"][name] for r in failed if r["needed_ppm"][name] is not None
        ]
        measures[name] = {
            "reachable": len(costs),
            "unreachable": len(failed) - len(costs),
            "median_ppm": median(costs) if costs else None,
            "worst_ppm": max(costs) if costs else None,
        }
    return {
        "n": len(items),
        "missed": len(failed),
        "by_scope": measures,
        "routes": dict(Counter(v["route"] for v in items)),
        "observed_max_share": {
            k: study.paired.dist(
                [t["limits"]["work_ns"][k] / t["wall_ns"] for t in items]
            )
            for k in NATIVE
        },
    }


def diagnose(raw, series):
    """Call only after replay of all the original raw qualification receipts."""
    lookup = {(v["case"], v["cycle"], v["control"], v["direction"]): v for v in series}
    need(len(lookup) == len(series) == 384, "dropped ablation")
    rows = []
    for i in range(len(live.PARTS) * live.ROUNDS):
        sample = live.unpack(raw[f"wave355-timed-{i}.z"])
        cycle = i // len(live.PARTS)
        for group in sample["panels"]:
            case = group["case"]
            layout = live.schedule("timed", case, cycle)
            for slot, control in enumerate(layout[::6]):
                for direction, j in enumerate((1, 3)):
                    key = (case, cycle, control, direction)
                    need(key in lookup, "unknown chronological record")
                    trial = lookup.pop(key)
                    same(trial["slot"], slot)
                    entry = group["records"][6 * slot + j]
                    limits = ledger(entry, trial)
                    rows.append(
                        {
                            "case": case,
                            "cycle": cycle,
                            "control": control,
                            "direction": direction,
                            "wall_ns": trial["elapsed"]["wall"][1],
                            "limits": limits,
                            **requirement(trial, limits),
                        }
                    )
    need(not lookup and len(rows) == 384, "incomplete comparison")
    views = {
        name: {
            k: summaries([v for v in rows if v["control"] == k and v["case"] in ids])
            for k in study.CONTROLS
        }
        for name, ids in study.VIEWS.items()
    }
    return {
        "source": sha(encode(series)),
        "series": sha(encode(rows)),
        "assumption": "single_region_zero_or_variable_cost_others_fixed",
        "scope": "observed_time_envelopes_only",
        "views": views,
        "adopt": False,
        "training_labels": 0,
        "cause_confirmed": False,
        "hardware_limit": False,
        "g2": False,
        "usd": 0,
    }, rows
