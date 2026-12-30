"""Confront three predictions with all counterexamples, no promotion or retraining."""

from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_ready as p
from . import dream_ready_plan as plan

need = p.need
STAGES = ("queue", "adapter", "engine", "egress")


def summarize(rows):
    return {
        k: median(r[k] for r in rows)
        for k in (*STAGES, "shared_start", "ttft", "last", "done")
    }


def diagnose(report, design):
    need(
        not report["repeat"] and not any(report[k] or design[k] for k in p.DENY),
        "unsafe trial",
    )
    out = {
        "raw_assessment": sha(encode(report)),
        "forecast": design["forecast"],
        "repeat": False,
        "change_watcher": False,
        "rank_change": False,
        "generalizes": False,
        "require_fresh_qualification": True,
        **p.DENY,
    }
    if report["stopped"]:
        return {
            **out,
            "next": "diagnose_quality",
            "tested": False,
            "reason": report["stopped"],
        }
    rows = report["reports"]
    need(
        [(r["load"], r["direction"], r["arm"]) for r in rows]
        == [(n, d, k) for n, d, arms, _ in plan.schedule() for k in arms]
        and report["reference"] == 18
        and not report["reference_errors"]
        and report["http"] == 272
        and all(not row["errors"] for row in rows),
        "incomplete panel",
    )
    index = {(r["load"], r["direction"], r["arm"]): r for r in rows}
    pairs = []
    for d in (0, 1):
        for arm in "AFSX":
            a = index["all", d, arm]
            b = index["late", d, arm]
            pairs.append(
                {
                    "direction": d,
                    "arm": arm,
                    "delta": b["median_adapter"] - a["median_adapter"],
                    "pair_change": b["pairs"] - a["pairs"],
                }
            )
    splits = []
    lengths = []
    for name in ("all", "late"):
        for d in (0, 1):
            arms = {arm: index[name, d, arm] for arm in "AFSX"}
            f = arms["F"]
            s = arms["S"]
            need(s["pairs"] == 0, "split intervention")
            x = {k: r["last_first55"] for k, r in arms.items()}
            splits.append(
                {
                    "load": name,
                    "direction": d,
                    "pairs": f["pairs"],
                    "exposed": min(arms[k]["pairs"] for k in "AFX") > 0,
                    "delta": x["S"] - x["F"],
                    "later_than_all": x["S"] > max(x[k] for k in "AFX"),
                    "control_gap": abs(x["A"] - x["X"]),
                    "above_gap": x["S"] - x["F"] > abs(x["A"] - x["X"]),
                }
            )
            for k, r in arms.items():
                for width in (26, 55):
                    times = [
                        [
                            c["last"]
                            for c in r["clocks"]
                            if c["width"] == width and c["digits"] == n
                        ]
                        for n in (1, 5)
                    ]
                    need([len(t) for t in times] == [4, 4], "digit strata")
                    lengths.append(
                        {
                            "load": name,
                            "arm": k,
                            "direction": d,
                            "width": width,
                            "delta": median(times[1]) - median(times[0]),
                        }
                    )
    checks = {
        "late_increases_dispatch_to_admit": [r["delta"] > 0 for r in pairs],
        "split_delays_first55": [r["exposed"] and r["later_than_all"] for r in splits],
        "longer_answers_finish_later": [r["delta"] > 0 for r in lengths],
    }
    need(
        set(checks) == set(out["forecast"])
        and all(v is True for v in out["forecast"].values()),
        "forecast drift",
    )
    summary = {
        k: {"supported": sum(v), "tested": len(v), "survived": all(v)}
        for k, v in checks.items()
    }
    stages = {}
    # Only the two controls. Never combine per-stage medians into a wall time.
    for load in ("all", "late", "pair"):
        for late in (False, True) if load == "late" else (False,):
            records = [
                c
                for r in rows
                if r["load"] == load and r["arm"] in "AX"
                for c in r["clocks"]
                if c["late"] == late
            ]
            need(
                all(sum(c[k] for k in STAGES) <= c["ttft"] for c in records),
                "double counted stage",
            )
            stages[load + ("_followers" if late else "")] = summarize(records)
    slowest = [
        max(
            (r for r in index["late", d, k]["clocks"] if r["late"]),
            key=lambda c: c["ttft"],
        )
        for d in (0, 1)
        for k in "AX"
    ]
    drivers = [max(STAGES, key=c.get) for c in slowest]
    return {
        **out,
        "tested": True,
        "checks": summary,
        "dispatch": pairs,
        "splits": splits,
        "digits": lengths,
        "controls_ns": stages,
        "late_drivers": drivers,
        "next": "trace_" + drivers[0] + "_without_changing_order"
        if len(set(drivers)) == 1
        else "disambiguate_arrival_and_engine_wait",
        "no_causal_claim": True,
    }
