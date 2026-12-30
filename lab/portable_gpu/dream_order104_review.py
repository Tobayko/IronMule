"""One-factor ablation of delayed prefill order on a CPU model excerpt."""

from statistics import median

from ironmule import order_feedback
from ironmule._experience_store import encode, sha

from . import dream_order104_study as study
from . import dream_order104_trace as trace
from .dream_match import need

worker = study.worker


def _groups(rows):
    groups = {**worker.panel.SUBSETS, **{f"job_{i}": [i] for i in range(16)}}
    values = {k: [] for k in (*groups, "wave")}
    for row in rows:
        jobs = row["jobs"]
        for name, members in groups.items():
            values[name].append(
                [
                    max(
                        jobs[j][k] - (row["release"] if j >= 10 else 0) for j in members
                    )
                    for k in (0, 1)
                ]
            )
        values["wave"].append([max(j[0] for j in jobs), row["end"]])
    return {k: order_feedback.compare(v) for k, v in values.items()}


def independent_view(groups):
    return {
        k: {
            "values": g["values"],
            "checks": [
                {field: c[field] for field in ("paired", "placebo", "separated")}
                for c in g["checks"]
            ],
        }
        for k, g in groups.items()
        if not k.startswith("job_")
    }


def _costs(controls):
    # Work in original A order. Enumerate within each placebo wave so no
    # fictitious mix of durations determines the fixed-work bound.
    durations = [[c["stop"] - c["start"] for c in r["calls"][7:12]] for r in controls]
    bounds = [order_feedback.serial_bound(row) for row in durations]
    need(all(b == bounds[0] for b in bounds), "inconsistent order bound")
    medians = [median(column) for column in zip(*durations, strict=True)]
    return {
        "fixed_work": bounds[0],
        "waves": len(controls),
        "median_ns": medians,
        "slots": [c["slots"] for c in controls[0]["calls"][7:12]],
        "largest_call": max(range(len(medians)), key=medians.__getitem__),
    }


def assess(rows, inputs, prediction, log):
    trace.validate(rows, inputs)
    need(encode(worker.estimate(rows[:8])) == encode(prediction), "changed prediction")
    lines = [f"{r['i']} {r['arm']} {len(r['calls'])} {r['ordered']}" for r in rows]
    lines.insert(8, "forecast " + sha(encode(prediction)))
    need(log == ("\n".join(lines) + "\n").encode(), "forecast boundary")
    groups = _groups(rows)
    checks = {k: g["checks"] for k, g in groups.items()}
    forecasts = {
        name: order_feedback.prediction_error(
            checks["wave"][1] if name == "wave_end" else checks[name][0],
            prediction[name],
        )
        for name in ("late26", "late55", "late", "wave_end")
    }
    delayed = [
        i for i in range(16) if any(c["worst_loss"] > 0 for c in checks[f"job_{i}"])
    ]
    harmed = [i for i in range(16) if checks[f"job_{i}"][0]["harm"]]
    tradeoff = checks["late26"][0]["separated"] and checks["late55"][0]["harm"]
    return {
        "groups": groups,
        "forecasts": forecasts,
        "work": _costs(rows[:8]),
        "any_possible_loss": delayed,
        "first_token_harm": harmed,
        "tradeoff": tradeoff,
        "veto": bool(delayed or groups["wave"]["unresolved"]),
        "device_effect": None,
        "causal_proof": False,
        **study.p.plan.DENY,
    }


def followup(result):
    work = result["work"]
    target = work["slots"][work["largest_call"]]
    # Both jobs must exhibit the adverse effect individually. Otherwise
    # retain uncertainty and forbid automatic retries.
    supported = (
        result["tradeoff"]
        and target == [14, 15]
        and all(worker.panel.SLOTS[x] in result["first_token_harm"] for x in target)
        and all(
            result["forecasts"][k]["direction_supported"] for k in ("late26", "late55")
        )
    )
    return {
        "next": "profile_paired_prefill_work" if supported else "stop_unresolved",
        "slots": target if supported else [],
        "fixed_order": "A",
        "fresh_inputs": True,
        "single_factor": "paired_prefill_implementation" if supported else None,
        "allow_order_only": False,
        "repeat": False,
        "max_proposals": int(supported),
        **study.p.plan.DENY,
    }
