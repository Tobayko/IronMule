"""Check calibration on held matrices, then challenge it on complete worker times."""

from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_fork_capture as capture

worker, model, plan = capture.worker, capture.model, capture.plan
p, need = plan.p, plan.need


def average(rows):
    need(
        rows and all(r.keys() == rows[0].keys() for r in rows),
        "empty or inconsistent scores",
    )
    return {k: fmean(r[k] for r in rows) for k in rows[0]}


def score(weights, record):
    rows = []
    for n, method, _, _, samples in record["events"]:
        if method == "P":
            continue
        target = model.target(samples)
        forecast = weights["ratios"].get(str(n), dict.fromkeys(model.METHODS, 0.0))
        best = min(target.values())
        rows.append(
            {
                "mae": fmean(abs(target[k] - forecast[k]) for k in "MV"),
                "zero": fmean(abs(target[k]) for k in "MV"),
                "dream": target[model.choose("D", n, weights)] - best,
                "fixed": target[weights["fixed"]] - best,
                "grid": target["S"] - best,
                "uniform": fmean(v - best for v in target.values()),
            }
        )
    return average(rows)


def contrast(candidate, stock, at, bt):
    onset = next(
        (i for i, ev in enumerate(candidate["events"]) if ev[1] in ("M", "V")), None
    )
    total = at["latest_end"] - bt["latest_end"]
    before = after = None
    if onset is not None:
        before = candidate["events"][onset][2] - stock["events"][onset][2]
        after = total - before
    clocks = [
        {k: r[k] - bt["jobs"][j][k] for k in ("first", "end")}
        for j, r in at["jobs"].items()
    ]
    long = [k for k in at["jobs"] if k.split(".")[1] == "55"]
    need(len(long) == 5 and at["tokens"] == bt["tokens"] == 47, "wrong long cohort")
    return {
        "first_worse": sum(r["first"] > 0 for r in clocks),
        "end_worse": sum(r["end"] > 0 for r in clocks),
        "no_loss": all(max(r.values()) <= 0 for r in clocks) and at["tps"] >= bt["tps"],
        "total_delta": total,
        "long_delta": max(at["jobs"][k]["end"] for k in long)
        - max(bt["jobs"][k]["end"] for k in long),
        "pre_delta": before,
        "after_delta": after,
        "masked": after is not None and after > 0 >= total,
    }


def summarize(record, metrics):
    calls = [(n, k, d, e) for n, k, d, e, _ in record["events"] if k != "P"]
    changed = [d for _, k, d, _ in calls if k != "S"]
    boundary = changed[0] if changed else None
    jobs = metrics["jobs"]
    return {
        "eligible": len(calls),
        "changed": len(changed),
        "read_ns": sum(e - d for _, _, d, e in calls),
        "getters": sum(n if k == "S" else 1 for n, k, _, _ in calls),
        "first_intervention": boundary,
        "first_already_seen": sum(j["first"] <= boundary for j in jobs.values())
        if changed
        else None,
        "end_before_intervention": sum(j["end"] <= boundary for j in jobs.values())
        if changed
        else None,
        "long_end": max(r["end"] for k, r in jobs.items() if k.split(".")[1] == "55"),
        **{k: metrics[k] for k in ("latest_first", "latest_end", "tokens", "tps")},
    }


def review(data, serial):
    plan.verify(serial)
    need(
        set(data) == {"scope", "train", "fit", "shadow", "held", *p.plan.DENY}
        and all(data[k] is False for k in p.plan.DENY)
        and data["scope"] == sha(encode(capture.mandate())),
        "unbound capture",
    )
    need(
        sha(encode(data["train"][0]) + b"\n") == capture.INTERRUPTION["0-16-Q.json"],
        "replaced first wave",
    )
    for spec, row in zip(plan.TRAIN, data["train"], strict=True):
        worker.verify(row, (*spec, "Q"), serial, None, row["wave"])
    weights = model.fit(data["train"])
    need(encode(weights) == encode(data["fit"]), "changed forecasts")
    trials = []
    for spec, order, shadow, block in zip(
        plan.HELD, model.SCHEDULE, data["shadow"], data["held"], strict=True
    ):
        ref = shadow["wave"]
        worker.verify(shadow, (*spec, "Q"), serial, weights, ref)
        metrics = {
            arm: worker.verify(r, (*spec, arm), serial, weights, ref)
            for arm, r in zip(order, block, strict=True)
        }
        arms = {r["arm"]: r for r in block}
        effects = {
            x + y: contrast(arms[x], arms[y], metrics[x], metrics[y])
            for x in "MVD"
            for y in "AX"
        }
        trials.append(
            {
                "panel": spec[0],
                "lead": spec[1],
                "selector": score(weights, shadow),
                "effects": effects,
                "workers": {a: summarize(arms[a], m) for a, m in metrics.items()},
            }
        )
    scores = average([r["selector"] for r in trials])
    success = scores["mae"] < scores["zero"] and scores["dream"] < min(
        scores[k] for k in ("fixed", "grid", "uniform")
    )
    counts = {
        a: sum(
            all(
                row["effects"][a + b]["no_loss"]
                and row["effects"][a + b]["after_delta"] is not None
                and row["effects"][a + b]["after_delta"] <= 0
                for b in "AX"
            )
            for row in trials
        )
        for a in "MVD"
    }
    lesson = {
        "forecast_better": scores["mae"] < scores["zero"],
        "all_baselines_beaten": success,
        "held_blocks_without_loss": counts,
        "joint_success": success and counts["D"] == 4,
        "retire": True,
        "selection_prior": None,
        "first_token_credit": False,
        "scope": "isolated-cpu-greedy",
        "causal_service_proof": False,
        **p.plan.DENY,
    }
    return {"scores": scores, "blocks": trials, "lesson": lesson}
