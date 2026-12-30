"""Rebind cold calls, paired work, thread traces and a precommitted transfer."""

from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_delta as plan
from . import dream_delta_gpu as gpu
from . import dream_prompt_review as audit

need, p = plan.need, plan.p


def checkpoints(raw, events):
    need(len(raw["waves"]) == 24, "wave count")
    items = [("reference", raw["reference"])]
    for i, w in enumerate(raw["waves"]):
        if i == 8:
            items.append(("forecast", raw["forecast"]))
        items.append((f"wave-{i + 1:02}", w))
    items.append(("complete", {"raw": sha(encode(raw))}))
    last = 0
    for (name, t, pin), (key, value) in zip(events, items, strict=True):
        need(
            type(t) is int
            and last < t
            and key == name
            and sha(encode(value) + b"\n") == pin,
            "changed or reordered checkpoint",
        )
        last = t


def regrade(raw, design, tok):
    expected = {
        **audit.library.header(raw, plan.trace.BINARY),
        "plan": sha(encode(design)),
        **{k: raw[k] for k in ("waves", "reference", "forecast")},
    }
    need(
        encode(raw) == encode(expected)
        and p.identity(plan.tasks()) == design["enrollment"],
        "header",
    )
    refs = {}
    for task, (key, digest, ids, reason, verdict) in zip(
        plan.tasks(), raw["reference"], strict=True
    ):
        need(
            task.key == key
            and digest == sha(encode(p.render(tok, task)))
            and verdict == p.quality(tok, task, ids, reason) == "correct",
            "reference drift",
        )
        refs[key] = ids
    sequence = [
        (i, w, d, a, pin) for i, w, d, arms, pin in design["schedule"] for a in arms
    ]
    results = []
    for wave, (i, w, d, a, pin) in zip(raw["waves"], sequence, strict=True):
        tasks = plan.panel(i, w, d)
        ids = {t.key: p.render(tok, t) for t in tasks}
        need(
            p.identity(tasks) == pin
            and set(wave) == audit.FIELDS
            and encode([wave[k] for k in ("index", "width", "direction", "arm")])
            == encode([i, w, d, a]),
            "trial identity",
        )
        stats = audit.proof.validate(wave, ids, a == "P")
        need(wave["boundary"] < wave["calls"][3][1], "late call")
        # Use the prior job checks on the identical serial/joint layout only.
        # Keep profiling out of stock timing results. Native calls are checked above.
        layout = "J" if a == "P" else "S"
        jobs = audit.validate_wave(
            {**wave, "arm": layout, "calls": [], "profile": []},
            (i, w, d, layout),
            ids,
            refs,
            design,
        )
        need("errors" not in jobs, "changed response")
        results.append(
            {
                "cell": [i, w, d, a],
                "calls": stats["calls"],
                "operators": plan.calls(wave),
            }
        )
    need(len(results) == 24, "incomplete wave set")
    return {
        "runs": results,
        "references": len(refs),
        "answers": 8 * len(results),
        "calls": sum(r["calls"] for r in results),
        **plan.DENY,
    }


def comparison(single, pair):
    first = single[0]
    serial = {k: sum(r[k] for r in single) for k in first}
    return {
        "joint_cpu_vs_first": pair["cpu_ns"] / first["cpu_ns"],
        "joint_cpu_vs_sum": pair["cpu_ns"] / serial["cpu_ns"],
        "joint_span_vs_first": pair["span_ns"] / first["span_ns"],
        "joint_span_vs_sum": pair["span_ns"] / serial["span_ns"],
        "extra_span_ns": pair["span_ns"] - first["span_ns"],
        "extra_cpu_ns": pair["cpu_ns"] - first["cpu_ns"],
        "extra_skew_ns": pair["skew_ns"] - first["skew_ns"],
        "joint_allocation": {
            k: pair[k] / (2 * pair["span_ns"])
            for k in ("cpu_ns", "entry_ns", "busy_ns", "sync_ns", "skew_ns")
        },
        "cpu_dominates_joint": pair["cpu_ns"] > pair["span_ns"],
        "joint_more_cpu_than_first": pair["cpu_ns"] > first["cpu_ns"],
    }


def diagnose(raw, design):
    waves = raw["waves"]
    need(len(waves) == 24, "diagnostic size")
    fit = plan.fit(waves[:8], design)
    need(encode(fit) == encode(raw["forecast"]), "changed prediction")
    holdout = [plan.targets(waves[8 * i : 8 * i + 8], i, design) for i in [1, 2]]
    losses = {
        name: fmean(
            abs(prediction[w] - observed)
            for panel in holdout
            for w, y in panel.items()
            for observed in y
        )
        for name, prediction in fit["models"].items()
    }
    keep = all(losses["adaptive"] < x for k, x in losses.items() if k != "adaptive")
    groups = {
        (w["index"], w["width"], w["direction"], w["arm"]): plan.calls(w) for w in waves
    }
    rows = []
    for i, w, d, _, _ in design["schedule"]:
        (pair,) = groups[i, w, d, "P"]
        rows.append(
            {
                "index": i,
                "width": w,
                "direction": d,
                **comparison(groups[i, w, d, "R"], pair),
            }
        )
    summary = {
        k: sum(r[k] for r in rows)
        for k in ("cpu_dominates_joint", "joint_more_cpu_than_first")
    }
    compute = all(v == 12 for v in summary.values())
    return {
        "rows": rows,
        "support": summary,
        "mae": losses,
        "holdout": holdout,
        "retire_gain": not keep,
        "forecast": fit,
        "next": "ablate_row_locality" if compute else "investigate_worker_skew",
        "gpu": gpu.analyze(),
        "new_gpu": False,
        "causal_proof": False,
        "rank_update": False,
        **plan.DENY,
    }
