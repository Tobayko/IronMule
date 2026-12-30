"""Reconstruct negative controls and test frozen, prior-only forecasts."""

from collections import Counter
from statistics import fmean, median

from ironmule._experience_store import encode, sha

from . import dream_noise as plan

grade = plan.trial.native.grade
need = plan.need
PIN = "a0bde49d40c632acf761c20180f24b09aa0515721928dd4f663b06d5b7bd3555"


def _sample(sample, outer):
    need(
        type(sample) is dict
        and set(sample)
        == {
            "duration_ns",
            "process_ns",
            "ru_nvcsw",
            "ru_nivcsw",
            "ru_majflt",
            "ru_minflt",
        }
        and all(type(v) is int and v >= 0 for v in sample.values())
        and 0 < sample["duration_ns"] < outer
        and sample["process_ns"] > 0,
        "invalid process measurement",
    )


def _event(row, expected, tok, seen):
    seed, lead, order = expected
    tasks = plan.tasks(seed)
    ids = [plan.trace.render(tok, t) for t in tasks]
    need(
        [len(t) for t in ids] == [55, 26]
        and encode(row)
        == encode(
            {
                "seed": seed,
                "lead": lead,
                "order": order,
                "runs": row["runs"],
                "prompts": [sha(encode(t)) for t in ids],
            }
        ),
        "task schedule",
    )
    arms = {}
    meters = {}
    for run, key in zip(row["runs"], order, strict=True):
        need(run["arm"] == key and run["ns"] <= plan.trial.LIMIT_NS, "arm or slot")
        raw = dict(run)
        meter = raw.pop("meter")
        stats = grade.run_stats(raw, key, lead, tasks, tok, {})
        need(stats["trace"] not in seen, "copied clock")
        seen.add(stats["trace"])
        if key == "D":
            need(meter is None, "direct measurement")
        else:
            _sample(meter, stats["first_call_ns"][lead])
            meters[key] = meter
        arms[key] = stats
    clocks = {k: v["clock"]["first" + plan.trial.WIDTHS[lead]] for k, v in arms.items()}
    fast, slow = sorted(("A", "X"), key=clocks.get)
    comparison = grade.contrast(
        {"A": arms["A"], "B": arms["P"], "X": arms["X"]}, arms["D"]
    )
    return {
        "seed": seed,
        "lead": lead,
        "losses": comparison["losses"],
        "correct": sum(sum(a["correct"]) for a in arms.values()),
        "matched": len({v["reply"] for v in arms.values()}) == 1,
        "loss": int(clocks["P"] > clocks[fast]),
        "tie": len(set(clocks.values())) < 3,
        "margin": (clocks[slow] - clocks[fast]) / (clocks[slow] + clocks[fast]),
        "instrumented_ratio": median(clocks[k] for k in "APX") / clocks["D"],
        "bracket_ns": [
            arms[k]["first_call_ns"][lead] - meters[k]["duration_ns"] for k in "APX"
        ],
        "cpu_delta_ns": meters[slow]["process_ns"] - meters[fast]["process_ns"],
        "involuntary_delta": meters[slow]["ru_nivcsw"] - meters[fast]["ru_nivcsw"],
        "voluntary_delta": meters[slow]["ru_nvcsw"] - meters[fast]["ru_nvcsw"],
        "major_faults": sum(m["ru_majflt"] for m in meters.values()),
        "minor_faults": sum(m["ru_minflt"] for m in meters.values()),
    }


def _skill(rows, forecasts):
    per_lead = {}
    for lead, width in enumerate(plan.trial.WIDTHS):
        group = [r for r in rows if r["lead"] == lead]
        need([r["seed"] for r in group] == list(plan.SEEDS), "test coverage")
        scores = {}
        for error, y, key, baseline, power in (
            ("margin_mae", "margin", "margin", 0, 1),
            ("loss_brier", "loss", "loss_probability", 2 / 3, 2),
        ):
            predictions = {
                "by_lead": forecasts[width][key],
                "pooled": forecasts["pooled"][key],
                "simple": baseline,
            }

            def score(skip, predictions=predictions, y=y, power=power, group=group):
                return {
                    model: fmean(
                        abs(row[y] - p) ** power for row in group if row["seed"] != skip
                    )
                    for model, p in predictions.items()
                }

            scores[error] = {
                "full": score(None),
                "wins_after_every_omission": all(
                    values["by_lead"] < min(values["simple"], values["pooled"])
                    for values in (score(k) for k in (None, *plan.SEEDS))
                ),
            }
        per_lead[width] = {
            "losses": sum(r["loss"] for r in group),
            "ties": sum(r["tie"] for r in group),
            "median_margin": median(r["margin"] for r in group),
            "median_instrumented_ratio": median(r["instrumented_ratio"] for r in group),
            **scores,
        }
    return per_lead


def analyze(rows, forecasts):
    by_lead = _skill(rows, forecasts)
    losses = Counter(k for r in rows for k in r["losses"])
    valid = all(not r["tie"] and r["matched"] and r["correct"] == 8 for r in rows)
    keep = {
        metric: valid
        and all(l[metric]["wins_after_every_omission"] for l in by_lead.values())
        for metric in ("loss_brier", "margin_mae")
    }
    return {
        "by_lead": by_lead,
        "more_research_only": keep,
        "correct": sum(r["correct"] for r in rows),
        "answers": len(rows) * 8,
        "matched_blocks": sum(r["matched"] for r in rows),
        "passed": sum(not r["losses"] for r in rows),
        "losses": dict(losses),
        "median_bracket_ns": median(t for r in rows for t in r["bracket_ns"]),
        "major_faults": sum(r["major_faults"] for r in rows),
        "slower_control_more_cpu": sum(r["cpu_delta_ns"] > 0 for r in rows),
        "slower_control_more_preemptions": sum(
            r["involuntary_delta"] > 0 for r in rows
        ),
        "evidence": rows,
        "repeat": False,
        "cause_proven": False,
        **plan.DENY,
    }


def regrade(data, design, tok):
    digest = plan.trace.build.LIBS["ggml-cpu"]
    need(
        encode(data)
        == encode(
            {
                **grade.header(data, digest),
                "negative": data["negative"],
                "rows": data["rows"],
                "plan": sha(encode(design)),
            }
        )
        and len(data["negative"]) == 2
        and len(set(data["negative"])) == 1
        and all(type(t) is int and 0 <= t < tok.n_vocab for t in data["negative"]),
        "stock header",
    )
    seen = set()
    rows = [
        _event(row, expected, tok, seen)
        for row, expected in zip(data["rows"], plan.schedule(), strict=True)
    ]
    return analyze(rows, design["forecast"])
