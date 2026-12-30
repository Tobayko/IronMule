"""Independent first-pick, dispatch, byte identity and timing checks for CPU."""

from statistics import fmean, median

from ironmule._experience_store import encode, sha

from . import dream_lanes_review as clocks
from . import dream_native_pair as pair
from . import dream_native_profile as trace

need = trace.need


def header(record, digest):
    cores = record["cores"]
    need(
        len(cores) == 2
        and all(type(v) is int and v >= 0 for v in cores)
        and cores[0] < cores[1],
        "core identity",
    )
    return {
        "model": trace.probe.MODEL,
        "cores": cores,
        "native": {
            "llama_backend_init": trace.build.LIBS["llama"],
            "ggml_backend_reg_count": trace.build.LIBS["ggml"],
            "ggml_init": trace.build.LIBS["ggml-base"],
            "backend/CPU": digest,
        },
        **trace.DENY,
    }


def run_stats(run, arm, lead, tasks, tok, design):
    need(
        run["arm"] == arm and encode(run["decode_hits"]) == b"0", "run or decode route"
    )
    hits = [design["calls"][k] if arm == "B" else 0 for k in ("55", "26")]
    need(encode(run["hits"]) == encode(hits), "actual native invocations")
    # All arms have the same topology, including candidate and independent oracle.
    base = {k: v for k, v in run.items() if k not in ("hits", "decode_hits")}
    output = clocks._audit({**base, "arm": "A"}, "A", lead, tasks, tok)
    output["first_call_ns"] = [q[0][1] - q[0][0] for q in run["calls"]]
    output["hits"] = hits
    return output


def contrast(arms, oracle):
    a, b, x = (arms[v] for v in "ABX")
    losses = []
    for metric in clocks.METRICS:
        if b["clock"][metric] > min(a["clock"][metric], x["clock"][metric]):
            losses.append(metric)
    if not any(
        b["clock"][k] < min(a["clock"][k], x["clock"][k])
        for k in ("first55", "first26")
    ):
        losses.append("no_ttft_gain")
    if any(
        b["tokens"] * c["clock"]["elapsed"] < c["tokens"] * b["clock"]["elapsed"]
        for c in (a, x)
    ):
        losses.append("throughput")
    if not all(all(v["correct"]) for v in (a, b, x, oracle)):
        losses.append("accuracy")
    if any(v["reply"] != oracle["reply"] for v in (a, b, x)):
        losses.append("oracle")
    ratios = {
        k: b["clock"][k] / min(a["clock"][k], x["clock"][k]) for k in clocks.METRICS
    }
    for i, k in enumerate(("55", "26")):
        ratios["call" + k] = b["first_call_ns"][i] / min(
            a["first_call_ns"][i], x["first_call_ns"][i]
        )
    return {"losses": losses, "ratios": ratios}


def grade(design, reference, candidate, digest, tok):
    need(
        reference["cores"] == candidate["cores"]
        and type(reference["negative_pick"]) is int
        and 0 <= reference["negative_pick"] < tok.n_vocab,
        "negative sentinel",
    )
    seen = set()
    expected = {}
    cells = []
    outputs = []
    for data, real, key, blocks in (
        (
            reference,
            False,
            trace.build.LIBS["ggml-cpu"],
            [(s, 0, "R") for s in pair.SEEDS],
        ),
        (candidate, True, digest, pair.blocks()),
    ):
        need(
            encode(data)
            == encode(
                {
                    **header(data, key),
                    "plan": sha(encode(design)),
                    "negative_pick": reference["negative_pick"],
                    "rows": data["rows"],
                }
            ),
            "different worker",
        )
        for r, (seed, lead, order) in zip(data["rows"], blocks, strict=True):
            tasks = pair.tasks(seed)
            ids = [trace.render(tok, t) for t in tasks]
            signatures = [sha(encode(x)) for x in ids]
            need(
                list(map(len, ids)) == [55, 26]
                and encode(r)
                == encode(
                    {
                        "seed": seed,
                        "lead": lead,
                        "order": order,
                        "prompts": signatures,
                        "runs": r["runs"],
                    }
                ),
                "workload or order",
            )
            arms = {
                a: run_stats(run, a, lead, tasks, tok, design)
                for a, run in zip(order, r["runs"], strict=True)
            }
            for record in arms.values():
                need(record["trace"] not in seen, "reused execution trace")
                seen.add(record["trace"])
                outputs.append(record)
            if not real:
                expected[seed] = arms["R"]
            else:
                cells.append(
                    {
                        "seed": seed,
                        "lead": lead,
                        "order": order,
                        "arms": arms,
                        **contrast(arms, expected[seed]),
                    }
                )
    return summarize(design, cells, outputs)


def summarize(design, cells, outputs):
    need(
        [(c["seed"], c["lead"], c["order"]) for c in cells] == pair.blocks(),
        "incomplete",
    )
    ratios = {}
    for lead in (0, 1):
        group = [c for c in cells if c["lead"] == lead]
        ratios[str((55, 26)[lead])] = {
            k: median(c["ratios"][k] for c in group) for k in cells[0]["ratios"]
        }
    calibration = {}
    for k, target in design["predicted_call_ratios"].items():
        values = [c["ratios"]["call" + k] for c in cells]
        calibration[k] = {
            "forecast": target,
            "median": median(values),
            "better": sum(v < 1 for v in values),
            "absolute_error": fmean(abs(v - target) for v in values),
            "no_change_error": fmean(abs(v - 1) for v in values),
        }
    vetoes = {
        reason: sum(reason in c["losses"] for c in cells)
        for reason in sorted({v for c in cells for v in c["losses"]})
    }
    return {
        "outcome": "reject" if vetoes else "further_study_only",
        "vetoes": vetoes,
        "passing_cells": sum(not c["losses"] for c in cells),
        "answers": len(outputs) * 2,
        "correct": sum(sum(r["correct"]) for r in outputs),
        "tokens": sum(r["tokens"] for r in outputs),
        "hits": sum(sum(r["hits"]) for r in outputs),
        "median_ratios_by_lead": ratios,
        "calibration": calibration,
        "cells": cells,
        "remaining": 0,
        **trace.DENY,
    }


def lessons(design, reference, candidate, report, tok):
    """Distinguish model errors from candidate-specific changes. Keep both vetoes."""
    oracle = {r["seed"]: r["runs"][0]["tokens"] for r in reference["rows"]}
    totals = {"inherited_wrong": 0, "new_wrong": 0, "changed": 0, "reference_wrong": 0}
    shared = {}
    for seed, ids in oracle.items():
        for task, out in zip(pair.tasks(seed), ids, strict=True):
            if out[-1] not in tok.eos_token_ids or not task.grade(tok.decode(out[:-1])):
                totals["reference_wrong"] += 1
                shared.setdefault(task.key.split(":")[-1], []).append(seed)
    for r in candidate["rows"]:
        for run in r["runs"]:
            for task, out, parent in zip(
                pair.tasks(r["seed"]), run["tokens"], oracle[r["seed"]], strict=True
            ):
                changed = parent != out
                totals["changed"] += int(changed)
                if out[-1] not in tok.eos_token_ids or not task.grade(
                    tok.decode(out[:-1])
                ):
                    totals["new_wrong" if changed else "inherited_wrong"] += 1
    need(
        sum(totals[k] for k in ("inherited_wrong", "new_wrong", "reference_wrong"))
        == report["answers"] - report["correct"],
        "accuracy decomposition",
    )
    carried = [
        k
        for k, v in report["calibration"].items()
        if v["absolute_error"] < v["no_change_error"] and v["median"] < 1
    ]
    return {
        "plan": sha(encode(design)),
        "error_counts": totals,
        "failed_reference_cases": shared,
        "call_signals_with_lower_error": carried,
        "do_not_repeat": True,
        "parent_answer_check_required": True,
        "fresh_holdout_required": True,
        "next_experiment": "one_shape_only"
        if len(carried) == 1 and report["vetoes"]
        else "profile_again_on_new_evidence",
        **trace.DENY,
    }
