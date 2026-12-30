"""Reconstruct native calls and admissibility independently from the producer."""

from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_lanes as plan
from . import pair_first_worker as probe
from . import paired_35b, training_history

need = plan.require
METRICS = ("first55", "first26", "done55", "done26", "elapsed")


def _natural(n):
    return type(n) is int and n > 0


def _audit(run, arm, lead, tasks, tokenizer):
    need(
        run.keys() == {"arm", "tokens", "ns", "calls"}
        and run["arm"] == arm
        and _natural(run["ns"]),
        "arm",
    )
    spans = run["calls"]
    outputs = run["tokens"]
    stops = set(tokenizer.eos_token_ids)
    correct = []
    for task, tokens, track in zip(tasks, outputs, spans, strict=True):
        need(
            type(tokens) is list
            and 2 <= len(tokens) == len(track) <= task.limit
            and all(type(t) is int and 0 <= t < tokenizer.n_vocab for t in tokens)
            and not stops.intersection(tokens[:-1])
            and (tokens[-1] in stops or len(tokens) == task.limit),
            "truncation",
        )
        correct.append(
            bool(tokens[-1] in stops and task.grade(tokenizer.decode(tokens[:-1])))
        )
        need(
            all(_natural(s) and _natural(e) and s < e < run["ns"] for s, e in track),
            "clock",
        )
    overlap = [0, 0]
    prev = 0
    for step in range(max(map(len, spans))):
        group = [spans[i][step] for i in (lead, 1 - lead) if len(spans[i]) > step]
        need(prev < min(t[0] for t in group), "step barrier")
        prev = max(t[1] for t in group)
        if len(group) == 2:
            x, y = group
            k = int(step != 0)
            if arm in plan.CONTROL and k:
                need(x == y, "missing joint decode")
            elif plan.FACTORS.get(arm, (0, 0))[k]:
                need(x != y, "copied timestamps")
                overlap[k] += max(0, min(x[1], y[1]) - max(x[0], y[0]))
            else:
                need(x[1] < y[0], "serial execution")
    times = [t[0][1] for t in spans] + [t[-1][1] for t in spans] + [run["ns"]]
    return {
        "correct": correct,
        "tokens": sum(map(len, outputs)),
        "reply": sha(encode(outputs)),
        "trace": sha(encode(spans)),
        "overlap_ns": overlap,
        "clock": dict(zip(METRICS, times, strict=True)),
    }


def contrast(arms, arm):
    obs = arms[arm]
    base = [arms[k] for k in plan.CONTROL]
    ratios = {k: obs["clock"][k] / min(c["clock"][k] for c in base) for k in METRICS}
    # Require identical token counts and IDs even for alternate valid answers.
    losses = [k for k in METRICS if any(obs["clock"][k] > c["clock"][k] for c in base)]
    if not all(all(x["correct"]) for x in [obs, *base]):
        losses.append("accuracy")
    if any(c["reply"] != obs["reply"] for c in base):
        losses.append("answer")
    if any(
        obs["tokens"] * c["clock"]["elapsed"] < c["tokens"] * obs["clock"]["elapsed"]
        for c in base
    ):
        losses.append("throughput")
    if any(
        enabled and not duration
        for enabled, duration in zip(plan.FACTORS[arm], obs["overlap_ns"], strict=True)
    ):
        losses.append("unobserved_parallelism")
    if not any(ratios[k] < 1 for k in ("first55", "first26")):
        losses.append("no_ttft_gain")
    return {"ratios": ratios, "losses": losses}


def grade(raw, seeds, native, tokenizer):
    need(type(raw) is bytes and 0 < len(raw) < 1 << 20, "size")
    data = training_history._json(raw)
    cores = data["cores"]
    header = {"cores": cores, "native": native, "model": probe.MODEL, **plan.DENY}
    need(
        raw == encode({**header, "rows": data["rows"]}) + b"\n"
        and native.keys() == probe.CPU_LIBS
        and len(cores) == 2
        and all(type(n) is int and n >= 0 for n in cores)
        and cores[0] < cores[1],
        "backend",
    )
    result = []
    for row, (seed, lead, order) in zip(data["rows"], plan.blocks(seeds), strict=True):
        tasks = paired_35b._workload(seed)[1][-1]
        ids = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": t.prompt}],
                add_generation_prompt=True,
                tokenize=True,
                enable_thinking=False,
            )
            for t in tasks
        ]
        need(
            list(map(len, ids)) == [55, 26]
            and encode(row)
            == encode(
                {
                    "seed": seed,
                    "lead": lead,
                    "order": order,
                    "prompts": sha(encode(ids)),
                    "runs": row["runs"],
                }
            ),
            "block identity",
        )
        arms = {
            arm: _audit(run, arm, lead, tasks, tokenizer)
            for arm, run in zip(plan.ORDERS[order], row["runs"], strict=True)
        }
        result.append(
            {
                "seed": seed,
                "lead": lead,
                "order": order,
                "cores": cores,
                "prompts": row["prompts"],
                "arms": arms,
                "comparisons": {a: contrast(arms, a) for a in plan.FACTORS},
            }
        )
    return result


def validate(cells, seeds):
    need(
        [(r["seed"], r["lead"], r["order"]) for r in cells] == plan.blocks(seeds),
        "crossed seeds",
    )
    need(
        len({r["prompts"] for r in cells}) == len(seeds)
        and len({tuple(r["cores"]) for r in cells}) == 1,
        "input or core reuse",
    )
    tracks = [a["trace"] for r in cells for a in r["arms"].values()]
    need(len(tracks) == len(set(tracks)) == 6 * len(cells), "reused record")
    for seed in seeds:
        subset = [r for r in cells if r["seed"] == seed]
        need(
            len({r["prompts"] for r in subset}) == 1
            and len({r["arms"][c]["reply"] for r in subset for c in plan.CONTROL}) == 1,
            "unstable reference",
        )


def summarize(cells):
    """Report each stratum, including failed interventions and negative effects."""
    result = {}
    for arm in plan.FACTORS:
        records = [r["comparisons"][arm] for r in cells]
        vetoes = sorted({loss for r in records for loss in r["losses"]})
        result[arm] = {
            "admissible_cells": sum(not r["losses"] for r in records),
            "vetoes": {
                loss: sum(loss in r["losses"] for r in records) for loss in vetoes
            },
            "median_ratios": {
                str(lead): {
                    k: median(
                        r["comparisons"][arm]["ratios"][k]
                        for r in cells
                        if r["lead"] == lead
                    )
                    for k in METRICS
                }
                for lead in (0, 1)
            },
        }
    # Ratios within a seed/order pair; decode scheduling cannot cause changes in earlier TTFT.
    contrasts = {}
    for label, old, new in (
        ("prefill_only", "S", "P"),
        ("prefill_with_decode", "D", "B"),
        ("decode_only", "S", "D"),
        ("decode_with_prefill", "P", "B"),
    ):
        contrasts[label] = {}
        for k in METRICS:
            effects = [
                r["arms"][new]["clock"][k] / r["arms"][old]["clock"][k] for r in cells
            ]
            contrasts[label][k] = {
                "faster": sum(r < 1 for r in effects),
                "median_ratio": median(effects),
            }
    return {
        "arms": result,
        "contrasts": contrasts,
        "answers": 12 * len(cells),
        "correct": sum(sum(a["correct"]) for r in cells for a in r["arms"].values()),
        "tokens": sum(a["tokens"] for r in cells for a in r["arms"].values()),
        "outcome": "reject" if result["B"]["vetoes"] else "further_study_only",
        **plan.DENY,
    }
