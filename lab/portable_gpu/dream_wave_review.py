"""Rebuild cold rectangles, shared steps and deliveries independently of the observer."""

from collections import Counter
from itertools import pairwise
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_native_review as native
from . import dream_wave as plan

need = plan.need


def layout(inputs, cuts):
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
    widths = [len(inputs[i]) for i in order]
    groups = []
    for slot, n in enumerate(widths):
        if groups and len(groups[-1]) == 1 and widths[groups[-1][0]] == n:
            groups[-1].append(slot)
        else:
            groups.append([slot])
    skip = {
        max(g[0] for g in groups if len(g) == 2 and widths[g[0]] == n) for n in cuts
    }
    pairs = [g for g in groups if len(g) == 2 and g[0] not in skip]
    singles = [[i] for g in groups if g not in pairs for i in g]
    return (
        order,
        # The engine reserves the first unpaired prompt for the final
        # batch. Independent streams prefill all remaining singles first.
        pairs + singles[1:] + singles[:1],
        {
            "calls": len(pairs),
            "prompts": 2 * len(pairs),
            "rows": sum(widths[i] for g in pairs for i in g),
        },
    )


def expected(inputs, jobs, order, groups):
    for group in groups:
        rows = [
            [v, j, s, j == len(inputs[order[s]]) - 1]
            for s in group
            for j, v in enumerate(inputs[order[s]])
        ]
        yield "P", 0, rows
    for step in range(1, max(len(j[0]) for j in jobs)):
        rows = [
            [jobs[i][0][step - 1], len(inputs[i]) + step - 1, s, True]
            for s, i in enumerate(order)
            if step < len(jobs[i][0])
        ]
        yield "D", step, rows


def trace(run, inputs):
    arm, jobs = run["arm"], run["jobs"]
    cuts = plan.SPLITS.get(arm, ())
    order, groups, counts = layout(inputs, cuts)
    need(
        encode(run["cuts"]) == encode(sorted(cuts))
        and encode(counts) == encode(run["counts"]),
        "intervention counters",
    )
    times = {"P": 0, "D": 0}
    steps = {"P": 0, "D": 0}
    calls = iter(run["calls"])
    prev = 0
    decode = []
    for stage, t, rows in expected(inputs, jobs, order, groups):
        if arm in "AX" or arm in "PD" and arm != stage:
            continue
        raw = next(calls, None)
        need(raw is not None, "missing step")
        _, begin, end, *_ = raw
        slots = [r[2] for r in rows if r[3]]
        picks = [jobs[order[s]][0][t] for s in slots]
        need(
            type(begin) is type(end) is int
            and prev < begin < end < run["ns"]
            and encode(raw)
            == encode([stage, begin, end, sha(encode(rows)), slots, picks]),
            "clock or native row",
        )
        deliveries = [jobs[order[s]] for s in slots]
        prev = end
        for tokens, _, first, ticks, last in deliveries:
            need(
                prev <= ticks[t] and (end <= first if not t else ticks[t - 1] < begin),
                "delivery order",
            )
            prev = last if len(tokens) == t + 1 else ticks[t]
        if stage == "D":
            if t == 1:
                need(max(j[3][0] for j in jobs) < begin, "decode before prefill")
            decode.append((begin, end))
        times[stage] += end - begin
        steps[stage] += 1
    need(
        next(calls, False) is False
        and len(run["calls"]) == sum(steps.values())
        and sum(times.values()) < run["ns"],
        "repeated step",
    )
    return {"ns": times, "calls": steps}, decode


def answers(tok, tasks, run):
    stops = set(tok.eos_token_ids)
    correct = []
    for task, (tokens, reason, first, ticks, last) in zip(
        tasks, run["jobs"], strict=True
    ):
        need(
            type(tokens) is list
            and 1 <= len(tokens) <= task.limit
            and all(type(i) is int and 0 <= i < tok.n_vocab for i in tokens)
            and not stops.intersection(tokens[:-1]),
            "bad tokens",
        )
        stopped = tokens[-1] in stops
        need(
            reason == ("eos" if stopped else "length")
            and (stopped or len(tokens) == task.limit),
            "truncation",
        )
        need(
            len(ticks) == len(tokens)
            and all(type(t) is int for t in (first, *ticks, last))
            and 0 < first <= ticks[0] <= ticks[-1] <= last < run["ns"]
            and all(a < b for a, b in pairwise(ticks)),
            "job chronology",
        )
        correct.append(
            bool(stopped and task.grade(tok.decode(tokens[:-1] if stopped else tokens)))
        )
    return correct


def failures(tok, tasks, jobs, correct):
    causes = Counter()
    for task, (tokens, reason, *_), ok in zip(tasks, jobs, correct, strict=True):
        if ok:
            continue
        if reason == "length":
            causes["truncated"] += 1
        elif task.question is not None:
            causes[task.question.category] += 1
        elif not tok.decode(tokens[:-1]).strip().isdecimal():
            causes["format"] += 1
        else:
            causes["value"] += 1
    return dict(causes)


def grade(run, arm, tasks, inputs, tok, deadline, seen):
    need(
        set(run) == {"arm", "counts", "cuts", "jobs", "ns", "calls"}
        and run["arm"] == arm
        and type(run["ns"]) is int
        and 0 < run["ns"] <= deadline,
        "arm or time",
    )
    jobs = run["jobs"]
    correct = answers(tok, tasks, run)
    identity = sha(encode([x[2:] for x in jobs]))
    need(identity not in seen, "reused clocks")
    seen.add(identity)
    time, decode = trace(run, inputs)
    focus = [i for i, x in enumerate(inputs) if len(x) == 55]
    first = [x[2] for x in jobs]
    last = [x[4] for x in jobs]
    out = {
        "first": max(first),
        "last": max(last),
        "elapsed": run["ns"],
        "correct": sum(correct),
        "failures": failures(tok, tasks, jobs, correct),
        "wrong": [i for i, c in enumerate(correct) if not c],
        "tokens": sha(encode([x[:2] for x in jobs])),
        "meters": time,
    }
    if focus:
        idx = max(focus, key=last.__getitem__)
        out.update(first55=max(first[i] for i in focus), last55=last[idx], critical=idx)
        if decode:
            start = decode[0][0]
            shared = sum(b - a for a, b in decode if b <= last[idx])
            need(first[idx] < start and start + shared <= last[idx], "critical path")
            out["path"] = {
                "first": first[idx],
                "waiting": start - first[idx],
                "shared": shared,
                "rest": last[idx] - start - shared,
            }
    return out


def crossed(tasks, inputs, run):
    """Target length is known only at scoring, never available to dispatch."""
    cells = {}
    for task, ids, job in zip(tasks, inputs, run["jobs"], strict=True):
        key = (len(ids), len(task.expected))
        cells.setdefault(key, []).append([job[2], job[4], job[4] - job[2], len(job[0])])
    need(len(cells) == 4 and len({len(v) for v in cells.values()}) == 1, "factor cells")

    def med(n, d):
        return [median(x) for x in zip(*cells[n, d], strict=True)]

    return {f"{n}.{d}": med(n, d) for n in (26, 55) for d in (1, 5)}


def block(raw, spec, tok, deadline, seen):
    seed, name, direction, order = spec
    tasks = plan.tasks(seed, name)
    ids = [plan.trace.render(tok, t) for t in tasks]
    need(
        encode(raw)
        == encode(
            {
                "block": list(spec),
                "inputs": [sha(encode(x)) for x in ids],
                "runs": raw["runs"],
            }
        ),
        "block binding",
    )
    r = {}
    for run, key in zip(raw["runs"], order, strict=True):
        r[key] = grade(run, key, tasks, ids, tok, deadline, seen)
        if key == "F" and name in ("copy_4", "copy_8", "copy_16"):
            r[key]["cross"] = crossed(tasks, ids, run)
    for result in r.values():
        result["same_tokens"] = r["A"]["tokens"] == result["tokens"] == r["X"]["tokens"]
    return {"seed": seed, "load": name, "direction": direction, "arms": r}


def regrade(data, design, tok):
    need(
        encode(data)
        == encode(
            {
                **native.header(data, plan.trace.build.LIBS["ggml-cpu"]),
                "rows": data["rows"],
                "negative": data["negative"],
                "plan": sha(encode(design)),
            }
        )
        and len(data["negative"]) == 2
        and len(set(data["negative"])) == 1
        and all(type(x) is int and 0 <= x < tok.n_vocab for x in data["negative"]),
        "header",
    )
    seen = set()
    blocks = [
        block(raw, spec, tok, design["deadline_ns"], seen)
        for raw, spec in zip(data["rows"], plan.schedule(), strict=True)
    ]
    wrong = Counter()
    for b in blocks:
        ts = plan.tasks(b["seed"], b["load"])
        for r in b["arms"].values():
            wrong.update(ts[i].key for i in r["wrong"])
    n = sum(len(run["jobs"]) for row in data["rows"] for run in row["runs"])
    return {
        "blocks": blocks,
        "waves": len(seen),
        "answers": n,
        "correct": n - sum(wrong.values()),
        "errors": dict(wrong),
        "token_drift": sum(
            not r["same_tokens"] for b in blocks for r in b["arms"].values()
        ),
        **plan.DENY,
    }
