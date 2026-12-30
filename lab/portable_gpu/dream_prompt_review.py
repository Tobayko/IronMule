"""Rebind tokens, physical slots, counterfactual controls and profiled shapes."""

from itertools import pairwise

from ironmule._experience_store import encode, sha

from . import dream_native_review as library
from . import dream_prompt as plan
from . import dream_prompt_forecast as model
from . import dream_prompt_proof as proof
from . import dream_ready_calls as native

p, need = plan.p, plan.need
FIELDS = {
    "arm",
    "elapsed",
    "order",
    "boundary",
    "jobs",
    "calls",
    "profile",
    "counts",
    "index",
    "width",
    "direction",
}
JOB = {"batch", "slot", "admit", "first", "finished", "ticks", "reason", "tokens"}


def operators(nodes, rows, duration, focus):
    need(
        type(nodes) is list and nodes and type(duration) is int and duration > 0,
        "empty trace",
    )
    times = {}
    hits = 0
    for node in nodes:
        need(
            type(node) is list
            and len(node) == 8
            and all(type(t) is str and t for t in node[:2])
            and all(type(n) is int and n >= 0 for n in node[2:])
            and min(node[-2:]) > 0,
            "node",
        )
        key = tuple(node[:6])
        need(key not in times, "duplicate node")
        times[key] = node[-1]
        hits += node[-2]
    total = sum(times.values())
    need(
        nodes == sorted(nodes)
        and 0 < hits <= 8192
        and 9 * duration <= 10 * total <= 10 * duration,
        "profile coverage",
    )
    expected = (*focus, rows, 0)
    need(
        expected in times
        and next(n[6] for n in nodes if tuple(n[:6]) == expected) == 46,
        "unproven prompt shape",
    )
    mul = sum(t for k, t in times.items() if k[0] == "MUL_MAT")
    top = max(times, key=times.get)
    return {
        "rows": rows,
        "wall": duration,
        "timed": total,
        "focus": times[expected],
        "matmul": mul,
        "top": list(top),
        "top_ns": times[top],
        "nodes": hits,
        "unique_leader": top == expected
        and list(times.values()).count(times[top]) == 1,
    }


def validate_wave(w, cell, ids, refs, design):
    _i, width, _d, arm = cell
    need(
        type(w) is dict
        and set(w) == FIELDS
        and encode([w[k] for k in ("index", "width", "direction", "arm")])
        == encode(list(cell))
        and w["order"] == list(ids)
        and w["jobs"].keys() == ids.keys()
        and len(ids) == 8
        and len(set(map(tuple, ids.values()))) == 8
        and list(map(len, ids.values())) == [26] * 6 + [width] * 2,
        "wave identity",
    )
    elapsed = w["elapsed"]
    mark = w["boundary"]
    need(
        type(elapsed) is type(mark) is int
        and 0 < mark < elapsed <= design["deadline_ns"],
        "clock",
    )
    jobs = []
    errors = []
    for slot, k in enumerate(ids):
        j = w["jobs"][k]
        native._job(j, elapsed)
        need(
            set(j) == JOB and j["batch"] == j["admit"] == 0 and j["slot"] == slot,
            "placement",
        )
        jobs.append(j)
        if j["tokens"] != refs[k] or j["reason"] != "eos":
            errors.append(k)
    if errors:
        return {"errors": errors}
    ends = jobs[5]["ticks"][0]
    need(ends < mark < jobs[6]["first"], "late boundary")
    for step in range(6):
        order = [j["ticks"][step] for j in jobs]
        need(
            all(a < b for a, b in pairwise(order))
            and (not step or order[0] > jobs[-1]["ticks"][step - 1]),
            "callback order",
        )
    need(
        all(a["finished"] <= b["ticks"][-1] for a, b in pairwise(jobs)),
        "terminal order",
    )
    joined = arm in ("J", "P")
    n = 8 if joined else 6
    need(
        encode(w["counts"])
        == encode(
            {
                "calls": n // 2,
                "prompts": n,
                "rows": sum(map(len, list(ids.values())[:n])),
            }
        ),
        "group counters",
    )
    if arm in ("S", "A", "X", "J"):
        need(w["profile"] == w["calls"] == [], "instrumented stock")
        return {"times": model.clocks(w)}
    stats = proof.validate(w, ids, joined)
    calls = w["calls"]
    need(
        mark < calls[3][1] and len(w["profile"]) == (1 if joined else 2),
        "wrong profile count",
    )
    shapes = [
        operators(
            nodes,
            width * (2 if joined else 1),
            calls[z][2] - calls[z][1],
            design["focus"],
        )
        for z, nodes in enumerate(w["profile"], 3)
    ]
    return {"shapes": shapes, "calls": stats["calls"]}


def regrade(raw, design, tok, mode):
    need(mode in ("stock", "profile"), "mode")
    lib = plan.STOCK if mode == "stock" else plan.PROFILER
    need(
        encode(raw)
        == encode(
            {
                **library.header(raw, lib),
                "mode": mode,
                "plan": sha(encode(design)),
                **{k: raw[k] for k in ("reference", "waves", "forecast", "stopped")},
            }
        ),
        "header",
    )
    enrollment = plan.tasks()
    need(p.identity(enrollment) == design["enrollment"], "enrollment")
    refs = {}
    errors = {}
    for task, row in zip(enrollment, raw["reference"], strict=True):
        k, digest, tokens, reason, verdict = row
        need(
            task.key == k
            and digest == sha(encode(p.render(tok, task)))
            and verdict == p.quality(tok, task, tokens, reason),
            "serial reference",
        )
        refs[k] = tokens
        if verdict != "correct":
            errors[k] = verdict
    expected = [(i, w, d, a) for i, w, d, arms in plan.schedule(mode) for a in arms]
    rows = []
    stop = "reference" if errors else None
    fit = None
    for cursor, w in enumerate(raw["waves"]):
        need(not stop and cursor < len(expected), "additional work")
        if mode == "stock" and cursor == 16:
            fit = model.fit(raw["waves"][:16], design)
        cell = expected[cursor]
        tasks = plan.panel(*cell[:3])
        ids = {t.key: p.render(tok, t) for t in tasks}
        out = validate_wave(w, cell, ids, refs, design)
        rows.append({"cell": list(cell), **out})
        if out.get("errors"):
            stop = "quality"
    need(
        (stop or len(expected) == len(rows))
        and raw["stopped"] == stop
        and encode(raw["forecast"]) == encode(fit),
        "incomplete trial or forecast drift",
    )
    return {
        "reference": len(refs),
        "reference_errors": errors,
        "stopped": stop,
        "runs": rows,
        "forecast": fit,
        "answers": len(rows) * 8,
        **plan.DENY,
    }
