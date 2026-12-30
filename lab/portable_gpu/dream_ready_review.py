"""Rebind HTTP observations to the frozen tasks, queue, worker and native outputs."""

import re
from itertools import pairwise
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_ready as p
from . import dream_ready_calls as proof
from . import dream_ready_plan as plan

need = p.need
JOB = {
    "id",
    "submitted",
    "queued",
    "dispatch",
    "admit",
    "batch",
    "slot",
    "first",
    "ticks",
    "finished",
    "tokens",
    "reason",
    "worker",
    "finish",
    "terminal",
    "digest",
}
CLIENT = {"id", "sent", "first", "last", "done", "reason", "prompt", "tokens", "answer"}
WAVE = {
    "lead",
    "full",
    "elapsed",
    "arrival",
    "signal",
    "jobs",
    "calls",
    "clients",
    "batches",
    "load",
    "direction",
    "arm",
    "counts",
}


def ordered(*clocks):
    return all(type(x) is int and x > 0 for x in clocks) and all(
        a <= b for a, b in pairwise(clocks)
    )


def identity(key, ids, job, c, elapsed, seen):
    need(set(job) == JOB and set(c) == CLIENT, "receipt shape")
    ident = c["id"]
    need(
        type(ident) is str
        and re.fullmatch("[0-9a-f]{64}", ident)
        and ident not in seen
        and job["id"] == ident
        and job["digest"] == sha(encode(ids)),
        "HTTP identity",
    )
    seen.add(ident)
    proof._job(job, elapsed)
    ticks = job["ticks"]
    events = job["worker"]
    need(
        ordered(
            c["sent"],
            job["submitted"],
            job["queued"],
            job["dispatch"],
            job["admit"],
            job["first"],
        )
        and ordered(c["first"], c["last"], c["done"], elapsed),
        "request chronology",
    )
    need(
        len(events) == len(ticks)
        and all(type(e) is list and len(e) == 2 for e in events)
        and encode(job["tokens"]) == encode([x[1] for x in events]),
        "writer tokens",
    )
    need(
        all(ordered(t, w[0]) for t, w in zip(ticks, events, strict=True))
        and ordered(*(x[0] for x in events), job["terminal"], c["done"])
        and events[0][0] <= c["first"],
        "worker chronology",
    )
    need(
        type(c["prompt"]) is type(c["tokens"]) is int
        and c["tokens"] == len(ticks)
        and c["prompt"] == len(ids)
        and job["finish"]
        == c["reason"]
        == ("stop" if job["reason"] == "eos" else "length"),
        "HTTP counts",
    )
    return {
        "key": key,
        "queue": job["dispatch"] - job["queued"],
        "adapter": job["admit"] - job["dispatch"],
        "engine": job["first"] - job["admit"],
        "egress": c["first"] - job["first"],
        "shared_start": c["first"],
        "ttft": c["first"] - c["sent"],
        "last": c["last"],
        "done": c["done"],
        "tokens": c["tokens"],
    }


def verify_counts(wave, ids):
    calls = wave["calls"]
    data = wave["counts"]
    need(
        set(data) == {"calls", "prompts", "rows"}
        and all(type(v) is int and v >= 0 for v in data.values())
        and data["prompts"] == data["calls"] * 2 <= len(ids),
        "pair counts",
    )
    if not wave["full"]:
        need(calls == [], "control unexpectedly instrumented")
        return None
    stats = proof.validate(calls, ids, wave["jobs"], wave["elapsed"])
    cold = set(ids)
    pair_rows = 0
    for _, _, _, _, keys, _ in calls:
        fresh = cold.intersection(keys)
        need(len(fresh) <= 2, "pair width")
        if len(fresh) == 2:
            widths = [len(ids[k]) for k in fresh]
            need(widths[0] == widths[1], "unequal pair")
            pair_rows += sum(widths)
        cold.difference_update(fresh)
    need(
        not cold
        and wave["signal"] <= calls[0][1]
        and data["calls"] == stats["prefill_pairs"]
        and data["rows"] == pair_rows
        and (wave["arm"] != "S" or not pair_rows),
        "native pair accounting",
    )
    return stats


def review_wave(wave, spec, tasks, ref, tok, seen):
    load, direction, arm, lead = spec
    need(
        set(wave) == WAVE
        and encode([wave[k] for k in ("load", "direction", "arm", "lead", "full")])
        == encode([*spec, arm in "FS"]),
        "wrong panel",
    )
    ids = {t.key: p.render(tok, t) for t in tasks}
    clients = wave["clients"]
    jobs = wave["jobs"]
    elapsed = wave["elapsed"]
    need(
        ordered(wave["signal"], elapsed)
        and type(wave["batches"]) is int
        and jobs.keys() == ids.keys() == clients.keys()
        and set(range(wave["batches"])) == {j["batch"] for j in jobs.values()}
        and wave["arrival"] == sorted(jobs, key=lambda k: jobs[k]["queued"]),
        "coverage or FIFO",
    )
    left = {t.key for t in tasks[:lead]}
    need(
        set(wave["arrival"][:lead]) == left
        and min(j["admit"] for j in jobs.values())
        <= wave["signal"]
        <= min(j["first"] for j in jobs.values()),
        "release boundary",
    )
    times = []
    errors = []
    for t in tasks:
        k = t.key
        job, c = jobs[k], clients[k]
        clock = identity(k, ids[k], job, c, elapsed, seen)
        if k not in left:
            need(
                c["sent"]
                >= max(wave["signal"], jobs[wave["arrival"][lead - 1]]["queued"]),
                "premature follower",
            )
        need(
            c["answer"]
            == tok.decode(
                job["tokens"][:-1] if job["reason"] == "eos" else job["tokens"]
            ),
            "wire text",
        )
        if (
            p.quality(tok, t, job["tokens"], job["reason"]) != "correct"
            or job["tokens"] != ref[k]
            or c["answer"] != t.expected
        ):
            errors.append(k)
        times.append(
            {
                **clock,
                "width": len(ids[k]),
                "digits": len(t.expected),
                "late": k not in left,
            }
        )
    stats = verify_counts(wave, ids)
    return {
        "load": load,
        "direction": direction,
        "arm": arm,
        "batches": wave["batches"],
        "answers": len(tasks),
        "errors": errors,
        "pairs": wave["counts"]["calls"],
        "native": stats,
        "clocks": times,
        "median_adapter": median(r["adapter"] for r in times),
        "last_first55": max(r["shared_start"] for r in times if r["width"] == 55),
    }


def regrade(data, design, tok):
    need(
        encode(data)
        == encode(
            {
                **plan.native.header(data, p.trace.build.LIBS["ggml-cpu"]),
                "reference": data["reference"],
                "waves": data["waves"],
                "stopped": data["stopped"],
                "plan": sha(encode(design)),
            }
        ),
        "trial header",
    )
    family = design["family"]
    tasks = plan.tasks(family, "all", 0) + plan.tasks(family, "pair", 0)
    need(p.identity(tasks) == design["reference"], "enrollment")
    ref = {}
    errors = {}
    for row, t in zip(data["reference"], tasks, strict=True):
        key, digest, tokens, reason, verdict = row
        need(
            key == t.key
            and digest == sha(encode(p.render(tok, t)))
            and verdict == p.quality(tok, t, tokens, reason),
            "reference grade",
        )
        ref[key] = tokens
        if verdict != "correct":
            errors[key] = verdict
    expected = [(k, d, a, lead) for k, d, order, lead in plan.schedule() for a in order]
    seen = set()
    reports = []
    stopped = "reference" if errors else None
    for i, w in enumerate(data["waves"]):
        need(
            not stopped
            and i < len(expected)
            and w["elapsed"] <= design["max_block_ns"],
            "unexpected or excessive wave",
        )
        load, d, _, _ = expected[i]
        report = review_wave(
            w, expected[i], plan.tasks(family, load, d), ref, tok, seen
        )
        reports.append(report)
        if report["errors"]:
            stopped = "quality"
    need(
        stopped == data["stopped"] and (stopped or len(reports) == len(expected)),
        "missing trial",
    )
    return {
        "reference": len(ref),
        "reference_errors": errors,
        "http": len(seen),
        "stopped": stopped,
        "reports": reports,
        "repeat": False,
        **p.DENY,
    }
