"""Private 2x2 trial, one fixed GGML pool. Measure settings without assuming utilization."""

import time
from types import SimpleNamespace
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_factor_plan as plan

audit, need = plan.previous, plan.need
play = audit.play


def admission(panel, lead):
    need(lead in (7, 16), "unknown load")
    keys = [t.key for t in plan.tasks(panel)]
    return {
        "arm": "F",
        "panel": panel,
        "lead": lead,
        "arrival": keys,
        "batches": 1,
        "kinds": {k: "initial" if i == 0 else "join" for i, k in enumerate(keys)},
        "takes": {k: 0 if i < lead else 4 for i, k in enumerate(keys)},
    }


def fixture():
    # Keep the existing, hash-bound worker adapter unchanged. Only its task
    # source differs in this isolated lab process. F is the common observer.
    return patch.object(
        play,
        "setup",
        SimpleNamespace(tasks=plan.tasks, cross=plan.base.cross, ref=plan.base.ref),
    )


def read(e):
    return [e.L.llama_n_threads(e.ctx), e.L.llama_n_threads_batch(e.ctx)]


def hook(engine, config, records):
    pool = engine._threadpool
    original = engine._decode_batch
    need(
        pool
        and read(engine) == [2, 2]
        and engine.threads == 2
        and config in plan.CONFIG.values(),
        "wrong native pool",
    )

    def call(batch, outputs, **options):
        size = batch.n_tokens
        fresh = sum(batch.pos[i] == 0 for i in range(size))
        threads = config[0 if fresh else 1]
        try:
            need(
                engine._threadpool == pool and read(engine) == [2, 2],
                "unexpected thread change",
            )
            engine.L.llama_set_n_threads(engine.ctx, threads, threads)
            before = read(engine)
            need(before == [threads, threads], "thread setting refused")
            begin = time.monotonic_ns()
            picks = original(batch, outputs, **options)
            duration = time.monotonic_ns() - begin
            after = read(engine)
            need(before == after and engine._threadpool == pool, "thread drift")
        finally:
            engine.L.llama_set_n_threads(engine.ctx, 2, 2)
            need(read(engine) == [2, 2], "restoration failed")
        records.append([size, fresh, before, after, duration])
        return picks

    return patch.object(engine, "_decode_batch", call)


def measure(bridge, tok, panel, lead, arm):
    mode = plan.CONFIG[arm]
    settings = []
    source = admission(panel, lead)
    with fixture(), hook(bridge._engine, mode, settings):
        raw = play.wave(bridge, tok, source, "F")
    return {"arm": arm, "settings": settings, "wave": raw}


def phases(w, ids, settings, config):
    first = audit.stream.route(w, ids)
    times = {name: 0 for name in ("prefill", "mixed", "decode")}
    for i, (call, record) in enumerate(zip(w["calls"], settings, strict=True)):
        _, start, end, _, members, _ = call
        keys = [k for k in members if first[k] == i]
        count = len(keys)
        rows = len(members) - count + sum(len(ids[k]) for k in keys)
        group = (
            "decode" if not keys else "prefill" if count == len(members) else "mixed"
        )
        n = config[0 if count else 1]
        need(
            type(record) is list
            and len(record) == 5
            and encode(record[:4]) == encode([rows, count, [n, n], [n, n]])
            and type(record[4]) is int
            and 0 < record[4] <= end - start,
            "native setting or duration",
        )
        times[group] += record[4]
    need(times["decode"] and times["prefill"], "missing factor")
    return times


def review(record, spec, serial, ref):
    panel, lead, arm = spec
    w = record["wave"]
    origin = admission(panel, lead)
    need(
        set(record) == {"arm", "settings", "wave"}
        and record["arm"] == arm
        and w["elapsed"] <= plan.CAP
        and all(
            encode(w[k]) == encode(v)
            for k, v in origin.items()
            if k not in ("panel", "lead")
        ),
        "worker enrollment or cap",
    )
    tasks = plan.tasks(panel)
    ids = {t.key: serial["ids"][t.key] for t in tasks}
    need(
        all(
            encode(w["jobs"][k]["tokens"]) == encode(serial["reference"][k][2])
            for k in ids
        ),
        "serial output mismatch",
    )
    control = {
        **ref,
        **origin,
        "clients": {t.key: {"answer": t.expected} for t in tasks},
    }
    with fixture():
        metrics = audit.metrics(w, control, ids, "F")
    measured = phases(w, ids, record["settings"], plan.CONFIG[arm])
    need(metrics["tokens"] == 80, "visible count")
    return {
        **metrics,
        "times": measured,
        "calls": len(w["calls"]),
        "elapsed": w["elapsed"],
        "path": sha(encode(audit.stream.signature(w))),
    }
