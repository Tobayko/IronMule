"""Private in-process worker replay at fixed admission boundaries. No HTTP or sleeps."""

import threading
import time
from unittest.mock import patch

from ironmule_product import worker
from ironmule_product.types import GenerationRequest

from . import dream_match as plan
from . import dream_stream_http as probe
from . import dream_stream_reference as ref

p, need = plan.p, plan.need


def request(task):
    return GenerationRequest.from_payload(
        {
            "model": probe.transport.MODEL,
            "stream": True,
            "max_tokens": task.limit,
            "temperature": 0,
            "top_p": 1,
            "messages": [{"role": "user", "content": task.prompt}],
        },
        exact=True,
    )


def wave(bridge, tok, cell, arm, tasks):
    engine = bridge._engine
    ref.clean(engine)
    ids = {t.key: p.ready.trace.render(tok, t) for t in tasks}
    obs = probe.Trace(tasks, ids, 2, False, arm="F")
    need(len(ids) == 2 and len(set(map(tuple, ids.values()))) == 2, "distinct prompts")
    initial = []
    waiting = []
    for index, kind, step, batch in cell["admission"]:
        need(
            index in (0, 1) and kind in ("initial", "join") and step == batch == 0,
            "admission",
        )
        task = tasks[index]
        q = request(task)
        need(task.key not in obs.jobs and q.request_id not in obs.id_map, "duplicate")
        obs.arrival.append(task.key)
        obs.id_map[q.request_id] = task.key
        obs.jobs[task.key] = {"ticks": [], "worker": []}
        (waiting if kind == "join" else initial).append(q)
    need(
        initial
        and len(initial) + len(waiting) == 2
        and cell["admission"][0][1] == "initial",
        "first group",
    )
    adapter = probe.Adapter(obs, bridge, tok)
    pending = [(q, threading.Event()) for q in waiting]
    cancelled = [threading.Event() for _ in initial]
    pieces = {k: [] for k in ids}
    seen = []

    def joins():
        if pending:
            need(not obs.route, "late release")
            return [pending.pop()]
        return []

    def sent(rid, frame):
        key = obs.id_map[rid]
        if frame["type"] == "token":
            pieces[key].append(frame["text"])
        else:
            need(
                frame["engine"]["computed_tokens"] == len(pieces[key])
                and frame["variant"] == "current_engine",
                "worker finish",
            )

    render_rows = worker._render_rows
    take = worker.JOINS._get

    def head(rows, *args, **kwargs):
        obs.take(rows, "initial")
        return render_rows(rows, *args, **kwargs)

    def tail():
        cmd = take()
        obs.take(cmd["requests"], "join")
        return cmd

    counts = p.ready.trace.probe._counts
    before = counts(engine)
    group = plan.groups(engine._prefill_groups, cell["type"], arm, seen)
    try:
        with (
            patch.object(worker, "_render_rows", head),
            patch.object(worker.JOINS, "_get", tail),
            patch.object(engine, "_prefill_groups", group),
        ):
            obs.start = time.monotonic_ns()
            answer = adapter.complete_batch(
                initial, cancels=cancelled, timeout=60, on_event=sent, joins=joins
            )
            elapsed = obs.now()
        need(
            [obs.id_map[q["request_id"]] for q in answer] == obs.arrival
            and not pending
            and obs.batches == len(seen) == 1
            and obs.kinds.keys() == obs.id_map.keys(),
            "worker coverage",
        )
    finally:
        adapter.close()
    ref.clean(engine)
    return {
        "arm": arm,
        "elapsed": elapsed,
        "arrival": obs.arrival,
        "batches": obs.batches,
        "kinds": {obs.id_map[k]: v for k, v in obs.kinds.items()},
        "takes": obs.takes,
        "take_ns": {obs.id_map[k]: v["take"] for k, v in obs.events.items()},
        "jobs": obs.jobs,
        "text": pieces,
        "calls": obs.calls,
        "route": obs.route,
        "layout": seen[0],
        "polls": obs.polls,
        "signal": obs.signal,
        "full": True,
        "counts": {k: v - before[k] for k, v in counts(engine).items()},
    }
