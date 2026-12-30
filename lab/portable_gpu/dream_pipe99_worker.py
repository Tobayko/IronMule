"""Private CPU process with the unmodified asynchronous command receiver and join queue."""

import os
import queue
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha
from ironmule_product import worker

from . import dream_match_worker as original
from . import dream_pipe99_plan as plan

need = plan.need
MODEL = original.probe.transport.MODEL
now = time.monotonic_ns


def packets(panel, case, arm):
    batch = f"{panel}-{case}-{arm}"
    requests = [
        {**original.request(t).worker_payload(), "request_id": t.key}
        for t in plan.group(panel, case)
    ]
    initial = {
        "type": "generate_batch",
        "variant": "current_engine",
        "batch_id": batch,
        "trace_prompt_identity": True,
        "requests": requests if case == "I" else requests[:1],
    }
    join = (
        None
        if case in ("I", "S")
        else {"type": "join_batch", "batch_id": batch, "requests": requests[1:]}
    )
    return initial, join


def notify(message):
    raw = message + b"\n"
    n = os.write(1, raw)
    while n < len(raw):
        n += os.write(1, raw[n:])


class Native:
    def __init__(self, lib):
        self.lib = lib
        self.calls = []

    def __getattr__(self, key):
        return getattr(self.lib, key)

    def llama_decode(self, ctx, b):
        at = now()
        status = self.lib.llama_decode(ctx, b)
        stop = now()
        need(
            status == 0
            and 0 < b.n_tokens <= 298
            and all(b.n_seq_id[i] == 1 for i in range(b.n_tokens)),
            "native failure",
        )
        rows = [
            [b.token[i], b.pos[i], b.seq_id[i][0], bool(b.logits[i])]
            for i in range(b.n_tokens)
        ]
        self.calls.append(
            [at, stop, b.n_tokens, sha(encode(rows)), [r[2] for r in rows if r[3]]]
        )
        return status


def poll(take, room, arm, eligible, record):
    """Consider exactly one extra nonblocking take before the first slot claim."""

    def once():
        a = now()
        jobs = take(room)
        b = now()
        record["polls"].append([a, b, [j.emit.__self__.request_id for j in jobs]])
        return jobs

    jobs = once()
    if jobs or not eligible or arm in ("A", "X"):
        return jobs
    need(arm in ("B", "C"), "unknown retry policy")
    if arm == "C":
        a = now()
        time.sleep(0)
        record["yield"] = [a, now()]
    return once()


def wave(bridge, tok, commands, shared, spec):
    panel, case, arm = spec
    initial, join = packets(*spec)
    e = bridge._engine
    plan.base.ref.clean(e)
    before = plan.p.ready.trace.probe._counts(e)
    cancelled, pending, _lock = shared
    need(commands.empty() and not pending and not cancelled, "dirty reader")
    inputs = {t.key: plan.p.ready.render(tok, t) for t in plan.group(panel, case)}
    native = Native(e.L)
    batch = initial["batch_id"]
    r = {
        "spec": list(spec),
        "release": None,
        "put": None,
        "get": None,
        "empty": None,
        "render": {},
        "polls": [],
        "yield": None,
        "claims": [],
        "calls": native.calls,
        "frames": {k: [] for k in inputs},
        "done": {},
    }

    def release():
        need(join is not None and r["release"] is None, "duplicate release")
        r["release"] = now()
        notify(b"JOIN")

    put, get = worker.JOINS._put, worker.JOINS._get
    empty = worker.JOINS.get_nowait
    render = worker._render_engine_request
    run, claim, select, decode = (
        bridge._run_jobs,
        e._claim,
        e._take_sequence,
        e._decode_batch,
    )
    choices = []

    def enqueue(row):
        put(row)
        r["put"] = now()

    def dequeue():
        row = get()
        r["get"] = now()
        need(row == join, "wrong join identity")
        return row

    def pop():
        try:
            return empty()
        except queue.Empty:
            if r["empty"] is None:
                r["empty"] = now()
                if case == "E":
                    release()
            raise

    def rendered(*args, **kw):
        a = now()
        row = render(*args, **kw)
        key, ids, limit = row
        r["render"][key] = [a, now()]
        if case in ("R", "M") and len(r["render"]) == 1:
            release()
        need(ids == inputs[key] and limit == 12, "changed render")
        return row

    def launch(jobs, admit):
        first = True

        def more(room):
            nonlocal first
            eligible = (
                first and len(jobs) == 1 and len(jobs[0].ids) == 149 and room >= 2
            )
            first = False
            return poll(admit, room, arm, eligible, r)

        return run(jobs, more)

    def take(ids):
        slot, keep = select(ids)
        (key,) = [k for k, v in inputs.items() if v == ids]
        choices.append((slot, key))
        return slot, keep

    def claimed(slot, keep):
        s, key = choices.pop(0)
        need(s == slot and keep == 0, "slot reuse")
        a = now()
        held = claim(slot, keep)
        r["claims"].append([key, slot, a, now()])
        need(held == 0, "unexpected keep")
        return held

    def decoded(b, outputs, **kw):
        index = len(native.calls)
        picks = decode(b, outputs, **kw)
        need(len(native.calls) == index + 1, "unexpected native retry")
        native.calls[-1].append(picks)
        return picks

    def send(frame):
        stamp = now()
        need(frame.get("batch_id") == batch and "end" not in r, "foreign message")
        if frame["type"] == "batch_done":
            need(
                frame["request_ids"] == list(inputs) and set(r["done"]) == set(inputs),
                "unfinished",
            )
            r["end"] = stamp
            return
        k = frame["request_id"]
        need(
            k in inputs
            and k not in r["done"]
            and frame["prompt_tokens"] == len(inputs[k]),
            "wrong response",
        )
        if frame["type"] == "token":
            r["frames"][k].append([stamp, frame["token_id"], frame["text"]])
        else:
            need(
                frame["type"] == "done"
                and frame["finish_reason"] == "stop"
                and frame["engine"]["delivery"] == "streamed"
                and frame["engine"]["computed_tokens"] == len(r["frames"][k]),
                "worker error",
            )
            r["done"][k] = [stamp, frame["prompt_ids_sha256"]]
        need(frame["completion_tokens"] == len(r["frames"][k]), "token count")

    with (
        patch.object(worker.JOINS, "_put", enqueue),
        patch.object(worker.JOINS, "_get", dequeue),
        patch.object(worker.JOINS, "get_nowait", pop),
        patch.object(worker, "_render_engine_request", rendered),
        patch.object(bridge, "_run_jobs", launch),
        patch.object(e, "_take_sequence", take),
        patch.object(e, "_claim", claimed),
        patch.object(e, "L", native),
        patch.object(e, "_decode_batch", decoded),
        patch.object(worker, "_write", send),
    ):
        notify(b"READY")
        command = commands.get(timeout=20)
        r["received"] = now()
        need(encode(command) == encode(initial), "wrong first packet")
        worker._run_engine_batch(command, MODEL, tok, bridge, *shared)
        worker._drain()
    need(
        "end" in r
        and not choices
        and not pending
        and not cancelled
        and commands.empty(),
        "unretired work",
    )
    plan.base.ref.clean(e)
    r["counts"] = {
        k: v - before[k] for k, v in plan.p.ready.trace.probe._counts(e).items()
    }
    return r


def child(model):
    need(
        sys.stdin.buffer.isatty() is False
        and os.getenv("IRONMULE_GGML_GPU_LAYERS") == "0",
        "isolated CPU only",
    )
    commands = queue.Queue(2)
    shared = ({}, set(), threading.Lock())
    reader = threading.Thread(
        target=worker._receiver, args=(commands, *shared), daemon=True
    )
    reader.start()
    with plan.base.ref.backend(model) as (bridge, tok):
        bridge._engine.prefill_batch = True
        try:
            for train in (True, False):
                for panel, case, order in plan.specs(train):
                    for arm in order:
                        notify(
                            encode(
                                wave(bridge, tok, commands, shared, (panel, case, arm))
                            )
                        )
        finally:
            bridge._engine.prefill_batch = False
    reader.join(10)
    need(
        not reader.is_alive() and commands.get_nowait() is None and commands.empty(),
        "receiver not closed",
    )


if __name__ == "__main__":
    child(Path(sys.argv[1]))
