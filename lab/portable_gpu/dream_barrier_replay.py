"""Replay observed admission counts and polls with no network or artificial sleeps."""

import argparse
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha
from ironmule_product import worker

from . import dream_barrier_evidence as evidence
from . import dream_match_worker as original

p, need, setup = evidence.p, evidence.need, evidence.setup
base = evidence.collect.transport
PLAN = "1d5072325df989cda979c4c84a3d0ddba589b77a0662a4e1156c96aeec02e542"


def sources(data):
    return [
        evidence.review.model.index(block, spec)["F"]
        for block, spec in zip(data["blocks"], setup.SCHEDULE, strict=True)
    ]


def admission(source):
    need(
        source["arm"] == "F"
        and source["batches"] == 1
        and len(source["arrival"]) == 16,
        "wrong admission",
    )
    return [[k, source["kinds"][k], source["takes"][k]] for k in source["arrival"]]


def mandate(data):
    return {
        "scope": p.scope(
            "barrier_replay",
            "barrier_evidence",
            "barrier_http",
            "match_worker",
            "stream_http",
            "ready_transport",
            "stream_reference",
        ),
        "admissions": [admission(w) for w in sources(data)],
        "plan": PLAN,
        "original": evidence.PINS["http.json"],
        "arms": [x[2] for x in setup.SCHEDULE],
        **p.plan.DENY,
    }


def wave(bridge, tok, source, arm):
    tasks = setup.tasks(source["panel"])
    by_key = {t.key: t for t in tasks}
    ids = {t.key: setup.cross.p.render(tok, t) for t in tasks}
    obs = base.Trace(tasks, ids, source["lead"], False, arm=arm)
    initial = []
    waiting = []
    for key, kind, step in admission(source):
        q = original.request(by_key[key])
        need(q.request_id not in obs.id_map and key not in obs.jobs, "duplicate")
        obs.id_map[q.request_id] = key
        obs.jobs[key] = {"ticks": [], "worker": []}
        obs.arrival.append(key)
        if kind == "initial":
            need(step == 0 and not waiting, "late initial")
            initial.append(q)
        else:
            need(kind == "join", "bad kind")
            waiting.append((step, q))
    adapter = base.base.Transport(obs, bridge, tok)
    pieces = {k: [] for k in ids}

    def joins():
        out = []
        while waiting and waiting[0][0] == len(obs.route):
            _, q = waiting.pop(0)
            out.append((q, threading.Event()))
        need(not waiting or waiting[0][0] > len(obs.route), "missed admission")
        return out

    def send(rid, frame):
        key = obs.id_map[rid]
        if frame["type"] == "token":
            pieces[key].append(frame["text"])
        else:
            need(
                frame["engine"]["computed_tokens"] == len(pieces[key])
                and frame["variant"] == "current_engine",
                "finish",
            )

    render, take = worker._render_rows, worker.JOINS._get

    def head(rows, *args, **kw):
        obs.take(rows, "initial")
        return render(rows, *args, **kw)

    def tail():
        cmd = take()
        obs.take(cmd["requests"], "join")
        return cmd

    engine = bridge._engine
    counts = p.ready.trace.probe._counts
    before = counts(engine)
    setup.ref.clean(engine)
    try:
        with (
            patch.object(worker, "_render_rows", head),
            patch.object(worker.JOINS, "_get", tail),
        ):
            obs.start = time.monotonic_ns()
            answer = adapter.complete_batch(
                initial,
                cancels=[threading.Event() for _ in initial],
                timeout=60,
                on_event=send,
                joins=joins,
            )
            elapsed = obs.now()
        need(
            [obs.id_map[q["request_id"]] for q in answer] == obs.arrival
            and not waiting
            and obs.batches == 1
            and obs.kinds.keys() == obs.id_map.keys(),
            "worker coverage",
        )
    finally:
        adapter.close()
    setup.ref.clean(engine)
    return {
        "arm": arm,
        "elapsed": elapsed,
        "arrival": obs.arrival,
        "batches": obs.batches,
        "kinds": {obs.id_map[k]: v for k, v in obs.kinds.items()},
        "takes": obs.takes,
        "jobs": obs.jobs,
        "text": pieces,
        "calls": obs.calls,
        "route": obs.route,
        "polls": obs.polls,
        "signal": obs.signal,
        "full": obs.keep,
        "counts": {k: v - before[k] for k, v in counts(engine).items()},
    }


def matched(w, source):
    need(
        0 < w["elapsed"] <= 65_000_000_000
        and encode(evidence.review.streams.signature(w))
        == encode(evidence.review.streams.signature(source)),
        "changed native path",
    )
    for t in setup.tasks(source["panel"]):
        k = t.key
        j = w["jobs"][k]
        need(
            encode(j["tokens"])
            == encode(source["jobs"][k]["tokens"])
            == encode([x[1] for x in j["worker"]])
            and j["reason"] == "eos"
            and j["finish"] == "stop"
            and len(w["text"][k]) == len(j["tokens"])
            and "".join(w["text"][k]) == t.expected,
            "changed output",
        )


def run(model, store, folder, receipts):
    native = setup.ref.environment(model)
    need(
        native
        == evidence.training_history._json(
            evidence.pinned(folder, "serial.json", evidence.collect.SERIAL)
        )["cpu"],
        "runtime drift",
    )
    evidence.pinned(folder, "replay-plan.md", PLAN)
    deps, data = evidence.remember(store, folder)
    fixed = mandate(data)
    with p.locked(store) as db:
        p.claim(db, "barrier_replay_claim", fixed["scope"], fixed, deps)
    waves = []
    with setup.ref.backend(model) as (bridge, tok):
        bridge._engine.prefill_batch = True
        try:
            for i, (source, order) in enumerate(
                zip(sources(data), fixed["arms"], strict=True)
            ):
                for arm in order:
                    print("begin", i, arm, file=sys.stderr, flush=True)
                    w = wave(bridge, tok, source, arm)
                    with (receipts / f"replay-{i}-{arm}.json").open("xb") as f:
                        f.write(encode(w) + b"\n")
                    matched(w, source)
                    waves.append(w)
                    print("verified", i, arm, file=sys.stderr, flush=True)
        finally:
            bridge._engine.prefill_batch = False
    need(
        native == setup.ref.environment(model) and fixed == mandate(data),
        "machine or source drift",
    )
    return {"waves": waves, "scope": sha(encode(fixed)), **p.plan.DENY}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model", "store", "folder", "receipts"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(encode(run(**vars(cli.parse_args()))).decode())
