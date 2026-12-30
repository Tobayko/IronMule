"""Consume a single bounded measurement in an isolated CPU controller."""

import argparse
import json
import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_barrier_http as transport
from . import dream_barrier_model as learning

setup = learning.setup
p, need = setup.p, setup.need
SERIAL = "f6f96c891580937d1af1687e19a267adbe196778a5110315f04f256eac3c4623"


def code():
    return p.scope(
        "barrier_setup",
        "barrier_collect",
        "barrier_model",
        "barrier_http",
        "stream_http",
        "stream_reference",
        "ready_http",
        "ready_transport",
        "wave_worker",
    )


def serial_record(db, raw, *, restore=False):
    need(sha(raw) == SERIAL, "serial pin")
    fixed = setup.fixed()
    deps = setup.ancestry(db)
    need(
        restore is True or p.plan.record(db, "barrier_serial_claim"),
        "no serial authorization",
    )
    sid = p.plan.save(db, "barrier_serial_claim", fixed["scope"], fixed, deps)
    setup.verify(json.loads(raw))
    return p.plan.save(
        db,
        "barrier_serial",
        fixed["scope"],
        {"sha256": SERIAL, **p.plan.DENY},
        [sid, *deps],
        {"serial.json": raw},
    )


def mandate():
    return {
        "protocol": sha(encode(setup.fixed())),
        "serial": SERIAL,
        "scope": code(),
        "waves": 16,
        **p.plan.DENY,
    }


def correct(w, tasks, ref):
    for task in tasks:
        k = task.key
        j, c = w["jobs"][k], w["clients"][k]
        if not (
            encode(j["tokens"]) == encode(ref[k][2])
            and j["reason"] == "eos"
            and c["reason"] == "stop"
            and task.grade(c["answer"])
            and c["answer"] == task.expected
        ):
            return False
    return True


def run(model, store, serial, folder):
    raw = serial.read_bytes()
    need(sha(raw) == SERIAL, "changed enrollment")
    source = json.loads(raw)
    need(setup.ref.environment(model) == source["cpu"], "runtime mismatch")
    with p.locked(store) as db:
        rid = serial_record(db, raw)
        fixed = mandate()
        cid = p.claim(db, "barrier_http_claim", code(), fixed, [rid])
    blocks = []
    with setup.ref.backend(model) as (bridge, tok):
        engine = bridge._engine
        engine.prefill_batch = True
        try:
            for index, (panel, lead, order) in enumerate(setup.SCHEDULE):
                if index == 2:
                    learned = learning.fit(blocks)
                    with p.locked(store) as db:
                        p.claim(db, "barrier_fit", code(), learned, [cid, rid])
                    with (folder / "fit.json").open("xb") as f:
                        f.write(encode(learned) + b"\n")
                tasks = setup.tasks(panel)
                need(
                    all(
                        setup.cross.p.render(tok, t) == source["ids"][t.key]
                        for t in tasks
                    ),
                    "input drift",
                )
                group = []
                for arm in order:
                    print("begin", index, lead, arm, file=sys.stderr, flush=True)
                    setup.ref.clean(engine)
                    wave = transport.wave(model, bridge, tok, panel, lead, arm)
                    setup.ref.clean(engine)
                    with (folder / f"wave-{index}-{arm}.json").open("xb") as f:
                        f.write(encode(wave) + b"\n")
                    need(
                        0 < wave["elapsed"] <= setup.fixed()["maximum_ns"]
                        and correct(wave, tasks, source["reference"]),
                        "time or accuracy",
                    )
                    group.append(wave)
                    print("verified", index, lead, arm, file=sys.stderr, flush=True)
                blocks.append(group)
        finally:
            engine.prefill_batch = False
    need(
        mandate() == fixed and setup.ref.environment(model) == source["cpu"],
        "source or host drift",
    )
    return {
        "blocks": blocks,
        "fit": learned,
        "scope": sha(encode(fixed)),
        **p.plan.DENY,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model", "store", "serial", "folder"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(encode(run(**vars(cli.parse_args()))).decode())
