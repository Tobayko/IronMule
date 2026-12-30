"""Consume a single local CPU measurement claim. No scheduler intervention."""

import argparse
import json
import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_stream as p
from . import dream_stream_http as transport
from . import dream_stream_reference as ref

need = p.need
SERIAL = "e0bc474f230e88792afb24f903b4f10453720cb87a1ea25ec9c6e8487f226274"


def scope():
    return p.scope(
        "wave_worker",
        "stream_reference",
        "stream_http",
        "stream_collect",
        "ready_transport",
        "ready_http",
    )


def qualify(db, serial, tok, *, restore=False):
    dep, fixed = p.design(db)
    need(sha(serial) == SERIAL, "wrong reference")
    data = json.loads(serial)
    need(
        data["plan"] == sha(encode(fixed)) and data["source"] == ref.scope(),
        "reference source",
    )
    ids = ref.widths(tok)
    rows = data["rows"]
    need(rows.keys() == ids.keys(), "reference coverage")
    for k, t in p.unique().items():
        digest, tokens, reason, answer, correct = rows[k]
        text, ok = p.decode(tok, t, tokens)
        need(
            correct is True
            and ok
            and answer == sha(encode(text))
            and digest == sha(encode(ids[k]))
            and reason == "eos",
            "invalid reference",
        )
    need(restore or p.plan.record(db, "stream_serial"), "missing serial claim")
    rid = p.plan.save(db, "stream_serial", ref.scope(), fixed, [dep])
    receipt = p.plan.save(
        db,
        "stream_reference",
        scope(),
        {"serial": SERIAL, "tasks": len(rows), **p.plan.DENY},
        [rid],
        {"serial.json": serial},
    )
    return receipt, fixed, data


def matches(wave, tasks, rows):
    for t in tasks:
        expected = rows[p.identity(t)]
        job = wave["jobs"][t.key]
        client = wave["clients"][t.key]
        if not (
            expected[1] == job["tokens"]
            and job["reason"] == "eos"
            and client["reason"] == "stop"
            and expected[3] == sha(encode(client["answer"]))
            and t.grade(client["answer"])
        ):
            return False
    return True


def run(model, store, serial):
    header = ref.environment(model)
    code = scope()
    with p.locked(store) as db, ref.backend(model) as (bridge, tok):
        receipt, fixed, data = qualify(db, serial, tok)
        need(data["cpu"] == header, "CPU drift")
        p.claim(db, "stream_dispatch", code, fixed, [receipt])
        waves = []
        result = {
            "plan": sha(encode(fixed)),
            "cpu": header,
            "source": code,
            "waves": waves,
            "stopped": None,
        }
        engine = bridge._engine
        engine.prefill_batch = True
        try:
            for seed, case, order in p.panels():
                tasks = p.tasks(seed, case)
                for arm in order:
                    print(
                        "probe",
                        len(waves) + 1,
                        seed,
                        case,
                        arm,
                        file=sys.stderr,
                        flush=True,
                    )
                    ref.clean(engine)
                    wave = transport.wave(model, bridge, tok, tasks, arm)
                    ref.clean(engine)
                    need(wave["elapsed"] <= fixed["max_wave_ns"], "time budget")
                    waves.append({"seed": seed, "case": case, **wave})
                    if not matches(wave, tasks, data["rows"]):
                        result["stopped"] = "quality"
                        return result
        finally:
            engine.prefill_batch = False
    need(scope() == code and ref.environment(model) == header, "runtime drift")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--store", type=Path, required=True)
    cli.add_argument("--serial", type=Path, required=True)
    cli.add_argument("--collect", action="store_true", required=True)
    opt = cli.parse_args()
    print(encode(run(opt.model, opt.store, opt.serial.read_bytes())).decode())
