"""Reproduce the one-shot observer check. No serving changes or provider access."""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_stream_collect as collect
from . import dream_stream_review as review
from . import dream_stream_score as score

p, need = collect.p, collect.need
PINS = {
    "serial": collect.SERIAL,
    "http": "964db68d90df499a465f7ca89532eb000974945f0b7ad1c9cf26a28a3e2df12e",
    "inputs": "f796aac04700e972c46e9349af4e81daede15da003f09af5e1995de2bd03984e",
}


def read(k):
    path = p.ROOT / "results" / ("epyc-stream-" + k + "-20261226.json")
    value = path.read_bytes()
    need(sha(value) == PINS[k], "changed stream artifact")
    data = json.loads(value)
    need(encode(data) + b"\n" == value, "noncanonical stream data")
    return data


def assess(data, serial, inputs):
    from . import epyc_parent

    http_scope, serial_scope = collect.scope(), collect.ref.scope()
    if data["source"] != http_scope or serial["source"] != serial_scope:
        need(sha(encode(data) + b"\n") == PINS["http"], "changed stream artifact")
        http_scope = epyc_parent.scope(http_scope)
        serial_scope = epyc_parent.scope(serial_scope)
    need(
        sha(encode(serial) + b"\n") == collect.SERIAL
        and data["source"] == http_scope
        and serial["source"] == serial_scope
        and data["cpu"] == serial["cpu"]
        and data["plan"] == serial["plan"]
        and data["stopped"] is None,
        "incomplete or changed capture",
    )
    need(
        inputs.keys() == serial["rows"].keys() == p.unique().keys()
        and all(
            sha(encode(ids)) == serial["rows"][k][0]
            and serial["rows"][k][-1] is True
            and serial["rows"][k][2] == "eos"
            for k, ids in inputs.items()
        ),
        "prompt enrollment",
    )
    waves = data["waves"]
    need(len(waves) == 32, "partial panel")
    seen = set()
    panels = []
    count = tokens = instrumented = 0
    for i, (seed, case, order) in enumerate(p.panels()):
        block = waves[4 * i : 4 * i + 4]
        tasks = p.tasks(seed, case)
        ids = {t.key: inputs[p.identity(t)] for t in tasks}
        for wave, arm in zip(block, order, strict=True):
            stats = review.review(
                wave, (seed, case, arm), tasks, ids, serial["rows"], seen
            )
            instrumented += stats["calls"] if stats else 0
            count += len(wave["route"])
            tokens += sum(c["tokens"] for c in wave["clients"].values())
        panels.append(score.compare(block))
    return {
        "panels": panels,
        "evidence": {
            "waves": len(waves),
            "references": len(inputs),
            "http_answers": len(seen),
            "http_tokens_with_eos": tokens,
            "native_calls": count,
            "timed_native_calls": instrumented,
            "pins": PINS,
        },
        "decision": score.decision(panels),
    }


def replay():
    return assess(read("http"), read("serial"), read("inputs"))


def audit():
    return p.scope(
        "stream_study", "stream_review", "stream_score", "ready_review", "ready_calls"
    )


def remember(model, store, *, restore=False):
    from ironmule.gguf_tokenizer import GgufTokenizer

    with model.open("rb") as f:
        need(
            hashlib.file_digest(f, "sha256").hexdigest() == p.ready.trace.probe.MODEL,
            "wrong tokenizer",
        )
    with p.locked(store) as db:
        code = audit()
        result = replay()
        data = read("http")
        with closing(GgufTokenizer(str(model))) as tok:
            receipt, fixed, _ = collect.qualify(
                db, encode(read("serial")) + b"\n", tok, restore=restore
            )
            need(collect.ref.widths(tok) == read("inputs"), "tokenizer drift")
        need(restore or p.plan.record(db, "stream_dispatch"), "no dispatch")
        dep = p.plan.save(db, "stream_dispatch", collect.scope(), fixed, [receipt])
        need(data["plan"] == sha(encode(fixed)) and audit() == code, "changed study")
        node = p.plan.save(
            db,
            "stream_evidence",
            code,
            result["evidence"],
            [dep],
            {
                "http.json": encode(data) + b"\n",
                "inputs.json": encode(read("inputs")) + b"\n",
            },
        )
        p.plan.save(
            db,
            "stream_decision",
            code,
            result["decision"],
            [node],
            {"panels.json": encode(result["panels"]) + b"\n"},
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--store", type=Path)
    opt = cli.parse_args()
    need((opt.model is None) == (opt.store is None), "incomplete replay parameters")
    result = remember(opt.model, opt.store) if opt.model is not None else replay()
    print(encode(result).decode())
