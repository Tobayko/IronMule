"""One private CPU study. Require exact serial reference identities before HTTP."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_coupled_transfer as prior
from . import dream_cross as cross
from . import dream_cross_study as cstudy
from . import dream_ready_plan as prep
from . import dream_ready_study as rstudy
from . import dream_ready_trial as trial
from . import dream_stream_reference as ref

p, need = prior.p, prior.need
PARENT = "a5e244c9ec562aea12b2d51e7d6fa16a64d888be7e3eaf7bc7d220eca1a1c822"
PIN = "b6a3c52bb46a59b4451136041a04b6904376623db5c85dcccf54ef9b21b32cea"
SCHEDULE = ((0, 16, "AXFC"), (0, 7, "XCAF"), (1, 7, "CFXA"), (1, 16, "FACX"))


def tasks(panel):
    need(type(panel) is int and panel in (0, 1), "unknown set")
    j = 5 + panel * 2
    examples = cross.p.panel("repeat", (j, j + 1))
    by_key = {t.key: t for t in examples}
    by_key.update(
        {
            t.key: t
            for t in [
                cross.p.task("repeat", 1 + panel, 26, 5),
                cross.task(panel, 55),
                *[cross.task(i, 26) for i in range(24 + panel * 6, 30 + panel * 6)],
            ]
        }
    )
    groups = {
        width: [t for t in by_key.values() if t.key.split(".")[1] == str(width)]
        for width in (55, 26)
    }
    sequence = (55, 26, 26, 55, 26, 26, 26, 55, 26, 55, 26, 26, 55, 26, 26, 26)
    need(len(by_key) == 16 and len(groups[55]) == 5 and len(groups[26]) == 11, "cohort")
    return [groups[w].pop() for w in sequence]


def roster():
    all_tasks = tasks(0) + tasks(1)
    need(
        len({t.key for t in all_tasks}) == len({t.prompt for t in all_tasks}) == 32,
        "repeated prompt",
    )
    raw = [
        *cross.sealed.read("epyc-cross-http", cstudy.PIN)["reference"],
        *cross.sealed.read("epyc-ready-http", rstudy.PIN)["reference"],
        *[
            r + ["correct"]
            for r in cross.sealed.read("epyc-ready-preflight", prep.PIN)["answers"]
        ],
    ]
    index = {r[0]: r for r in raw}
    need(len(index) == len(raw), "ambiguous serial record")
    return {t.key: index[t.key] for t in all_tasks}


def ancestry(db):
    prior.prior.memory.parent(db)
    rows = [
        p.plan.record(db, "coupled_" + k)
        for k in ("transfer", "boundary", "lesson", "evidence", "claim")
    ]
    last, boundary, lesson, proof, claim = rows
    need(
        all(rows)
        and sha(encode(last["payload"])) == PARENT
        and last["dependencies"] == [boundary["id"], lesson["id"]]
        and boundary["dependencies"] == [lesson["id"], proof["id"], claim["id"]]
        and sha(encode(boundary["payload"])) == prior.PARENT
        and sha(encode(lesson["payload"])) == prior.prior.PARENT
        and lesson["payload"]["retire"] is True
        and last["payload"]["selection_prior"] is None
        and sha(db.read_artifact(last["id"], "transfer.json"))
        == last["payload"]["diagnostic"]
        and sha(db.read_artifact(boundary["id"], "boundary.json"))
        == boundary["payload"]["diagnostic"],
        "previous lesson mismatch",
    )
    return [r["id"] for r in rows[:3]]


def fixed():
    return {
        "scope": p.scope(
            "barrier_setup",
            "stream_reference",
            "wave_worker",
            "ready_trial",
            "ready",
            "cross",
            "coupled_transfer",
        ),
        "parent": PARENT,
        "forecast": PIN,
        "blocks": [list(x) for x in SCHEDULE],
        "maximum_ns": 65_000_000_000,
        "model": ref.prev.probe.MODEL,
        "serial": sha(encode(roster())),
        "tasks": [p.identity(t) for i in (0, 1) for t in tasks(i)],
        **p.plan.DENY,
    }


def verify(serial):
    _validate(serial, fixed())


def _validate(serial, expected):
    records = roster()
    need(
        serial["plan"] == sha(encode(expected))
        and serial["cpu"]["model"] == ref.prev.probe.MODEL
        and serial["cpu"]["native"] == ref_header()
        and not any(serial["cpu"][k] for k in ref.p.ready.trace.DENY),
        "machine or plan",
    )
    need(
        encode(serial["reference"]) == encode(records) and len(serial["ids"]) == 32,
        "serial response drift",
    )
    for t in tasks(0) + tasks(1):
        ids = serial["ids"][t.key]
        _, digest, answer, reason, quality = records[t.key]
        need(
            len(ids) == int(t.key.split(".")[1])
            and sha(encode(ids)) == digest
            and quality == "correct"
            and reason == "eos"
            and len(answer) == len(t.expected) + 1,
            "bad enrollment",
        )


def ref_header():
    libs = p.ready.trace.build.LIBS
    return {
        "llama_backend_init": libs["llama"],
        "ggml_backend_reg_count": libs["ggml"],
        "ggml_init": libs["ggml-base"],
        "backend/CPU": libs["ggml-cpu"],
    }


def measure(model, store, forecast):
    need(sha(forecast.read_bytes()) == PIN, "unbound question")
    native = ref.environment(model)
    with p.locked(store) as db:
        deps = ancestry(db)
        plan = fixed()
        p.claim(db, "barrier_serial_claim", plan["scope"], plan, deps)
    with ref.backend(model) as (bridge, tok):
        events = tasks(0) + tasks(1)
        ids = {t.key: cross.p.render(tok, t) for t in events}
        rows = trial.reference(bridge._engine, tok, events)
        serial = {
            "plan": sha(encode(plan)),
            "cpu": native,
            "ids": ids,
            "reference": {r[0]: r for r in rows},
        }
    need(native == ref.environment(model) and plan == fixed(), "runtime drift")
    verify(serial)
    return serial


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    for k in ("model", "store", "forecast"):
        parser.add_argument("--" + k, required=True, type=Path)
    print(encode(measure(**vars(parser.parse_args()))).decode())
