"""One controlled follow-up to the failed 16-way checkpoint transfer."""

import argparse
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_barrier_audit as previous
from . import dream_barrier_study as archive
from . import dream_cold as cold
from . import dream_cold_study as cold_data
from . import dream_delta as delta
from . import dream_delta_ablation as shadow_data
from . import dream_delta_shadow as shadow
from . import dream_delta_study as delta_data
from . import dream_prompt as prompt
from . import dream_prompt_study as prompt_data

p, need, base = previous.p, previous.need, previous.setup
PIN = "17e3c2596954b3a2284830760365ede24b307a15574c64a8545868f4a39d7907"
PARENT = "33dc366dc97bcc19ba3f32ccb23f302cbda609f9e7467e1ce85a2d3aed102d0b"
SCHEDULE = (
    (0, 16, "APDBX"),
    (0, 7, "XDBPA"),
    (1, 7, "APBDX"),
    (1, 16, "XBDPA"),
    (2, 7, "ADPBX"),
    (2, 16, "XDBPA"),
    (3, 16, "APBDX"),
    (3, 7, "XBPDA"),
)
CONFIG = {"A": [2, 2], "P": [1, 2], "D": [2, 1], "B": [1, 1], "X": [2, 2]}
CAP = 30_000_000_000


def tasks(panel):
    need(type(panel) is int and panel in range(4), "unknown panel")
    pool = (prompt, delta, cold, shadow)[panel].tasks()
    by_width = {
        width: iter([t for t in pool if int(t.key.split(".")[1]) == width])
        for width in (26, 55)
    }
    return [next(by_width[int(t.key.split(".")[1])]) for t in base.tasks(0)]


def register():
    rows = [
        *prompt_data.read("stock")["reference"],
        *delta_data.read("probe")["reference"],
        *cold_data.read("run")["workers"]["A"]["reference"],
        *shadow_data.read("shadow")["reference"],
    ]
    index = {r[0]: r for r in rows}
    jobs = [j for panel in range(4) for j in tasks(panel)]
    prior = base.tasks(0) + base.tasks(1)
    need(
        len(index) == len(rows) == 120
        and all(
            len({getattr(t, k) for t in jobs} - {getattr(t, k) for t in prior}) == 64
            for k in ("key", "prompt", "expected")
        ),
        "overlapping enrollment",
    )
    refs = {t.key: index[t.key] for t in jobs}
    old = archive.read("serial")["reference"]
    need(
        len({r[1] for r in refs.values()} - {r[1] for r in old.values()}) == 64
        and all(r[3:] == ["eos", "correct"] and len(r[2]) == 6 for r in refs.values()),
        "serial identity",
    )
    return jobs, refs


def ancestry(db):
    base.ancestry(db)
    branch, proof, lesson, claim = [
        p.plan.record(db, "barrier_" + name)
        for name in ("branch", "replay_evidence", "lesson", "replay_claim")
    ]
    need(
        all((branch, proof, lesson, claim))
        and sha(encode(branch["payload"])) == PARENT
        and branch["dependencies"] == [proof["id"], lesson["id"], claim["id"]]
        and lesson["payload"]["retire"] is True
        and lesson["payload"]["selection_prior"] is None
        and sha(db.read_artifact(proof["id"], "worker.json")) == previous.PIN,
        "unverified V94",
    )
    return [branch["id"], proof["id"], lesson["id"]]


def mandate():
    jobs, refs = register()
    return {
        "scope": p.scope(
            "factor_plan",
            "barrier_setup",
            "barrier_audit",
            "barrier_study",
            "stream_reference",
            "wave_worker",
            "ready_trial",
            "cold",
            "delta",
            "delta_shadow",
            "prompt",
        ),
        "parent": PARENT,
        "protocol": PIN,
        "panel_order": [list(x) for x in SCHEDULE],
        "modes": CONFIG,
        "limit_ns": CAP,
        "roster": sha(encode(refs)),
        "order": [j.key for j in jobs],
        **p.plan.DENY,
    }


def verify(serial):
    jobs, refs = register()
    need(
        set(serial) == {"scope", "cpu", "ids", "reference"}
        and serial["scope"] == sha(encode(mandate()))
        and encode(serial["cpu"]) == encode(archive.read("serial")["cpu"])
        and encode(serial["reference"]) == encode(refs)
        and serial["ids"].keys() == refs.keys(),
        "serial references or device",
    )
    for t in jobs:
        ids = serial["ids"][t.key]
        need(
            len(ids) == int(t.key.split(".")[1]) and sha(encode(ids)) == refs[t.key][1],
            "serial ids",
        )


def measure(model, store, folder):
    previous.evidence.pinned(folder, "protocol.md", PIN)
    fixed = mandate()
    cpu = base.ref.environment(model)
    need(encode(cpu) == encode(archive.read("serial")["cpu"]), "machine mismatch")
    with p.locked(store) as db:
        p.claim(db, "factor_serial_claim", fixed["scope"], fixed, ancestry(db))
    jobs, _ = register()
    with base.ref.backend(model) as (bridge, tok):
        ids = {t.key: p.ready.render(tok, t) for t in jobs}
        rows = base.trial.reference(bridge._engine, tok, jobs)
    need(
        base.ref.environment(model) == cpu and [r[0] for r in rows] == fixed["order"],
        "serial scope",
    )
    data = {
        "scope": sha(encode(fixed)),
        "cpu": cpu,
        "ids": ids,
        "reference": {r[0]: r for r in rows},
    }
    verify(data)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model", "store", "folder"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(encode(measure(**vars(cli.parse_args()))).decode())
