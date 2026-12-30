"""Reproduce the registered experiment and journal its independent diagnostics."""

import argparse
import fcntl
import os
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_wave as plan
from . import dream_wave_archive as archive
from . import dream_wave_diagnosis as diagnosis
from . import dream_wave_forecast as forecast
from . import dream_wave_limits as limits
from . import dream_wave_meta as meta
from . import dream_wave_review as grade

need = plan.need
PIN = "a616978b5aa38ba637cb46da99119504afd5fc970111511be27f4f570dfd030d"


def revision():
    return {
        p.name: sha(p.read_bytes())
        for p in (
            plan.ROOT / f"dream_wave_{suffix}.py"
            for suffix in (
                "archive",
                "diagnosis",
                "forecast",
                "limits",
                "meta",
                "review",
                "study",
            )
        )
    }


def save(db, stage, scope, payload, deps, files):
    row = plan.record(db, stage)
    if row is None:
        db.append("wave." + stage, scope, payload, dependencies=deps, artifacts=files)
        row = plan.record(db, stage)
    need(
        row["scope"] == scope
        and row["dependencies"] == deps
        and encode(row["payload"]) == encode(payload)
        and set(row["artifacts"]) == set(files)
        and all(db.read_artifact(row["id"], k) == v for k, v in files.items()),
        "changed " + stage,
    )
    return row["id"]


def compute(cpu, projection, http):
    d = diagnosis.analyze(cpu)
    t = meta.replay([b for b in cpu["blocks"] if b["load"] == "all_16"])
    gpu = archive.review(projection, http)
    queue = forecast.review(projection, http)
    impact = limits.review(http)
    decision = diagnosis.decide(cpu, d, t, gpu, queue, impact)
    return {
        "cpu": cpu,
        "diagnosis": d,
        "transfer": t,
        "gpu": gpu,
        "queue": queue,
        "impact": impact,
        "decision": decision,
    }


def audit(db, tok, *, restore=False):
    db.verify()
    anchor, design = plan.parent(db)
    parent = plan.prior.record(db, "http")
    need(
        sha(db.read_artifact(parent["id"], "http.json")) == archive.noise.HISTORY,
        "HTTP ancestry",
    )
    claim = plan.record(db, "claim")
    need(restore or claim, "no local claim")
    scope = plan.scope()
    versions = revision()
    raw = archive.noise.read("epyc-wave", PIN)
    cpu = grade.regrade(raw, design, tok)
    projection = archive.load()
    result = compute(cpu, projection, archive.noise.history())
    need(versions == revision() and scope == plan.scope(), "source drift")
    start = save(db, "claim", scope, design, [anchor], {})
    local = save(
        db,
        "result",
        {"raw": PIN, "review": versions},
        cpu,
        [start],
        {"cpu.json": encode(raw) + b"\n"},
    )
    diag = save(db, "diagnosis", versions, result["diagnosis"], [local], {})
    transfer = save(db, "transfer", versions, result["transfer"], [local], {})
    controls = save(
        db,
        "controls",
        {"raw": archive.PIN, "review": versions},
        result["gpu"],
        [parent["id"]],
        {"groups.json": encode(projection) + b"\n"},
    )
    queue = save(db, "forecast", versions, result["queue"], [controls], {})
    impact = save(db, "impact", versions, result["impact"], [parent["id"]], {})
    save(
        db,
        "decision",
        versions,
        result["decision"],
        [diag, transfer, queue, controls, impact],
        {},
    )
    db.verify()
    return result


def review(model, store, *, restore=False):
    plan.study.review(model, store)
    from ironmule.gguf_tokenizer import GgufTokenizer

    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        with closing(GgufTokenizer(str(model.resolve(strict=True)))) as tok:
            return audit(db, tok, restore=restore)
    finally:
        os.close(fd)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--restore-receipts", action="store_true")
    opt = p.parse_args()
    print(encode(review(opt.model, opt.store, restore=opt.restore_receipts)).decode())
