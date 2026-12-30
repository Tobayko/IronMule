"""Regrade the direct CPU candidate and link a separate archived device diagnosis."""

import argparse
import fcntl
import os
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode
from ironmule.experience import Memory

from . import dream_cold as plan
from . import dream_cold_gpu as gpu
from . import dream_cold_review as check

need = plan.need
PINS = {
    "run": "6c7e582bdcbfec843f1bfa0e2f7f7ee7451e53b68ae01f1a07422ddbadd7cf0e",
    "receipts": "5c296c9cf0107b421b8793278056f1f4df10f962f1528fdcd157f99131cfd9f8",
}


def read(name):
    return plan.old.old.prior.sealed.read("epyc-cold-" + name, PINS[name])


def assess(design, tok, archive):
    raw = read("run")
    receipt = read("receipts")
    check.checkpoints(raw, receipt)
    evidence, timing = check.review(raw, design, tok)
    verdict = check.diagnose(timing, design)
    device = gpu.analyze(archive)
    return (
        raw,
        receipt,
        {"evidence": evidence, "timing": timing, "decision": verdict, "device": device},
    )


def review(model, store, archive, *, restore=False):
    from ironmule.gguf_tokenizer import GgufTokenizer

    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        parents, design = plan.design(db)
        need(restore or plan.record(db, "claim"), "unclaimed study")
        version = plan.scope("review", "study", "gpu")
        with closing(GgufTokenizer(str(model.resolve(strict=True)))) as tok:
            raw, timeline, result = assess(design, tok, archive)
        need(
            version == plan.scope("review", "study", "gpu")
            and plan.design(db) == (parents, design),
            "source drift",
        )
        start = plan.save(db, "claim", design["trial"], design, parents)
        checked = plan.save(
            db,
            "evidence",
            {"pins": PINS, "audit": version},
            result["evidence"],
            [start],
            {
                "run.json": encode(raw) + b"\n",
                "receipts.json": encode(timeline) + b"\n",
            },
        )
        decision = plan.save(
            db,
            "decision",
            version,
            result["decision"],
            [start, checked],
            {"timing.json": encode(result["timing"]) + b"\n"},
        )
        plan.save(
            db,
            "device",
            {"capture": result["device"]["capture_sha256"], "audit": version},
            result["device"],
            [decision],
        )
        db.verify()
        return result
    finally:
        os.close(fd)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--store", type=Path, required=True)
    cli.add_argument("--profile", type=Path, required=True)
    args = cli.parse_args()
    print(encode(review(args.model, args.store, args.profile)).decode())
