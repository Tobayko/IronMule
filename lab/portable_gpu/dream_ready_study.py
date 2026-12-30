"""Reproduce the CPU and local wire evidence. Only a diagnostic is emitted."""

import argparse
import fcntl
import os
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode
from ironmule.experience import Memory

from . import dream_ready as p
from . import dream_ready_feedback as feedback
from . import dream_ready_path as path
from . import dream_ready_plan as plan
from . import dream_ready_review as grade
from . import dream_wave_study as parent

PIN = "af03a98c6cbb859096b39804966436473514d31a4d886e6c31e7a406f29a1f4a"


def revision():
    return p.scope("calls", "review", "feedback", "path", "study")


def audit(db, tok, *, restore=False):
    versions = revision()
    scope = plan.scope()
    receipt, gate = plan.enroll(db, tok, restore=restore)
    design = plan.proposal(gate)
    p.need(restore or p.record(db, "dispatch"), "missing trial")
    raw = plan.sealed.read("epyc-ready-http", PIN)
    report = grade.regrade(raw, design, tok)
    decision = feedback.diagnose(report, design)
    if not report["stopped"]:
        decision["overlap"] = path.analyze(raw, report)
    p.need(revision() == versions and scope == plan.scope(), "source drift")
    start = plan.save(db, "dispatch", scope, design, [receipt], {})
    local = plan.save(
        db,
        "http",
        {"raw": PIN, "check": versions},
        report,
        [start],
        {"http.json": encode(raw) + b"\n"},
    )
    plan.save(db, "decision", versions, decision, [receipt, local], {})
    db.verify()
    return {"preflight": gate, "http": report, "decision": decision}


def review(model, store, *, restore=False):
    parent.review(model, store)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--restore-receipts", action="store_true")
    args = parser.parse_args()
    print(
        encode(review(args.model, args.store, restore=args.restore_receipts)).decode()
    )
