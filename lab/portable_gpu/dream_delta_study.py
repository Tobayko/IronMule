"""Reproduce the two-thread diagnosis. Previous trials and the Watcher are immutable."""

import argparse
import fcntl
import os
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode
from ironmule.experience import Memory

from . import dream_delta as plan
from . import dream_delta_review as review_trace

need = plan.need
PINS = {
    "probe": "e05b2770837c50516069e51ab21e0b718167732928ab5e6aaa1c3f2153f95f84",
    "receipts": "81173b5a4b4275043c619523d9d6f25f498404959c83f29e537001b5665db79a",
}


def read(name):
    return plan.old.prior.sealed.read("epyc-delta-" + name, PINS[name])


def assess(design, tok):
    raw = read("probe")
    receipt = read("receipts")
    review_trace.checkpoints(raw, receipt)
    result = review_trace.regrade(raw, design, tok)
    return (
        raw,
        receipt,
        {"probe": result, "decision": review_trace.diagnose(raw, design)},
    )


def review(model, store, *, restore=False):
    plan.bound.remember(store)
    from ironmule.gguf_tokenizer import GgufTokenizer

    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        parents, design = plan.design(db)
        need(restore or plan.record(db, "claim"), "unclaimed study")
        version = plan.scope("review", "study", "gpu")
        with closing(GgufTokenizer(str(model.resolve(strict=True)))) as tok:
            raw, timeline, result = assess(design, tok)
        need(
            version == plan.scope("review", "study", "gpu")
            and plan.design(db) == (parents, design),
            "source drift",
        )
        start = plan.save(db, "claim", design["trial"], design, parents)
        forecast = plan.save(
            db,
            "forecast",
            {"pin": PINS["receipts"]},
            raw["forecast"],
            [start],
            {"receipts.json": encode(timeline) + b"\n"},
        )
        probe = plan.save(
            db,
            "probe",
            {"pin": PINS["probe"], "audit": version},
            result["probe"],
            [start, forecast],
            {"probe.json": encode(raw) + b"\n"},
        )
        plan.save(db, "decision", version, result["decision"], [probe, forecast])
        db.verify()
        return result
    finally:
        os.close(fd)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--store", type=Path, required=True)
    args = cli.parse_args()
    print(encode(review(args.model, args.store)).decode())
