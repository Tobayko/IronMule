"""Consume one factorial study. The journal binds the fit before held execution."""

import argparse
import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_factor_fit as model

worker, plan, need = model.worker, model.plan, model.need
p = plan.p
SERIAL = "fb0ae1b1c5f15debb769267e5cb71acdae82b4b30f40da52481d85bd3cb30aa3"


def serial_record(db, folder, *, restore=False):
    proof = plan.previous.evidence
    protocol = proof.pinned(folder, "protocol.md", plan.PIN)
    raw = proof.pinned(folder, "serial.json", SERIAL)
    serial = proof.training_history._json(raw)
    plan.verify(serial)
    fixed = plan.mandate()
    deps = plan.ancestry(db)
    need(restore is True or p.plan.record(db, "factor_serial_claim"), "no serial claim")
    claim = p.plan.save(db, "factor_serial_claim", fixed["scope"], fixed, deps)
    rid = p.plan.save(
        db,
        "factor_serial",
        fixed["scope"],
        {"serial": SERIAL, **p.plan.DENY},
        [claim, *deps],
        {"serial.json": raw, "protocol.md": protocol},
    )
    return rid, serial


def mandate():
    return {
        "scope": p.scope(
            "factor_capture",
            "factor_fit",
            "factor_worker",
            "barrier_audit",
            "barrier_replay",
            "barrier_http",
            "stream_http",
            "stream_reference",
            "stream_review",
            "ready_review",
            "ready_calls",
            "ready_transport",
            "match_worker",
        ),
        "serial": SERIAL,
        "plan": sha(encode(plan.mandate())),
        "waves": 40,
        **p.plan.DENY,
    }


def commit(db, fixed, learned, cid, rid):
    return p.plan.save(db, "factor_fit", fixed["scope"], learned, [cid, rid])


def run(model_path, store, folder, receipts):
    fixed = mandate()
    with p.locked(store) as db:
        rid, serial = serial_record(db, folder)
        need(plan.base.ref.environment(model_path) == serial["cpu"], "runtime drift")
        cid = p.claim(db, "factor_claim", fixed["scope"], fixed, [rid])
    blocks = []
    train = []
    locked = None
    with plan.base.ref.backend(model_path) as (bridge, tok):
        bridge._engine.prefill_batch = True
        try:
            for i, spec in enumerate(plan.SCHEDULE):
                panel, lead, order = spec
                if i == 4:
                    locked = model.fit(train)
                    with p.locked(store) as db:
                        commit(db, fixed, locked, cid, rid)
                    with (receipts / "fit.json").open("xb") as f:
                        f.write(encode(locked) + b"\n")
                    print("committed", sha(encode(locked)), file=sys.stderr, flush=True)
                need(i < 4 or locked is not None, "premature holdout")
                records = []
                for arm in order:
                    print("start", i, arm, file=sys.stderr, flush=True)
                    r = worker.measure(bridge, tok, panel, lead, arm)
                    with (receipts / f"{i}-{arm}.json").open("xb") as f:
                        f.write(encode(r) + b"\n")
                    records.append(r)
                    worker.review(r, (panel, lead, arm), serial, records[0]["wave"])
                    print("verified", i, arm, file=sys.stderr, flush=True)
                if i < 4:
                    train.append(model.block(records, spec, serial))
                blocks.append(records)
        finally:
            bridge._engine.prefill_batch = False
    need(
        fixed == mandate()
        and plan.base.ref.environment(model_path) == serial["cpu"]
        and locked == model.fit(train),
        "changed experiment",
    )
    return {"scope": sha(encode(fixed)), "blocks": blocks, "fit": locked, **p.plan.DENY}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model_path", "store", "folder", "receipts"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(encode(run(**vars(cli.parse_args()))).decode())
