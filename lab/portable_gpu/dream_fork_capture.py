"""Consume one isolated CPU experiment. Freeze the fit before any held wave."""

import argparse
import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_fork_worker as worker

plan, model, need = worker.plan, worker.model, worker.need
p = plan.p
SERIAL = "fea9f10833dc381a462c56d02791696e619197f152bb244c5ba913d0a0283006"
DESIGN = "f44c93a57c0a230376540d1208111ecba746cf4d4c7972375131ca4569cb4023"
ORACLE = "a019fddf5987c6ef5a379f5d63b1cbbe345d66a10777c2a70d6c569417740049"


def bind(db, folder, *, restore=False):
    blobs = {
        k: plan.proof.pinned(folder, k, v)
        for k, v in (
            ("serial.json", SERIAL),
            ("protocol.md", plan.PIN),
            ("design.md", DESIGN),
            ("oracle.py", ORACLE),
        )
    }
    data = plan.proof.training_history._json(blobs["serial.json"])
    plan.verify(data)
    fixed = plan.mandate()
    need(restore or p.plan.record(db, "fork_serial_claim"), "no enrollment")
    claim = p.plan.save(db, "fork_serial_claim", fixed["scope"], fixed, plan.deps(db))
    rid = p.plan.save(
        db,
        "fork_serial",
        fixed["scope"],
        {
            "serial": SERIAL,
            "enrollment": plan.PIN,
            "design": DESIGN,
            "oracle": ORACLE,
            **p.plan.DENY,
        },
        [claim],
        blobs,
    )
    return rid, data


def mandate():
    scope = p.scope(
        "fork_fit",
        "fork_worker",
        "fork_capture",
        "barrier_audit",
        "barrier_replay",
        "barrier_http",
        "stream_http",
        "stream_review",
        "ready_transport",
        "match_worker",
    )
    scope["ironmule/ggml_selection.py"] = sha(Path(worker.reader.__file__).read_bytes())
    return {
        "scope": scope,
        "serial": SERIAL,
        "plan": sha(encode(plan.mandate())),
        "design": DESIGN,
        "schedule": list(model.SCHEDULE),
        "waves": 28,
        **p.plan.DENY,
    }


INTERRUPTION = {
    "initial-capture.py": "3ffb8a37ddb5eebb9459e0be62d379803dec996791906d71fbaafd0a9211e91f",
    "initial-worker.py": "85becfff0c13d662e288e7ed5cf69679c3c64ba6799434849296f5d7e9230ee6",
    "0-16-Q.json": "ff6f32d163999dd41a07865b2b34c4ce7eee17e39f5e69dde050e7fdd5ddf55d",
}


def continuation(db, folder, serial, rid, *, restore=False):
    """The first recorded wave finished. Only its postprocessing lacked the panel label."""
    files = {k: plan.proof.pinned(folder, k, v) for k, v in INTERRUPTION.items()}
    prior = mandate()
    for part in ("worker", "capture"):
        prior["scope"]["lab/portable_gpu/dream_fork_" + part + ".py"] = sha(
            files["initial-" + part + ".py"]
        )
    need(
        sha(encode(prior))
        == "8875eb6bd1aefff52f516f2fc138242ce787f5d8b63886b2e2a826cbb762baca",
        "wrong interrupted plan",
    )
    need(restore or p.plan.record(db, "fork_claim"), "no original claim")
    cid = p.plan.save(db, "fork_claim", prior["scope"], prior, [rid])
    row = plan.proof.training_history._json(files["0-16-Q.json"])
    worker.verify(row, (0, 16, "Q"), serial, None, row["wave"])
    need(plan.TRAIN[0] == (0, 16), "wrong continuation position")
    fixed = mandate()
    need(
        restore
        or (
            p.plan.record(db, "fork_resume") is None
            and p.plan.record(db, "fork_fit") is None
        ),
        "continuation consumed",
    )
    resumed = p.plan.save(
        db,
        "fork_resume",
        fixed["scope"],
        {
            **fixed,
            "preserved": INTERRUPTION,
            "remaining": 27,
            "diagnosis": "missing_review_panel",
        },
        [cid, rid],
        files,
    )
    return resumed, row


def run(model_path, store, folder, receipts):
    fixed = mandate()
    with p.locked(store) as db:
        rid, serial = bind(db, folder)
        need(plan.base.ref.environment(model_path) == serial["cpu"], "runtime drift")
        need(
            [x.name for x in receipts.iterdir()] == ["0-16-Q.json"],
            "unexpected receipt",
        )
        plan.proof.pinned(receipts, "0-16-Q.json", INTERRUPTION["0-16-Q.json"])
        cid, first = continuation(db, folder, serial, rid)
    weights = None
    train, held, shadow = [first], [], []
    with plan.base.ref.backend(model_path) as (bridge, tok):
        need(bridge._engine.n_vocab == serial["vocab"], "wrong logit count")
        bridge._engine.prefill_batch = True
        try:

            def capture(panel, lead, arm, control=None):
                print("begin", panel, lead, arm, file=sys.stderr, flush=True)
                r = worker.measure(bridge, tok, panel, lead, arm, weights)
                with (receipts / f"{panel}-{lead}-{arm}.json").open("xb") as f:
                    f.write(encode(r) + b"\n")
                worker.verify(
                    r, (panel, lead, arm), serial, weights, control or r["wave"]
                )
                print("verified", panel, lead, arm, file=sys.stderr, flush=True)
                return r

            for panel, lead in plan.TRAIN[1:]:
                train.append(capture(panel, lead, "Q"))
            weights = model.fit(train)
            with p.locked(store) as db:
                p.plan.save(db, "fork_fit", fixed["scope"], weights, [cid, rid])
            with (receipts / "fit.json").open("xb") as f:
                f.write(encode(weights) + b"\n")
            print("committed", sha(encode(weights)), file=sys.stderr, flush=True)
            for spec, order in zip(plan.HELD, model.SCHEDULE, strict=True):
                panel, lead = spec
                q = capture(panel, lead, "Q")
                shadow.append(q)
                held.append([capture(panel, lead, arm, q["wave"]) for arm in order])
        finally:
            bridge._engine.prefill_batch = False
    need(
        fixed == mandate()
        and weights == model.fit(train)
        and plan.base.ref.environment(model_path) == serial["cpu"],
        "changed capture",
    )
    return {
        "scope": sha(encode(fixed)),
        "train": train,
        "fit": weights,
        "shadow": shadow,
        "held": held,
        **p.plan.DENY,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model_path", "store", "folder", "receipts"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(encode(run(**vars(cli.parse_args()))).decode())
