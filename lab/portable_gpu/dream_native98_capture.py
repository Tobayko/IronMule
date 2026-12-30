"""One bounded CPU study. Commit the entire fit before held panels."""

import argparse
import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_native98_fit as fit

worker, plan, need = fit.worker, fit.plan, fit.need
numeric, p = worker.numeric, plan.p
PINS = {
    "numeric.json": "cf10a072527fa4473da7f4cb9a4257b8f138e041bfd43dc583102a4741b877a2",
    "oracle.py": "7e9808c3e8e3a112c1d8fccfbc66c82fa569f8029d6a4fc8334c2d0367332873",
    "design.md": "84c9e1d9ec86668db615a7914fca07f3fbff61274d8a59f6d22c977ba06ed37d",
}


def bind(db, folder, *, restore=False):
    serial, rid, fixed, blobs = numeric.bind(db, folder, restore=restore)
    need(restore or p.plan.record(db, "native98_numeric_claim"), "no numerical screen")
    nid = p.plan.save(db, "native98_numeric_claim", fixed["scope"], fixed, [rid])
    blobs.update({k: plan.proof.pinned(folder, k, pin) for k, pin in PINS.items()})
    screen = plan.proof.training_history._json(blobs["numeric.json"])
    need(
        screen["scope"] == sha(encode(fixed))
        and len(screen["rows"]) == 18
        and all(
            serial["reference"][k][2][i] == t
            and len(hashes) == 4
            and hashes[0] == hashes[3]
            for k, i, t, hashes, deltas in screen["rows"]
        ),
        "changed greedy screen",
    )
    eid = p.plan.save(
        db,
        "native98_enrollment",
        fixed["scope"],
        {
            "pins": {k: sha(v) for k, v in blobs.items()},
            "distribution_match": False,
            **p.plan.DENY,
        },
        [nid, rid],
        blobs,
    )
    return serial, eid


def mandate():
    scope = p.scope(
        "native98_fit",
        "native98_worker",
        "native98_capture",
        "native98_numeric",
        "native98_pair",
        "fork_worker",
        "barrier_audit",
        "barrier_replay",
        "barrier_http",
        "stream_http",
        "stream_review",
        "ready_transport",
        "match_worker",
    )
    return {
        "scope": scope,
        "plan": sha(encode(plan.mandate())),
        "serial": numeric.SERIAL,
        "pins": PINS,
        "schedule": list(fit.TRAIN + fit.HELD),
        "waves": 48,
        **p.plan.DENY,
    }


def run(model_path, store, folder, receipts):
    fixed = mandate()
    with p.locked(store) as db:
        serial, rid = bind(db, folder)
        need(
            not any(receipts.iterdir())
            and plan.base.ref.environment(model_path) == serial["cpu"],
            "foreign run",
        )
        cid = p.claim(db, "native98_claim", fixed["scope"], fixed, [rid])

    def save(name, row):
        with (receipts / (name + ".json")).open("xb") as f:
            f.write(encode(row) + b"\n")

    with plan.base.ref.backend(model_path) as (bridge, tok):
        need(bridge._engine.n_vocab == serial["vocab"], "vocab drift")
        bridge._engine.prefill_batch = True
        try:

            def capture(spec, order):
                panel, lead = spec
                block = []
                for arm in order:
                    print("begin", panel, lead, arm, file=sys.stderr, flush=True)
                    r = worker.measure(bridge, tok, panel, lead, arm)
                    save(f"{panel}-{lead}-{arm}", r)
                    block.append(r)
                    worker.verify(r, (*spec, arm), serial, block[0]["wave"])
                    print("verified", panel, lead, arm, file=sys.stderr, flush=True)
                return block

            train = [capture(s, o) for s, o in zip(plan.TRAIN, fit.TRAIN, strict=True)]
            weights = fit.fit(train)
            with p.locked(store) as db:
                p.plan.save(db, "native98_fit", fixed["scope"], weights, [cid, rid])
            save("fit", weights)
            print("committed", sha(encode(weights)), file=sys.stderr, flush=True)
            held = [capture(s, o) for s, o in zip(plan.HELD, fit.HELD, strict=True)]
        finally:
            bridge._engine.prefill_batch = False
    need(
        fixed == mandate()
        and weights == fit.fit(train)
        and plan.base.ref.environment(model_path) == serial["cpu"],
        "changed capture",
    )
    return {
        "scope": sha(encode(fixed)),
        "train": train,
        "fit": weights,
        "held": held,
        **p.plan.DENY,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model_path", "store", "folder", "receipts"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(encode(run(**vars(cli.parse_args()))).decode())
