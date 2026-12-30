"""Preserve only independently reconciled diagnostic feedback. No serving rights."""

from pathlib import Path

from ironmule import decision_stability
from ironmule._experience_store import encode, sha

from . import dream_regret102_build as build
from . import dream_regret102_review as review
from .dream_match import need

study, p = review.study, review.p
EXTRA = {
    "review.json": "3e86649dbf15155a8449d8f1a1a70f01e452ab7b2fce6f876bf2fd09f092b8e0",
    "independent.json": "8cad998b25635ae41eab6f5246c58ad5a4ff41365a28c51d17c3e12bd3e62f79",
    "build.json": "e6b92f7cbbe71e92efd7820f33214a7cadd005fc68c240b1e24bfcc21c1fa17b",
    "geometry.py": "141d476adc958981be67d2b322d8d270c30ac6f699da3be951ed462306aab7a8",
    "independent.py": "ddb707c4f516ffd408734292543098a50136c3fbaf2715b97f23318128221b7d",
    "negative.json": "8b37793adf4a62c338c608e68075ac8f9fc777056fab005f49f2100482cd214e",
}
PINS = {**study.PINS, **review.HELD, **EXTRA}
PARSE = study.proof.training_history._json


def read(folder):
    return {k: study.proof.pinned(folder, k, v) for k, v in PINS.items()}


def reconcile(blobs):
    need({k: sha(v) for k, v in blobs.items()} == PINS, "changed learning evidence")
    record = review.audit({k: blobs[k] for k in {**study.PINS, **review.HELD}})
    need(encode(record) + b"\n" == blobs["review.json"], "different review")
    review.confirm(record, PARSE(blobs["independent.json"]))
    doc = PARSE(blobs["build.json"])
    build.verify(doc)
    packet = review.packets(blobs)
    need(
        doc["packets"] == record["packets"] == sha(packet)
        and sha(review.host_bytes(packet)) == build.STDOUT,
        "oracle mismatch",
    )
    return PARSE(blobs["plan.json"]), record


def diagnose(blobs, fixed, record):
    train = study.panel(blobs, "train-") + study.panel(blobs, "prior-")
    held = study.panel(blobs, "")

    def actions(key):
        return [v[0] for v in record["assessment"][key]["picks"]]

    result = decision_stability.diagnose(
        train, held, actions("dream"), actions("error")
    )
    return {
        "source": PINS["reader.json"],
        "identity": sha(encode(fixed["reader"])),
        "prior": study.PARENT,
        "profile": build.gen.PROFILE,
        "training": [PINS[k + "reader.json"] for k in ("train-", "prior-")],
        "retire": True,
        "advisory_only": True,
        "causal_proof": False,
        "selection_prior": None,
        "regret_audit": result,
        "target": fixed["forecast_target"],
        "device_check": "hardware_bits_padding_dispatch_and_time_missing",
        "tested_joint_52_29": False,
        "gpu_effect": None,
        **p.plan.DENY,
    }


def remember(store, folder, *, restore=False):
    blobs = read(folder)
    fixed, record = reconcile(blobs)
    mandate, _ = study.plan(folder)
    need(encode(fixed) == encode(mandate), "changed forecast source")
    scope = p.scope(
        "regret102_memory",
        "regret102_review",
        "regret102_build",
        "down101_cuda",
        "down101_probe",
    )
    for f in (Path(decision_stability.__file__), build.WORKER):
        scope[str(f.relative_to(p.ROOT.parent.parent))] = sha(f.read_bytes())
    summary = diagnose(blobs, fixed, record)
    with p.locked(store) as db:
        links = study.deps(db)
        tip = links[0]
        for kind in ("claim", "evidence", "lesson"):
            item = p.plan.record(db, "regret102_" + kind)
            if item is None:
                need(kind != "claim" or restore is True, "no preregistered study")
                break
            tip = item["id"]
        need(list(db.entries())[-1]["id"] == tip, "unrelated newer evidence")
        cid = p.plan.save(db, "regret102_claim", fixed["scope"], fixed, links)
        refs = []
        for prefix, key in (
            ("train-", "tile_evidence"),
            ("prior-", "down101_evidence"),
        ):
            old = p.plan.record(db, key)
            need(
                old
                and all(
                    db.read_artifact(old["id"], k) == blobs[prefix + k]
                    for k in ("reader.json", "stock.json")
                ),
                "detached training sample",
            )
            refs.append(old["id"])
        evidence = p.plan.save(
            db,
            "regret102_evidence",
            scope,
            {"pins": PINS, "rows": 90, "gpu": False, **p.plan.DENY},
            [cid, links[0], *refs],
            blobs,
        )
        p.plan.save(db, "regret102_lesson", scope, summary, [evidence, cid, links[0]])
    return summary


def next_probe(store, folder, identity, trial):
    with p.locked(store) as db:
        lesson, proof, claim = [
            p.plan.record(db, "regret102_" + k) for k in ("lesson", "evidence", "claim")
        ]
        need(
            lesson
            and proof
            and claim
            and list(db.entries())[-1]["id"] == lesson["id"]
            and lesson["dependencies"] == [proof["id"], claim["id"], *study.deps(db)],
            "stale or absent evidence",
        )
        source = lesson["payload"]
        need(
            trial == source["source"] and sha(encode(identity)) == source["identity"],
            "foreign trial or backend",
        )
    need(encode(remember(store, folder)) == encode(source), "changed decision")
    return {
        "avoid": trial,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "observe": source["regret_audit"]["next"],
        "unresolved": source["device_check"],
        **p.plan.DENY,
    }
