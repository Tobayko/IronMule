"""One-way diagnostic memory. No selection, CUDA registration or serving rights."""

from pathlib import Path

from ironmule import decision_feedback
from ironmule._experience_store import encode, sha

from . import dream_down101_build as build
from . import dream_down101_review as review
from .dream_match import need

study, p = review.study, review.p
EXTRA = {
    "review.json": "57846bde1aa59033aa622242aea7f907b62bad613d34337921543154b6766037",
    "independent.json": "58cfe94e1b604bce3e632f0da2f8f11a7fa87c78cab466ff41dce0d1ca976669",
    "build.json": "97cdc5591a837d4df0c9a6285d3d77ff9bf6715e732ed56a12f37e28191f180a",
    "q5-lab.patch": "5aaee26ba79c3474f2cf859e2e3d09790d120036c8b091b2d16c770398285214",
    "oracle.py": "ff8e34510c01ba6d424f25400e210c744b96fbc343265a9ba00b9f1b5ab731ed",
    "evaluate.py": "fcdb0e4f61bc87ec972d4ab61b52320a52c118d90131ea7ec7409ca7f3fa5f55",
    "geometry.py": "141d476adc958981be67d2b322d8d270c30ac6f699da3be951ed462306aab7a8",
    "independent.py": "8e511ae19195d463afe454d859ed69127c9976f3a53b5e610983cbd66e80a2bf",
}
PINS = {**study.PINS, **review.HELD, **EXTRA}
PARSE = study.proof.training_history._json


def read(folder):
    return {k: study.proof.pinned(folder, k, v) for k, v in PINS.items()}


def reconcile(blobs):
    need(
        {k: sha(v) for k, v in blobs.items()} == PINS,
        "changed down-projection evidence",
    )
    record = review.audit({k: blobs[k] for k in {**study.PINS, **review.HELD}})
    need(encode(record) + b"\n" == blobs["review.json"], "different review")
    build.verify(PARSE(blobs["build.json"]))
    fixed = PARSE(blobs["plan.json"])
    return fixed, record


def diagnose(blobs, fixed, record):
    held = study.examples(blobs["reader.json"], blobs["stock.json"])
    fit = fixed["fit"]
    scores = record["scores"]
    values = fit["forecasts"]
    cases = [
        (f"{case[0]}-{case[1]}", f"{case[0]}-{case[1]}-{n}", y, chosen, baseline)
        for (case, n, y), chosen, baseline in zip(
            held, values[fit["rule"]], values["layer"], strict=True
        )
    ]
    decision = decision_feedback.audit(cases)
    need(
        [v["selected"] for v in decision["rows"]]
        == [x[0] for x in scores["selection"]["dream"]["picks"]]
        and len(held) == 10
        and decision["groups"] == 8,
        "inconsistent decisions",
    )
    return {
        "source": PINS["reader.json"],
        "identity": sha(encode(fixed["reader"])),
        "prior": study.PARENT,
        "profile": study.cuda.PROFILE,
        "training": PINS["train-reader.json"],
        "retire": True,
        "advisory_only": True,
        "causal_proof": False,
        "selection_prior": None,
        "regret_audit": decision,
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
        "down101_memory",
        "down101_review",
        "down101_probe",
        "down101_build",
        "down101_study",
        "down101_cuda",
    )
    for f in (
        Path(decision_feedback.__file__),
        review.host.HOST,
        *(Path(__file__).with_name(k) for k in build.FIXTURES),
    ):
        scope[str(f.relative_to(p.ROOT.parent.parent))] = sha(f.read_bytes())
    summary = diagnose(blobs, fixed, record)
    with p.locked(store) as db:
        links = study.deps(db)
        need(restore or p.plan.record(db, "down101_claim"), "no preregistered study")
        cid = p.plan.save(db, "down101_claim", fixed["scope"], fixed, links)
        tile = p.plan.record(db, "tile_evidence")
        need(
            tile
            and all(
                db.read_artifact(tile["id"], k) == blobs["train-" + k]
                for k in ("reader.json", "stock.json")
            ),
            "detached training sample",
        )
        evidence = p.plan.save(
            db,
            "down101_evidence",
            scope,
            {"pins": PINS, "rows": 60, "gpu": False, **p.plan.DENY},
            [cid, links[0], tile["id"]],
            blobs,
        )
        p.plan.save(db, "down101_lesson", scope, summary, [evidence, cid, links[0]])
    return summary


def next_probe(store, folder, identity, trial):
    with p.locked(store) as db:
        lesson, proof, claim = [
            p.plan.record(db, "down101_" + k) for k in ("lesson", "evidence", "claim")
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
