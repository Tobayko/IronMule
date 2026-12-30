"""Authenticated CPU diagnostics. A failed transfer remains a veto."""

from ironmule._experience_store import encode, sha

from . import dream_barrier_review as review
from . import dream_dispatch_audit as dispatch
from . import training_history

collect = review.collect
p, need, setup = review.p, review.need, review.setup
PINS = {
    "forecast.md": setup.PIN,
    "serial.json": collect.SERIAL,
    "http.json": "d8b03925b5f12a947fa4fe33c106b55eef0ec55322779c158edf6796d720d091",
    "check.py": "b8447e76a07b7e2fb1b1661effd865bd8844243ddb7d7d2f8c635fac3c3f585f",
    "compare.py": "9a54a3ab75032103f8704f6b9eea2b3649ea3c41f8e16e3d69e5ccc5ed15cc7b",
    "verification.json": "d4d08e6b37002597b2dc0b21c9f35bef0221369a808779a543c4045d2c958666",
}


def pinned(folder, name, pin):
    raw = training_history.generation_bundle._read((folder / name).absolute(), 2 << 20)
    need(sha(raw) == pin, "changed " + name)
    return raw


def assess(blobs):
    need({k: sha(v) for k, v in blobs.items()} == PINS, "missing evidence")
    raw, serial, verification = [
        training_history._json(blobs[k + ".json"])
        for k in ("http", "serial", "verification")
    ]
    result = review.assess(raw, serial)
    need(
        sha(encode(result)) == verification["independent"]
        and verification["weight"] == raw["fit"]["weight"]
        and verification["strata"] == 16
        and verification["errors_compared"] == 80,
        "independent review",
    )
    return raw, result


def remember(store, folder, *, restore=False):
    blobs = {k: pinned(folder, k, v) for k, v in PINS.items()}
    raw, report = assess(blobs)
    with p.locked(store) as db:
        rid = collect.serial_record(db, blobs["serial.json"], restore=restore)
        need(
            restore is True
            or (
                p.plan.record(db, "barrier_http_claim")
                and p.plan.record(db, "barrier_fit")
            ),
            "missing held trial",
        )
        scope = collect.code()
        cid = p.plan.save(db, "barrier_http_claim", scope, collect.mandate(), [rid])
        weights = p.plan.save(db, "barrier_fit", scope, raw["fit"], [cid, rid])
        audit = p.scope(
            "barrier_review",
            "barrier_evidence",
            "ready_review",
            "ready_calls",
            "stream_review",
            "stream_score",
        )
        proof = p.plan.save(
            db,
            "barrier_evidence",
            audit,
            {"pins": PINS, "result": sha(encode(report)), **p.plan.DENY},
            [weights, cid, rid],
            {**blobs, "analysis.json": encode(report) + b"\n"},
        )
        need(
            report["matches"] == 0 and not report["scores"]["survives"],
            "unexpected follow-up",
        )
        lesson = {
            "retire": True,
            "next": "match_actual_admissions",
            "evidence": sha(encode(report)),
            "pre_run_prediction": False,
            "placebo_also": report["scores"]["placebo_also"],
            "selection_prior": None,
            "keep_dispatch_checks": list(dispatch.trace.CHANNELS),
            **p.plan.DENY,
        }
        lid = p.plan.save(db, "barrier_lesson", audit, lesson, [proof, weights, cid])
        return [lid, proof], raw
