"""Reproduce the timing lesson with no raw prompts, credentials or hardware."""

from ironmule._experience_store import encode, sha

from . import dream_credit_study as study

p, need = study.p, study.need
PINS = {
    "protocol.md": study.PLAN,
    "oracle.py": study.ORACLE,
    "projection.json": "85800e70219b97421cf2fa91733bd0191ebf27eb26aaeffc53703fa88f0246fe",
    "independent.json": "4d920abee2cf32e7608d0824f6ffaca1b6300d8f46631f8f6c613f6e8bb4775e",
    "review.json": "f8a657da5e16cab357ca330dd44a5116a65346816efa4a1fc7cf9aba64ad010f",
    "lesson.json": "e4a1fea23706daea7a033286aeda933601798adec75f6d4f900eda6e7ea85304",
}


def load(folder):
    proof = study.prior.memory.proof
    return {k: proof.pinned(folder, k, v) for k, v in PINS.items()}


def evaluate(blobs):
    need({k: sha(v) for k, v in blobs.items()} == PINS, "missing timing evidence")
    parse = study.prior.memory.proof.training_history._json
    report = study.evaluate(
        parse(blobs["projection.json"]), parse(blobs["independent.json"])
    )
    for label, value in (("review", report), ("lesson", report["lesson"])):
        need(encode(value) + b"\n" == blobs[label + ".json"], "changed timing review")
    return report


def remember(store, folder, *, restore=False):
    blobs = load(folder)
    report = evaluate(blobs)
    scope = p.scope("credit_memory", "credit_study", "factor_onset")
    with p.locked(store) as db:
        need(
            restore or p.plan.record(db, "credit_claim") is not None,
            "missing advance commitment",
        )
        claim = study.commitment(db, folder, restore=True)
        proof = p.plan.save(
            db,
            "credit_evidence",
            scope,
            {"pins": PINS, "parent": study.ONSET, "causal_proof": False, **p.plan.DENY},
            [claim],
            blobs,
        )
        p.plan.save(db, "credit_lesson", scope, report["lesson"], [proof, claim])
    return report["lesson"]
