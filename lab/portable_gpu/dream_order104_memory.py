"""Preserve the order veto and its explicit post-restart provenance."""

from pathlib import Path

from ironmule import order_feedback
from ironmule._experience_store import encode, sha

from . import dream_order104_review as review
from . import dream_order104_study as study
from .dream_match import need

p = study.p
PARSE = study.PARSE
PINS = {
    **study.PINS,
    "plan.json": "9db268881c25cf1313addc7d43f22c953e7925827ad51a3c363765339c99aa04",
    "rows.json": "8370b9806f5a76dae730f3a9567dbf9a618393b2434c9e6dc59f031a56b0a02c",
    "prediction.json": "92fb8fff29244d0977d54a365173e5ec9d7232784f2003f2ee295e514a5436a3",
    "collect.log": "1139cb0fbd8e0b4dc8543bf112cdd9d7d70565cb9c4aae51cf15976463f74579",
    "independent.json": "0d5fc843501d2c258379acb81a492ea3582e5c7661b1a0d4640e938b65cc9e5c",
    "assessment.json": "81ed3857dd4aa80a0acbcda2ed692495db3948cb6e57f9326745ad484a175f7d",
    "reconstruction.json": "6ceb31970349a0b210b5e01a402f5bf5f56ce0af06a8bd3a9fe09f7a2327732e",
}


def read(folder):
    return {k: study.pinned(folder / k, digest) for k, digest in PINS.items()}


def reconcile(blobs):
    need({k: sha(v) for k, v in blobs.items()} == PINS, "unbound order evidence")
    fixed = PARSE(blobs["plan.json"])
    prediction = PARSE(blobs["prediction.json"])
    provenance = PARSE(blobs["reconstruction.json"])
    need(
        provenance["claim_reconstructed"] is True
        and provenance["original_signed_timestamp"] is None
        and provenance["predecessor"] == study.PARENT
        and provenance["plan_digest"] == sha(encode(fixed))
        and provenance["forecast_digest"] == sha(encode(prediction)),
        "recovery provenance",
    )
    result = review.assess(
        PARSE(blobs["rows.json"]),
        PARSE(blobs["inputs.json"]),
        prediction,
        blobs["collect.log"],
    )
    need(
        encode(result) + b"\n" == blobs["assessment.json"]
        and encode(review.independent_view(result["groups"])) + b"\n"
        == blobs["independent.json"],
        "different evaluation",
    )
    return fixed, result


def diagnose(fixed, result):
    next_step = review.followup(result)
    return {
        "source": PINS["rows.json"],
        "identity": sha(encode(fixed["reader"])),
        "prior": study.PARENT,
        "claim_reconstructed": True,
        "retire": True,
        "advisory_only": True,
        "causal_proof": False,
        "selection_prior": None,
        "forecast_errors": result["forecasts"],
        "regret_audit": {
            "next": next_step["next"],
            "first_token_harm": result["first_token_harm"],
            "veto": result["veto"],
            "tradeoff": result["tradeoff"],
            "wave_unresolved": result["groups"]["wave"]["unresolved"],
        },
        "proposed_counterexperiment": next_step,
        "device_check": "fresh_local_g1_and_both_service_controls_missing",
        "device_effect": None,
        **p.plan.DENY,
    }


def remember(store, folder, *, restore=False):
    blobs = read(folder)
    fixed, result = reconcile(blobs)
    need(encode(fixed) == encode(study.plan(folder)[0]), "changed order study")
    scope = p.scope(
        "order104_review", "order104_memory", "order104_study", "order104_trace"
    )
    f = Path(order_feedback.__file__)
    scope[str(f.relative_to(p.ROOT.parent.parent))] = sha(f.read_bytes())
    summary = diagnose(fixed, result)
    with p.locked(store) as db:
        links = study.deps(db)
        tip = links[0]
        for kind in ("claim", "evidence", "lesson"):
            item = p.plan.record(db, "order104_" + kind)
            if item is None:
                need(kind != "claim" or restore is True, "study not registered")
                break
            tip = item["id"]
        need(list(db.entries())[-1]["id"] == tip, "stale evidence")
        # No original timestamp survives. Explicitly label the recovered claim
        # and prevent any use as a live pre-registration.
        cid = p.plan.save(
            db,
            "order104_claim",
            fixed["scope"],
            {**fixed, "claim_reconstructed": True, "original_signed_timestamp": None},
            links,
        )
        evidence = p.plan.save(
            db,
            "order104_evidence",
            scope,
            {
                "pins": PINS,
                "devices": 1,
                "waves": 16,
                "native_calls": 384,
                "claim_reconstructed": True,
                "source": "four_block_cpu",
                **p.plan.DENY,
            },
            [cid, *links],
            blobs,
        )
        p.plan.save(db, "order104_lesson", scope, summary, [evidence, cid, *links])
    return summary


def next_probe(store, folder, identity, trial):
    with p.locked(store) as db:
        lesson, proof, claim = [
            p.plan.record(db, "order104_" + k) for k in ("lesson", "evidence", "claim")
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
        "counterexperiment": source["proposed_counterexperiment"],
        "observe": source["regret_audit"]["next"],
        "unresolved": source["device_check"],
        **p.plan.DENY,
    }
