"""Preserve a failed forecast and its experiment as one linked, local observation."""

import argparse
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_factor_review as review

capture, plan, need = review.capture, review.plan, review.need
p = plan.p
proof = plan.previous.evidence
PINS = {
    "protocol.md": plan.PIN,
    "serial.json": capture.SERIAL,
    "experiment.json": "5ef72f3d8ceb8c1a752cbf8e8cd08fa84264e7e469db81dabd2f8b700b08d178",
    "oracle.py": "d9da1437bb12481f877f229a398466ba2b8d02d41883f93b4f0eaf5b86548de7",
    "crosscheck.py": "4ab92f9df2598849953c690d3edc9b9b36721bfde55b02abd39c6842d21a13ce",
    "independent.json": "2912fde8a5f64099991637d5022dbe25e053511fe58002c51152c57c0d89ee67",
}


def load(folder):
    return {k: proof.pinned(folder, k, v) for k, v in PINS.items()}


def evaluate(blobs):
    need({k: sha(v) for k, v in blobs.items()} == PINS, "missing evidence")
    serial, data, certificate = [
        proof.training_history._json(blobs[k + ".json"])
        for k in ("serial", "experiment", "independent")
    ]
    result = review.assess(data, serial)
    need(
        certificate
        == {
            "report": sha(encode(result)),
            "source": sha(encode(data)),
            "oracle": PINS["oracle.py"],
            "numbers": 133,
            "orders": 6,
        }
        and result["answers"] == 640
        and result["tokens"] == 3200,
        "independent review",
    )
    return result, data["fit"]


def lesson(result, fit):
    decision = result["decision"]
    need(
        decision["retire"] is True
        and not decision["prediction_pass"]
        and not decision["selection_pass"]
        and fit["weight"] == 0
        and fit["predictions"]["dream"] == fit["predictions"]["pooled"],
        "unexpected transfer",
    )
    return {
        "retire": True,
        "forecast": sha(encode(fit)),
        "proof": sha(encode(result)),
        "selection_prior": None,
        "diagnosis": "load_weight_collapsed_to_pooled",
        "observed_mae": decision["mae"],
        "equal_probe_replay": decision["average"],
        "no_loss_in_held": decision["all_held_no_loss"],
        "keep_dispatch_checks": list(proof.dispatch.trace.CHANNELS),
        "gpu_transfer": False,
        "next": "separate_native_effect_from_unchanged_control_variation_on_new_inputs",
        **p.plan.DENY,
    }


def remember(store, folder, *, restore=False):
    blobs = load(folder)
    result, learned = evaluate(blobs)
    summary = lesson(result, learned)
    scope = p.scope(
        "factor_memory",
        "factor_review",
        "factor_capture",
        "factor_fit",
        "factor_worker",
        "factor_plan",
    )
    fixed = capture.mandate()
    with p.locked(store) as db:
        rid, _ = capture.serial_record(db, folder, restore=restore)
        need(
            restore is True
            or (p.plan.record(db, "factor_claim") and p.plan.record(db, "factor_fit")),
            "missing held claim",
        )
        cid = p.plan.save(db, "factor_claim", fixed["scope"], fixed, [rid])
        weights = capture.commit(db, fixed, learned, cid, rid)
        artifacts = {
            k: v for k, v in blobs.items() if k not in ("protocol.md", "serial.json")
        }
        receipt = p.plan.save(
            db,
            "factor_evidence",
            scope,
            {"pins": PINS, "assessment": summary["proof"], **p.plan.DENY},
            [weights, cid, rid],
            {**artifacts, "assessment.json": encode(result) + b"\n"},
        )
        p.plan.save(db, "factor_lesson", scope, summary, [receipt, weights, cid])
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print(encode(lesson(*evaluate(load(cli.parse_args().folder)))).decode())
