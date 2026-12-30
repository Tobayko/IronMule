"""Reconcile an isolated prefill trial and retain its bounded diagnostic."""

from pathlib import Path

from ironmule import prefill_feedback
from ironmule._experience_store import encode, sha

from . import dream_strip100_review as review

capture, plan, p, need = review.cap, review.plan, review.p, review.need
ENROLLMENT = {
    "serial.json": capture.probe.SERIAL,
    "protocol.md": plan.PIN,
    "design.md": capture.DESIGN,
    "kernel.json": plan.KERNEL,
    "profile.json": plan.native.PROFILE,
    "probe.json": capture.PROBE,
}
PINS = {
    "experiment.json": "d77eee50d8b660c378c25e1ed60a972fa8adb4ccf1db3321df9a514904335167",
    "review.json": "0f61299793d3b91b318e6b82e45515445defdde7b97d0121804a7a6a8f26710f",
    "independent.json": "4ff288210ea2a8f6d42bb6e5702611542d5e0691f86208d49fb793eb9a163bdb",
    "evaluate.py": "7bff144875e7f03ed70f9d451047f8b15dad4fb5949110e7e37f9434b7727e22",
    "oracle.py": "ec44188ce035a5398d326d4843fcefe6634a5348ae63839b71818f12a5bce643",
}


def read(folder):
    return {
        k: plan.proof.pinned(folder, k, v) for k, v in {**ENROLLMENT, **PINS}.items()
    }


def reconcile(blobs):
    need(
        {k: sha(v) for k, v in blobs.items()} == {**ENROLLMENT, **PINS},
        "invalid prefill study",
    )
    parse = plan.proof.training_history._json
    serial = parse(blobs["serial.json"])
    data = parse(blobs["experiment.json"])
    result = review.review(
        data, serial, parse(blobs["probe.json"]), parse(blobs["kernel.json"])
    )
    independent = parse(blobs["independent.json"])
    need(
        encode(result) + b"\n" == blobs["review.json"]
        and encode(independent["digest"])
        == encode([b["digest"] for b in result["train"] + result["held"]])
        and independent["frozen"] == data["fit"]["choices"]
        and independent["queries"] == result["score"]["queries"]
        and independent["shared_ns"] == result["score"]["common_ns"],
        "independent replay disagreement",
    )
    return serial, data, result


def diagnose(serial, data, result):
    blocks = [
        (b["panel"], b["n"], {k: v[:3] for k, v in b["digest"].items()})
        for b in result["held"]
    ]
    report = prefill_feedback.diagnose(blocks, data["fit"]["forecasts"])
    for k in ("B", "C"):
        for b in result["held"]:
            outcome = report["by_size"][str(b["n"])]["outcomes"][k][b["panel"] - 3]
            need(
                (outcome == "clear_in_block") == b["contrasts"][k]["clear"]
                and (outcome in ("clear_in_block", "within_control_spread"))
                == b["digest"][k][-1],
                "conflicting diagnosis",
            )
    scores = result["score"]["methods"]
    return {
        "source": PINS["experiment.json"],
        "cpu": sha(encode(serial["cpu"])),
        "training": data["fit"]["source"],
        "parent": plan.PARENT,
        "forecast_target": "log_native_first_relative_to_faster_control",
        "beats_all_on_no_loss": all(
            scores["dream"]["no_loss"] > v["no_loss"]
            for k, v in scores.items()
            if k != "dream"
        ),
        "all_held_clean": scores["dream"]["no_loss"] == len(blocks),
        "audit": report,
        "selection_prior": None,
        "retire": True,
        "advisory_only": True,
        "applies_to_gpu": False,
        "causal_proof": False,
        "require_new_inputs": True,
        **p.plan.DENY,
    }


def remember(store, folder, *, restore=False):
    blobs = read(folder)
    serial, data, result = reconcile(blobs)
    scope = p.scope(
        "strip100_memory",
        "strip100_review",
        "strip100_capture",
        "strip100_plan",
        "strip100_probe",
        "strip100_native",
    )
    scope["ironmule/prefill_feedback.py"] = sha(
        Path(prefill_feedback.__file__).read_bytes()
    )
    summary = diagnose(serial, data, result)
    with p.locked(store) as db:
        rid, enrolled, _ = capture.bind(db, folder, restore=restore)
        need(
            encode(enrolled) == encode(serial)
            and (
                restore
                or all(p.plan.record(db, "strip100_" + k) for k in ("claim", "fit"))
            ),
            "uncommitted prefill trial",
        )
        fixed = capture.mandate()
        cid = p.plan.save(db, "strip100_claim", fixed["scope"], fixed, [rid])
        weights = p.plan.save(
            db, "strip100_fit", fixed["scope"], data["fit"], [cid, rid]
        )
        evidence = p.plan.save(
            db,
            "strip100_evidence",
            scope,
            {"pins": PINS, "source": plan.PARENT, "runs": 64, **p.plan.DENY},
            [cid, weights, rid],
            {k: blobs[k] for k in PINS},
        )
        p.plan.save(db, "strip100_lesson", scope, summary, [evidence, weights, cid])
    return summary


def next_probe(store, folder, cpu, trial):
    with p.locked(store) as db:
        rows = [
            p.plan.record(db, "strip100_" + k)
            for k in ("lesson", "evidence", "fit", "claim")
        ]
        need(
            all(rows)
            and rows[0]["dependencies"] == [x["id"] for x in rows[1:]]
            and list(db.entries())[-1]["id"] == rows[0]["id"],
            "stale or absent evidence",
        )
        known = rows[0]["payload"]
        need(
            trial == known["source"] and sha(encode(cpu)) == known["cpu"],
            "foreign trial or hardware",
        )
    replayed = remember(store, folder)
    need(encode(known) == encode(replayed), "changed prefill lesson")
    return {
        "observe": {s: v["next"] for s, v in known["audit"]["by_size"].items()},
        "avoid": trial,
        "require_fresh_inputs": True,
        "stop_repetition": True,
        **p.plan.DENY,
    }
