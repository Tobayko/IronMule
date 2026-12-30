"""A local lesson about real receiver availability, never a service configuration."""

from collections import Counter
from pathlib import Path

from ironmule import join_timing
from ironmule._experience_store import encode, sha

from . import dream_pipe99_review as review

capture, plan, p, need = review.cap, review.plan, review.p, review.need
ENROLLMENT = {
    "serial.json": capture.SERIAL,
    "protocol.md": plan.PIN,
    "design.md": capture.DESIGN,
}
PINS = {
    "experiment.json": "7e0b94847bc865f4d90b2a50d1c1f520bf7e9b3d5664640c26632f4e04b9f2d7",
    "review.json": "0cd341e9d90222033a1bfaa4aee7487fdb38c6f9d9124c1793daa4cecdb02028",
    "independent.json": "3f3dc456b94d7810db1a6ee1887e0793784da953f950a5ab633ee9a65187c6e7",
    "evaluate.py": "5bb22c88c37b14ca83b2db8bb4e00a022484aa4b443881b32fa529738d0a6c39",
    "oracle.py": "6b6b947116d252295236359c13a8ac3da296bebabbfd3dbafffc65aaf6c5912b",
}


def read(folder):
    return {
        k: plan.proof.pinned(folder, k, v) for k, v in {**ENROLLMENT, **PINS}.items()
    }


def reconcile(blobs):
    need(
        {k: sha(v) for k, v in blobs.items()} == {**ENROLLMENT, **PINS},
        "invalid receiver study",
    )
    parse = plan.proof.training_history._json
    serial = parse(blobs["serial.json"])
    data = parse(blobs["experiment.json"])
    result = review.review(data, serial)
    independent = parse(blobs["independent.json"])
    need(
        encode(result) + b"\n" == blobs["review.json"]
        and encode(independent["digest"])
        == encode([b["digest"] for b in result["train"] + result["held"]])
        and independent["frozen"] == data["fit"]["prob"]
        and independent["matches"] == result["score"]["matched"],
        "independent replay disagreement",
    )
    return serial, data, result


def diagnose(serial, data, result):
    held = result["held"]
    scores = result["score"]
    summary = {}
    for case in plan.CASES:
        blocks = [b for b in held if b["case"] == case]
        controls = [b["methods"][k] for b in blocks for k in "AX"]
        rows = [r["arrival"] for r in controls if r["arrival"]]
        summary[case] = {
            "stages": dict(Counter(r["stage"] for r in rows)),
            "next": join_timing.next_question(rows),
            "controls_paired": sum(r["paired"] for r in controls),
            "active": {k: sum(b["methods"][k]["retry"] for b in blocks) for k in "BC"},
            "clean_when_active": {
                k: sum(
                    b["methods"][k]["retry"] and b["methods"][k]["clean"]
                    for b in blocks
                )
                for k in "BC"
            },
            "leader_slower_both_when_active": {
                k: sum(
                    b["methods"][k]["retry"] and b["methods"][k]["leader_worse_both"]
                    for b in blocks
                )
                for k in "BC"
            },
        }
    brier = scores["brier"]
    paired = scores["scores"]
    return {
        "source": PINS["experiment.json"],
        "cpu": sha(encode(serial["cpu"])),
        "training": data["fit"]["source"],
        "parent": plan.PARENT,
        "forecast_beats_both": bool(
            brier and brier["method"] < min(brier["pooled"], brier["half"])
        ),
        "forecast_target": "pairing_only",
        "matched": scores["matched"],
        "beats_all_on_no_loss": bool(
            paired
            and all(
                paired["dream"][1] > v[1] for k, v in paired.items() if k != "dream"
            )
        ),
        "held": summary,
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
        "pipe99_memory",
        "pipe99_review",
        "pipe99_capture",
        "pipe99_worker",
        "pipe99_plan",
    )
    scope["ironmule/join_timing.py"] = sha(Path(join_timing.__file__).read_bytes())
    summary = diagnose(serial, data, result)
    with p.locked(store) as db:
        rid, enrolled = capture.bind(db, folder, restore=restore)
        need(
            encode(enrolled) == encode(serial)
            and (
                restore
                or all(p.plan.record(db, "pipe99_" + k) for k in ("claim", "fit"))
            ),
            "uncommitted worker trial",
        )
        fixed = capture.mandate()
        cid = p.plan.save(db, "pipe99_claim", fixed["scope"], fixed, [rid])
        weights = p.plan.save(db, "pipe99_fit", fixed["scope"], data["fit"], [cid, rid])
        evidence = p.plan.save(
            db,
            "pipe99_evidence",
            scope,
            {"pins": PINS, "source": plan.PARENT, "waves": 80, **p.plan.DENY},
            [cid, weights, rid],
            {k: blobs[k] for k in PINS},
        )
        p.plan.save(db, "pipe99_lesson", scope, summary, [evidence, weights, cid])
    return summary


def next_probe(store, folder, cpu, trial):
    with p.locked(store) as db:
        rows = [
            p.plan.record(db, "pipe99_" + k)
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
    need(encode(known) == encode(replayed), "changed receiver lesson")
    return {
        "observe": {k: known["held"][k]["next"] for k in "REM"},
        "avoid": trial,
        "require_fresh_inputs": True,
        "stop_repetition": True,
        **p.plan.DENY,
    }
