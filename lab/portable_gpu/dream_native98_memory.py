"""One advisory observation, bound to the complete CPU evidence and parent lesson."""

from pathlib import Path

from ironmule import prompt_learning as learning
from ironmule._experience_store import encode, sha

from . import dream_native98_review as review

capture, plan, p, need = review.cap, review.plan, review.p, review.need
PINS = {
    "experiment.json": "1006b0b21e58c92f78b450efa26090ccc79ee64be486fa9e5dbc69ddc869ed30",
    "review.json": "b210dc8b8288aab11f7bd17e2456f43fc3d1ce9b4e47bd829f007ddb1a814c80",
    "independent.json": "50dfe90b57a9a4098b0a6ee320d99d94022030fab8ea2f89c04d0b2e75e5c85b",
    "evaluate.py": "0040a2017e2d48b72f0d96323879a9eb60cd6b94ceb89ef521c7bfa8ca3ef9bb",
}
ENROLLMENT = {
    "protocol.md": plan.PIN,
    "serial.json": capture.numeric.SERIAL,
    **capture.PINS,
}


def read(folder):
    return {
        k: plan.proof.pinned(folder, k, pin)
        for k, pin in {**PINS, **ENROLLMENT}.items()
    }


def reconcile(blobs):
    need(
        {k: sha(v) for k, v in blobs.items()} == {**PINS, **ENROLLMENT},
        "unrecognized native trial",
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
        and independent["regret"].keys() == result["score"]["regret"].keys()
        and all(
            abs(v - result["score"]["regret"][k]) <= 1e-12
            for k, v in independent["regret"].items()
        ),
        "independent check disagrees",
    )
    return serial, data, result, independent


def block(b):
    def metric(i):
        return {k: r[i] for k, r in b["digest"].items()}

    def group(width):
        return {k: r["pairs_ns"][width] for k, r in b["activity"].items()}

    return learning.PromptBlock(
        b["panel"], b["lead"], metric(0), metric(1), group("26"), group("55")
    )


def diagnose(serial, data, result, independent):
    held = result["held"]
    causal = learning.diagnose([block(b) for b in held])
    score = result["score"]
    heads = score["blocks"]
    duplicates = [
        k
        for k in ("grid", "pooled", "by_load", "promotion")
        if all(r["picks"][k] == r["picks"]["dream"] for r in heads)
    ]
    divergence = independent["summary"]["C-A"][0]
    need(
        divergence > 0 and independent["summary"]["X-A"][0] == 0,
        "unconfirmed distribution gap",
    )
    return {
        "source": PINS["experiment.json"],
        "cpu": sha(encode(serial["cpu"])),
        "training": data["fit"]["training"],
        "context": "CPU-cold-pairs-only",
        "scope_parent": plan.PARENT,
        "retire": True,
        "advisory_only": True,
        "forecast_better": score["mae"] < score["zero"],
        "all_baselines_beaten": score["beats_all"],
        "same_decisions": duplicates,
        "dream_clean": score["dream_clean"],
        "clean_by_arm": result["clean"],
        "full_distribution_differences": divergence,
        "greedy_checks_only": True,
        "selection_prior": None,
        "diagnosis": causal,
        "applies_to_gpu": False,
        "requires_new_inputs": True,
        "requires_distinct_execution": True,
        **p.plan.DENY,
    }


def remember(store, folder, *, restore=False):
    blobs = read(folder)
    serial, data, result, independent = reconcile(blobs)
    scope = p.scope(
        "native98_memory", "native98_review", "native98_fit", "native98_capture"
    )
    scope["ironmule/prompt_learning.py"] = sha(Path(learning.__file__).read_bytes())
    lesson = diagnose(serial, data, result, independent)
    with p.locked(store) as db:
        registered, rid = capture.bind(db, folder, restore=restore)
        need(encode(serial) == encode(registered), "foreign enrollment")
        need(
            restore
            or all(p.plan.record(db, "native98_" + k) for k in ("claim", "fit")),
            "missing fit commitment",
        )
        fixed = capture.mandate()
        cid = p.plan.save(db, "native98_claim", fixed["scope"], fixed, [rid])
        weights = p.plan.save(
            db, "native98_fit", fixed["scope"], data["fit"], [cid, rid]
        )
        evidence = p.plan.save(
            db,
            "native98_evidence",
            scope,
            {"pins": PINS, "source": plan.PARENT, "waves": 48, **p.plan.DENY},
            [cid, weights, rid],
            {k: blobs[k] for k in PINS},
        )
        p.plan.save(db, "native98_lesson", scope, lesson, [evidence, weights, cid])
    return lesson


def next_probe(store, folder, cpu, trial):
    """No effect on ranking. Bind to the actual local CPU and the last sealed evidence."""
    with p.locked(store) as db:
        rows = [
            p.plan.record(db, "native98_" + k)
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
    need(encode(known) == encode(replayed), "changed causal record")
    return {
        "observe": known["diagnosis"]["next_questions"],
        "avoid": trial,
        "require_fresh_inputs": True,
        "stop_repetition": True,
        **p.plan.DENY,
    }
