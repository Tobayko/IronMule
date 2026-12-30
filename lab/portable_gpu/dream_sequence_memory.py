"""Recompute the selection from rejected evidence. Replay cannot execute a worker."""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_sequence_search as search
from .dream_match import need

audit = search.audit
study = audit.study
p = study.p
PINS = {
    **study.PINS,
    "plan.json": "96157c8cfcb9e7a0b8d65f0ea2edcef2b9d90ac3c9dd5dc6826b4cf87b53b0b8",
    "stock.json": "290ff1dd343204d55f6dbf51d6ea318b60e71f8f246003fa63552d863a68aef7",
    "reader.json": "77c9bc1cdc94f1cbe9a7f288850737ffa43799d1999a1dc40d6c206d65cc0608",
}


def analyze(folder, forecast):
    files = {k: study.memory.read(folder / k, h) for k, h in PINS.items()}
    plan = study.plan(forecast)
    need(files["plan.json"] == encode(plan) + b"\n", "different plan")
    manifest = json.loads(files["build.json"])
    need(
        manifest["reader"] == study.worker.trace.PRIVATE["libggml-cpu"]
        and manifest["inputs"]["probe"] == plan["scope"]["probe"]
        and manifest["stock"] == study.worker.t.LIBS["libggml-cpu"]
        and sha(encode(manifest["inputs"])) == study.build.INPUTS,
        "different build",
    )
    rec = json.loads(files["inputs.json"])
    need(
        len(rec) == 8
        and len({r["prompt"] for r in rec}) == 8
        and all(
            r["lengths"][0] == study.panel.SIZES[r["case"][0]][r["case"][1]]
            and r["lengths"][1] >= 2
            for r in rec
        ),
        "unmatched inputs",
    )
    pairs = audit.reconcile(
        json.loads(files["reader.json"]), json.loads(files["stock.json"])
    )
    comparisons = audit.compare(pairs)
    report = search.evaluate(comparisons, forecast)
    evidence = {
        "protocol": PINS,
        "selection": forecast,
        "report": report,
        "cases": list(comparisons.values()),
        "cpu_excerpt": True,
        "timing_eligible": False,
        **p.plan.DENY,
    }
    lesson = search.review(report)
    lesson.update(evidence=sha(encode(evidence)), selection=forecast["query"])
    return plan, {"evidence": evidence, "lesson": lesson}, files


def verify(folder, previous):
    proof = json.loads((previous / "analysis.json").read_bytes())["evidence"]
    guard = json.loads((previous / "guard.json").read_bytes())
    raw = study.memory.read(previous / "reader.json", study.memory.PINS["reader.json"])
    forecast = study.decision(guard, proof, raw)
    return analyze(folder, forecast)[1:]


def remember(store, folder, *, restore=False):
    with p.locked(store) as db:
        parents, forecast = study.proposal(db)
        need(restore or p.plan.record(db, "sequence_claim"), "no sequence claim")
        plan, result, files = analyze(folder, forecast)
        claim = p.plan.save(db, "sequence_claim", plan["scope"], plan, parents)
        scope = p.scope("sequence_memory", "sequence_search", "sequence_audit")
        proof = p.plan.save(
            db, "sequence_evidence", scope, result["evidence"], [claim, *parents], files
        )
        p.plan.save(
            db, "sequence_lesson", scope, result["lesson"], [proof, claim, *parents]
        )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    print(encode(verify(folder, folder / "v85")[0]).decode())
