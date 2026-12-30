"""Rebuild V89 from sealed receipts. The off-line path never calls a worker."""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_segment_review as review
from .dream_match import need

audit = review.audit
study = audit.study
p = study.p
prior = study.predict.memory
PINS = {
    **study.PINS,
    "plan.json": "2a1dcd274b229a29e41c4b30f51c5568a2065db53048752abc6e7736e829cf48",
    "reader.z": "67ca70b23c570808141698212e239336dd5accce492d7adbca678019dfd33191",
    "stock.json": "be5483d06b9dd89dbf2b0a1e4dc143ec7542917cd90b95cbe25cf2669d00aea6",
}


def read(path, h):
    limit = (16 if path.name == "reader.z" else 8) << 20
    need(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit,
        "receipt size",
    )
    raw = path.read_bytes()
    need(sha(raw) == h, "unsealed receipt")
    return raw


def analyze(folder, forecast):
    files = {k: read(folder / k, h) for k, h in PINS.items()}
    plan = study.plan(forecast)
    need(files["plan.json"] == encode(plan) + b"\n", "modified single-use plan")
    manifest = json.loads(files["build.json"])
    need(
        manifest["reader"] == plan["libraries"]["libggml-cpu"]
        and manifest["stock"] == study.worker.t.LIBS["libggml-cpu"]
        and manifest["inputs"]["probe"] == plan["scope"]["segment_probe"],
        "different build",
    )
    rec = json.loads(files["inputs.json"])
    need(
        [r["case"] for r in rec] == [[i] for i in range(6)]
        and len({r["prompt"] for r in rec}) == 6
        and all(
            r["lengths"][0] == n and r["lengths"][1] >= 2
            for r, n in zip(rec, study.panel.SIZES, strict=True)
        ),
        "input drift",
    )
    data = audit.reconcile(
        audit.unpack(files["reader.z"]), json.loads(files["stock.json"])
    )
    report = review.report(data, forecast)
    proof = {
        "protocol": PINS,
        "report": report,
        "cpu_excerpt": True,
        "timing_eligible": False,
        **p.plan.DENY,
    }
    lesson = review.decide(report)
    lesson.update(evidence=sha(encode(proof)))
    return plan, {"evidence": proof, "lesson": lesson}, files


def verify(folder, previous):
    proof = json.loads((previous / "analysis.json").read_bytes())
    raw = read(previous / "reader.json", prior.PINS["reader.json"])
    forecast = study.predict.predict(proof["lesson"], proof["evidence"], raw)
    return analyze(folder, forecast)[1:]


def remember(store, folder, *, restore=False):
    with p.locked(store) as db:
        parents, forecast = study.proposal(db)
        need(restore is True or p.plan.record(db, "segment_claim"), "no segment claim")
        plan, result, files = analyze(folder, forecast)
        claim = p.plan.save(db, "segment_claim", plan["scope"], plan, parents)
        scope = p.scope("segment_memory", "segment_review", "segment_audit")
        proof = p.plan.save(
            db, "segment_evidence", scope, result["evidence"], [claim, *parents], files
        )
        p.plan.save(
            db, "segment_lesson", scope, result["lesson"], [proof, claim, *parents]
        )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    print(encode(verify(folder, folder / "v88")[0]).decode())
