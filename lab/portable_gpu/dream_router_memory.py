"""Reconstruct the frozen CPU factorial from parent evidence. No worker on replay."""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_router_review as review
from .dream_match import need

audit = review.audit
study = audit.study
p = study.p
PINS = {
    **study.PINS,
    "plan.json": "6d6321dd81ec9013fa69c89d7c2ea17f0cae460332cec4cdf955bdb8f7dd8f46",
    "reader.json": "015ca698d9c48e0b8aae21867d2e50edc893815e9d087dc12baee6a86d4216b0",
    "stock.json": "f2340fbfb30320cba26b8963d53cbf2842f4473643b31f04c8af09ad84956a7c",
}


def analyze(folder, forecast):
    files = {k: study.memory.read(folder / k, h) for k, h in PINS.items()}
    plan = study.plan(forecast)
    need(files["plan.json"] == encode(plan) + b"\n", "modified factorial plan")
    manifest = json.loads(files["build.json"])
    need(
        manifest["reader"] == plan["libraries"]["libggml-cpu"]
        and manifest["probe"] == plan["scope"]["router_probe"]
        and manifest["earlier"] == study.prev.worker.trace.prior.PRIVATE["libggml-cpu"]
        and manifest["stock"] == study.worker.t.LIBS["libggml-cpu"],
        "modified CPU build",
    )
    rec = json.loads(files["inputs.json"])
    need(
        [tuple(r["case"]) for r in rec] == sorted(audit.panel.KEYS)
        and len({r["prompt"] for r in rec}) == 12
        and all(
            r["lengths"][0] == audit.panel.SIZES[r["case"][0]][r["case"][1]]
            and r["lengths"][1] >= 2
            for r in rec
        ),
        "wrong input coverage",
    )
    pairs = audit.reconcile(
        json.loads(files["reader.json"]), json.loads(files["stock.json"])
    )
    cases = audit.cases(pairs)
    report = review.report(cases, audit.companions(pairs), forecast)
    evidence = {
        "protocol": PINS,
        "cases": cases,
        "report": report,
        "cpu_excerpt": True,
        "timing_eligible": False,
        **p.plan.DENY,
    }
    lesson = review.decide(report)
    lesson.update(evidence=sha(encode(evidence)))
    return plan, {"evidence": evidence, "lesson": lesson}, files


def verify(folder, previous):
    proof = json.loads((previous / "analysis.json").read_bytes())
    edge = json.loads((previous / "branch.json").read_bytes())
    raw = study.memory.read(previous / "reader.json", study.memory.PINS["reader.json"])
    forecast = study.predict(edge, proof["lesson"], proof["evidence"], raw)
    return analyze(folder, forecast)[1:]


def remember(store, folder, *, restore=False):
    with p.locked(store) as db:
        parents, forecast = study.proposal(db)
        need(restore or p.plan.record(db, "router_claim"), "no router claim")
        plan, result, files = analyze(folder, forecast)
        claim = p.plan.save(db, "router_claim", plan["scope"], plan, parents)
        scope = p.scope("router_memory", "router_review", "router_audit")
        proof = p.plan.save(
            db, "router_evidence", scope, result["evidence"], [claim, *parents], files
        )
        p.plan.save(
            db, "router_lesson", scope, result["lesson"], [proof, claim, *parents]
        )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    print(encode(verify(folder, folder / "v87")[0]).decode())
