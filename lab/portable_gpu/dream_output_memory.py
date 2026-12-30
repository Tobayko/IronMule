"""Rebuild one bounded output-width diagnosis from frozen CPU observations."""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_output_review as review
from .dream_match import need

audit = review.audit
study = audit.study
p = study.p
PINS = {
    **study.PINS,
    "scope.json": "342fda74b3ead68fe2b669e6aed3078edfdcefb2ba29c65778fd477540151f06",
    "plan.json": "4bc734e97b1eb4358305499ba2b02afd46ed6e42962824e90626f8348044f862",
    "reader.json": "202651c510e9d66680c568f23c2d56157e4f908497867a8206030e45876b2ac6",
    "stock.json": "e767639b699eea52b353fa59674bd84cc1a848bf9e267678e1f2a74a434a034a",
}


def read(path, digest):
    need(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 8 << 20,
        "unbounded receipt",
    )
    raw = path.read_bytes()
    need(sha(raw) == digest, "unknown width receipt")
    return raw


def analyze(folder, forecast):
    files = {k: read(folder / k, h) for k, h in PINS.items()}
    plan = study.plan(forecast)
    need(files["plan.json"] == encode(plan) + b"\n", "changed plan")
    inputs = json.loads(files["inputs.json"])
    need(
        [tuple(r["case"]) for r in inputs] == list(study.prior.KEYS)
        and len({t["prompt"] for t in inputs}) == 8
        and all(
            r["lengths"][0] == audit.panel.SIZES[r["case"][0]][r["case"][1]]
            and r["lengths"][1] >= 2
            for r in inputs
        ),
        "wrong geometry",
    )
    pairs = audit.reconcile(
        json.loads(files["reader.json"]), json.loads(files["stock.json"])
    )
    cases = audit.diagnose(pairs)
    report = review.summary(cases, forecast, audit.partner_check(pairs))
    evidence = {
        "protocol": PINS,
        "forecast": forecast,
        "cases": cases,
        "report": report,
        "cpu_excerpt": True,
        "timing_eligible": False,
        **p.plan.DENY,
    }
    lesson = review.lesson(report)
    archived = json.loads(files["scope.json"])
    lesson.update(
        archive_scope={
            "archive": archived["archive"],
            "post_hoc": True,
            "ranked_by": archived["priority_by"],
            "mixed_groups": archived["mixed_groups"],
            "mixed_control_length": archived["priority_length"],
            "full_segmented_match_count": archived["whole_segmented_sequence"],
            "historical_throughput_inference": False,
            "service_transfer": False,
        }
    )
    lesson.update(evidence=sha(encode(evidence)))
    return plan, {"evidence": evidence, "lesson": lesson}, files


def verify(folder, previous):
    edge = json.loads((previous / "frontier.json").read_bytes())
    lesson = json.loads((previous / "analysis.json").read_bytes())["lesson"]
    raw = read(previous / "reader.json", study.frontier.memory.PINS["reader.json"])
    return analyze(folder, study.predict(edge, lesson, raw))[1:]


def remember(store, folder, *, restore=False):
    with p.locked(store) as db:
        parents, forecast = study.proposal(db)
        need(restore or p.plan.record(db, "output_claim"), "no output claim")
        plan, result, files = analyze(folder, forecast)
        claim = p.plan.save(db, "output_claim", plan["scope"], plan, parents)
        scope = p.scope(
            "output_scope", "output_memory", "output_review", "output_audit"
        )
        proof = p.plan.save(
            db, "output_evidence", scope, result["evidence"], [claim, *parents], files
        )
        p.plan.save(
            db, "output_lesson", scope, result["lesson"], [proof, claim, *parents]
        )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    print(encode(verify(folder, folder / "v86")[0]).decode())
