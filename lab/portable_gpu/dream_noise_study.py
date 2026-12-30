"""Regrade the stock trial, join independent evidence chains, and abstain on drift."""

import argparse
import fcntl
import os
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_noise as plan
from . import dream_noise_http as http
from . import dream_noise_review as grade

need = plan.need


def revision():
    return {
        p.name: sha(p.read_bytes())
        for p in (
            plan.ROOT / f"dream_noise_{name}.py"
            for name in (
                "review",
                "study",
                "http",
                "bound",
                "veto",
                "stage",
                "margin",
                "archive",
            )
        )
    }


def save(db, stage, scope, payload, deps, files):
    def validate(row):
        need(
            row["scope"] == scope
            and row["dependencies"] == deps
            and encode(row["payload"]) == encode(payload)
            and set(row["artifacts"]) == set(files)
            and all(db.read_artifact(row["id"], k) == v for k, v in files.items()),
            "changed " + stage,
        )
        return row["id"]

    row = plan.record(db, stage)
    if row is None:
        db.append("noise." + stage, scope, payload, dependencies=deps, artifacts=files)
        row = plan.record(db, stage)
    return validate(row)


def combine(cpu, gpu):
    limited = gpu["primary"]["mixed"]["blocked_any"]
    need(
        not any(cpu[k] or gpu[k] for k in plan.DENY)
        and not gpu["rank_change"]
        and not cpu["repeat"],
        "forbidden action",
    )
    return {
        "cpu": sha(encode(cpu)),
        "gpu": sha(encode(gpu)),
        "cpu_research_only": cpu["more_research_only"],
        "gpu_research_only": gpu["g2_controls"]["use_for_diagnosis_only"],
        "target": gpu["targets"]["next_measurement"],
        "trace_plan": gpu["wave_diagnosis"]["next_diagnostic"],
        "paired_only_counterexamples": limited,
        "repeat_allowed": False,
        "exclude_observations": False,
        "change_ranker": False,
        "change_watcher": False,
        "require_fresh_qualification": True,
        **plan.DENY,
    }


def audit(db, tok, *, restore=False):
    db.verify()
    anchor, design = plan.parent(db)
    (ancestor,) = db.entries(kind="parent.analysis")
    need(
        not ancestor["imported"]
        and encode(ancestor["payload"]) == encode(http.archive.origin.replay()),
        "HTTP ancestor",
    )
    if not restore:
        need(plan.record(db, "claim") is not None, "no local control study")
    scope = plan.scope()
    versions = revision()
    raw = http.read("epyc-noise", grade.PIN)
    history = http.history()
    need(raw["plan"] == sha(encode(design)), "different experiment")
    result = grade.regrade(raw, design, tok)
    report = http.analyze(history)
    summary = combine(result, report)
    need(revision() == versions and scope == plan.scope(), "source drift")
    claim = save(db, "claim", scope, design, [anchor], {})
    local = save(
        db,
        "result",
        {"inputs": grade.PIN, "review": versions},
        result,
        [claim],
        {"cpu.json": encode(raw) + b"\n"},
    )
    remote = save(
        db,
        "http",
        {"inputs": http.HISTORY, "sources": http.PINS, "review": versions},
        report,
        [ancestor["id"]],
        {"http.json": encode(history) + b"\n"},
    )
    save(db, "decision", {"review": versions}, summary, [local, remote], {})
    db.verify()
    return {"cpu": result, "http": report, "decision": summary}


def review(model, store, *, restore=False):
    plan.prior.audit(model, store)
    from ironmule.gguf_tokenizer import GgufTokenizer

    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        with closing(GgufTokenizer(str(model.resolve(strict=True)))) as tok:
            return audit(db, tok, restore=restore)
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--restore-receipts", action="store_true")
    args = parser.parse_args()
    print(
        encode(review(args.model, args.store, restore=args.restore_receipts)).decode()
    )
