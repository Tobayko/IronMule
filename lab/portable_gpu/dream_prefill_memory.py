"""Replay signed CPU evidence without starting an inference or search worker."""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_prefill_isolation as isolation
from . import dream_prefill_verdict as verdict
from .dream_match import need

study, p = isolation.study, isolation.p
PINS = {
    "loader.json": "4e9fcd36cb5ff40560a2e30c12db89e1a719d799bb9a00b4ad88bf6d3b150aa6",
    "reader.json": "0330c467d9c915e8a65e77adf7d1bf1a9fe6e7e73873cb657f44cb1de4ab6da0",
}


def read(path, digest):
    need(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 4 << 20,
        "missing bounded evidence",
    )
    raw = path.read_bytes()
    need(sha(raw) == digest, "unknown prefill evidence")
    return raw


def verify(folder, previous):
    _, veto, fixed, files = isolation.diagnose(folder)
    images = {k: read(folder / k, d) for k, d in PINS.items()}
    need(
        encode(fixed) + b"\n" == images["loader.json"], "different isolated experiment"
    )
    rows = verdict.audit.controls(
        json.loads(images["reader.json"]),
        json.loads(files["stock.json"]),
        json.loads(read(previous / "flash.json", study.prior.PINS["flash.json"])),
        json.loads(
            read(previous / "observe.json", study.prior.memory.PINS["observe.json"])
        ),
    )
    report, lesson = verdict.review(rows)
    review = {
        "protocol": PINS,
        "report": report,
        "cpu_reader_only": True,
        **p.plan.DENY,
    }
    lesson["evidence"] = sha(encode(review))
    return {"veto": veto, "evidence": review, "lesson": lesson}, {**files, **images}


def remember(store, folder, previous, *, restore=False):
    with p.locked(store) as db:
        result, files = verify(folder, previous)
        fixed, deps = isolation.record(db, folder, restore)
        need(restore or p.plan.record(db, "isolated_claim"), "no isolated claim")
        claim = p.plan.save(db, "isolated_claim", fixed["scope"], fixed, deps)
        scope = p.scope(
            "prefill_memory", "prefill_verdict", "prefill_search", "prefill_audit"
        )
        proof = p.plan.save(
            db,
            "prefill_evidence",
            scope,
            result["evidence"],
            [claim, *deps],
            {k: files[k] for k in PINS},
        )
        p.plan.save(
            db, "prefill_lesson", scope, result["lesson"], [proof, claim, *deps]
        )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    print(encode(verify(folder, folder / "v84")[0]).decode())
