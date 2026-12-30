"""Preserve the timing veto even after restoring exact native computation."""

import json

from ironmule._experience_store import sha

from . import dream_route_diagnosis as diagnosis
from .dream_match import need

p, c = diagnosis.p, diagnosis.c
REPACKED = "ed885a5bdb87cab47236359542e1406399cec5803a16de53baad424007bc98a5"
PINS = {
    "repacked.json": REPACKED,
    "repack.json": diagnosis.REBUILD,
    "repair.md": diagnosis.changed.RULE,
}


def audit(results, reference):
    need(len(results) == 40 and len(reference) == 10, "repack coverage")
    differences = []
    for j, item in enumerate(results):
        row = reference[j // 4]
        block = row["layers"][j % 4]
        need(
            all(item[k] == row[k] for k in ("seed", "wave", "step"))
            and item["block"] == j % 4
            and item["ids"] == diagnosis.experiment.aliases(block["ids"])
            and item["ns"] == [[0, 0, 0]] * 6,
            "untimed layout controls",
        )
        need(
            set(item["outputs"]) == {"gate", "up", "swiglu", "down"},
            "missing operation",
        )
        for key, pair in item["outputs"].items():
            if pair != block["stages"][key]:
                differences.append([j, key])
    return {
        "mismatches": differences,
        "stage_pairs_matching": 160 - len(differences),
        "layout_explains_mismatch": not differences,
        "timing_eligible": False,
        "original_veto_retained": True,
        "timed": False,
        "gpu_test": False,
        **p.plan.DENY,
    }


def remember(store, folder, *, restore=False):
    with p.locked(store) as db:
        failed, code, proposal, rows = diagnosis.reject(db, folder, restore)
        need(restore or p.plan.record(db, "repack_claim"), "no repack claim")
        files = {k: c.host.old.prior.artifact(folder / k, v) for k, v in PINS.items()}
        need(
            json.loads(files["repack.json"])["source"]
            == sha(diagnosis.changed.source()),
            "worker source",
        )
        result = audit(json.loads(files["repacked.json"]), rows)
        claim = p.plan.save(db, "repack_claim", code, proposal, [failed])
        p.plan.save(
            db, "repack_result", p.scope("route_recovery"), result, [claim], files
        )
    return result
