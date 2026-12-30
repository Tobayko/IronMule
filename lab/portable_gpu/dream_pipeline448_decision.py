"""Replay the complete registered set before deriving a restricted next question."""

from ironmule import tile_tradeoff
from ironmule._experience_store import sha

from . import dream_pipeline448_study as study
from .dream_match import need

ANCHOR = "c5a3d912a7ef8d098812ffc22599251dbe73a6e4d232e7f16310a3c8f865d699"


def _record(name, item):
    m = item["measurements"]
    checks = item["predictions"]
    failed = [k for k, v in checks.items() if not v["matched"]]
    need(
        all(
            k == "logical_payload_words" and "payload_words" in item["unresolved"]
            for k in failed
        ),
        "unclassified forecast error",
    )
    waits, remainder = divmod(checks["waits"]["observed"], 96)
    need(remainder == 0, "unequal copy depth")
    return tile_tradeoff.Arm(
        name,
        item["width"],
        item["state"],
        item["section"],
        m["registers"],
        m["allocated"],
        m["banks_per_k"],
        m["rounds"],
        waits,
        m["fences"],
        m["merged_stages"],
        m["late_headers"],
        m["all_warp_sites"],
        m["stress_warp_sites"],
        tuple(item["unresolved"]),
    )


def explain(raw):
    need(sha(raw["attest448.json"]) == ANCHOR, "stale forecast")
    data = study.get(raw, "attest448")
    groups = {}
    for width in (8, 16):
        groups[width] = {}
        for family, tag in (("linear", "p"), ("xor", "x")):
            names = [k for k in study.proof.ARMS if k.startswith(f"j{width}{tag}")]
            groups[width][family] = tuple(_record(k, data["images"][k]) for k in names)
    answer = tile_tradeoff.study(groups)
    errors = {}
    cases = study.get(raw, "attest446")["programs"]
    for k, item in data["images"].items():
        row = cases[k]
        pred = item["predictions"]["logical_payload_words"]
        need(row["counts_match"] == pred["matched"], "changed counter status")
        if not pred["matched"]:
            gap = pred["observed"] - pred["predicted"]
            need(
                gap == 96 * 4096 and item["measurements"]["shared_scalar_reads"] == 2,
                "unexplained excess",
            )
            errors[k] = {
                "kind": "extra_scale_requests",
                "severity": "counter_veto",
                "excess_words_per_active_block": gap // 96,
                "model_status": "rejected",
                "comparison": "predicted_before_matching_layout"
                if k == "j8x2"
                else "retrospective",
                "mechanism": "direct_instruction_use_of_reloaded_halves",
                "runtime_impact": None,
            }
    need(
        set(errors) == set(study.proof.finish.dynamic.RELOAD), "unknown failure pattern"
    )
    return {
        "scope": "offline_compiler_interventions",
        "measurements": ANCHOR,
        "coverage": study.get(raw, "next438")["protocol"],
        "new_devices": 0,
        "error_feedback": errors,
        "decision": answer,
        "proposals_launched": 0,
        "adopt": False,
        "g2": False,
        "hold_until": [
            "new_independent_design",
            "matching_eligibility",
            "local_qualification",
            "fresh_budget_check",
        ],
    }
