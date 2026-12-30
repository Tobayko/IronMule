"""Reconstruct joint host evidence and veto a redundant search prior."""

import argparse
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_bridge_collect as collect
from . import dream_bridge_search as search
from .dream_match import need

p, cases = collect.p, collect.cases
PLAN = "4e7859cfa460a45744d009a57d3af5b3ceb26782f660584b7151532dea288fa8"
PINS = {
    **collect.PINS,
    "plan.json": PLAN,
    "protocol.md": "9ae4d8a05d933aeebf2a0ff110ae2d6c20124b155b5f0e440225d227694c3988",
    "capture.json": "9a8610c3837ea399e3e2b5c9214826d1a2a9645e8f550960326a823f610fea28",
    "forecast.md": search.frozen.PROTOCOL,
    "search.md": search.PROTOCOL,
    "transfer.json": "314e00eea046772b8ea09ea0f1ab86648acefb25b84eefeafd3cf8eae214182d",
    "search.json": "0bd3b92736baf7eba77b5077c409716d7f7e41b89884f4cd1ab66f591e235357",
}


def critique(rows):
    # Keep every counterexample. An accurate magnitude need not buy a
    # single different experiment under a rank-based decision rule.
    same, misses = 0, []
    for row in rows["decisions"]:
        plans = row["plans"]
        same += int(plans["meta"] == plans["q4"])
        y = row["q5_delta_ns"]
        gap = max(y) - max(y[i] for i in plans["meta"])
        if gap:
            misses.append(
                {
                    "group": row["group"],
                    "observation": row["observation"],
                    "best_position": y.index(max(y)),
                    "miss_ns": gap,
                }
            )
    redundant = same == len(rows["decisions"])
    failed = {k: v["failed_against"] for k, v in rows["groups"].items()}
    return {
        "same_as_untrained": same,
        "redundant": redundant,
        "retired": redundant or any(failed.values()),
        "misses": misses,
        "failed_controls": failed,
        "require_different_rankings": True,
        "allow_posthoc_refit": False,
    }


def diagnose(fixed, receipt, forecast, rows):
    control, only4, only5, both = [r["visits_by_wave"] for r in receipt]
    for i, overlap in enumerate(cases.OVERLAP):
        unchanged = 1 << 20
        shared = unchanged - overlap * (1 << 16)
        need(
            control[i] == [unchanged] * 2
            and both[i] == [shared] * 2
            and only4[i] == [shared, unchanged]
            and only5[i] == [unchanged, shared],
            "unisolated intervention",
        )
    verdict = critique(rows)
    evidence = {
        "protocols": PINS,
        "runs": receipt,
        "visits_metric": "host_lane_loop_iterations",
        "f32_outputs": 24 * (8192 + 32768 + 4096),
        "q8_blocks": 24 * 256,
        "cpu_only": True,
        "actual_model_weights": False,
        "executed_device": False,
        "same_address_evidence": False,
        "compiler": fixed["compiler"],
        **p.plan.DENY,
    }
    # Next probe needs fresh, paired routing data. The old trace has
    # no physical IDs. Never infer them from either timing series.
    probe = None
    if (
        fixed["compiler"]["stack_removed"]
        and forecast["all_contrasts"]
        and verdict["retired"]
    ):
        probe = {
            "target": "verify_physical_overlap",
            "requires": [
                "actual_top8_ids",
                "bound_q4_and_q5",
                "device_execution_counts",
                "matched_outputs",
                "per_stage_timings",
            ],
            "controls": list(cases.ARMS),
            "include_disjoint": True,
            "max_plans": 1,
            "allow_payment": False,
            "execute": False,
        }
    decision = {
        "capture": forecast["capture"],
        "evidence": sha(encode(evidence)),
        "forecast": forecast["lesson"],
        "search": verdict,
        "diagnostic_budget": rows["label_budget"],
        "proposal": probe,
        "actual_overlap_known": False,
        "transfer_to_new_device": False,
        "device_speed": None,
        **p.plan.DENY,
    }
    return {"evidence": evidence, "decision": decision}


def analyze(folder, profile):
    files = {
        k: collect.build.old.prior.artifact(folder / k, v) for k, v in PINS.items()
    }
    fixed, _, waves = collect.plan({k: files[k] for k in collect.PINS})
    need(encode(fixed) + b"\n" == files["plan.json"], "different host protocol")
    receipt = []
    for mode, k in enumerate(cases.ARMS):
        file = folder / (k + ".bin")
        need(
            file.is_file() and not file.is_symlink() and file.stat().st_size == 1195776,
            "frame size",
        )
        data = file.read_bytes()
        receipt.append(cases.verify(data, waves, mode))
        need(sha(data) == fixed["expected"][k], "host prediction")
        files[file.name] = data
    forecast = search.frozen.evaluate(profile)
    iforecast = search.evaluate(profile, forecast)
    for k, obj in (("capture", receipt), ("transfer", forecast), ("search", iforecast)):
        need(encode(obj) + b"\n" == files[k + ".json"], "changed " + k)
    return fixed, diagnose(fixed, receipt, forecast, iforecast), files


def remember(store, folder, profile, *, restore=False):
    with p.locked(store) as db:
        last = collect.parent(db)
        need(restore or p.plan.record(db, "bridge_claim"), "no bridge claim")
        fixed, report, files = analyze(folder, profile)
        claim = p.plan.save(db, "bridge_claim", fixed["scope"], fixed, [last])
        code = p.scope(
            "bridge_memory",
            "bridge_forecast",
            "bridge_search",
            "expert_forecast",
            "expert_transfer",
        )
        proof = p.plan.save(
            db, "bridge_evidence", code, report["evidence"], [claim], files
        )
        p.plan.save(db, "bridge_lesson", code, report["decision"], [proof, last])
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    print(encode(analyze(args.folder, args.profile)[1]).decode())
