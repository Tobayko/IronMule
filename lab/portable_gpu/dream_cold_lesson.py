"""Post-hoc control relabeling to reject misleading isolated wins.

This is a diagnostic on existing rows. The middle position was always C.
The roles are not exchangeable, so these counts do not give a p-value.
"""

import argparse
import fcntl
import json
import os
from itertools import permutations
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_cold_study as study

plan, need = study.plan, study.need
PARENT = "3b3a492a2a7fffb2b03c4bf79272550c37fc6c669a7fe2c412ac040bb9c36367"
DEVICE = "620c5327be8dbedd987960f1a8940ad81597f5f88ced7832de877afc3f49d236"


def counterfactual(raw, design):
    study.check.checkpoints(raw, study.read("receipts"))
    comparisons = []
    positions = {a: set() for a in "ACX"}
    for i, (cell, order, _) in enumerate(design["schedule"]):
        arms, _, _ = study.check.packets(
            raw["waves"][3 * i : 3 * i + 3], i, order, cell, design["deadline_ns"]
        )
        if cell[0] == 2:
            continue
        for a, slots in positions.items():
            slots.add(order.index(a))
        comparisons.append({"cell": cell, "arms": arms})
    roles = {}
    factual = None
    for order in permutations("ACX"):
        rotate = [
            {
                "cell": row["cell"],
                "arms": {
                    dest: row["arms"][src]
                    for src, dest in zip(order, "ACX", strict=True)
                },
            }
            for row in comparisons
        ]
        trial = study.check.timing.score(rotate)
        if order == tuple("ACX"):
            factual = trial
        cells = [r["cell"] for r in trial["details"] if r["clear"]]
        faster = [
            r["cell"]
            for r in trial["details"]
            if all(r["times"]["C"]["elapsed"] < r["times"][a]["elapsed"] for a in "AX")
        ]
        hits = {
            "clear": cells,
            "faster": faster,
            "positions": sorted(positions[order[1]]),
        }
        need(roles.setdefault(order[1], hits) == hits, "control order affects decision")
    return factual, roles


def analyze(raw, design, decision, device):
    need(
        sha(encode(decision)) == PARENT and sha(encode(device)) == DEVICE,
        "changed parents",
    )
    factual, roles = counterfactual(raw, design)
    need(
        encode(study.check.diagnose(factual, design)) == encode(decision)
        and decision["retire_projection"],
        "wrong lesson",
    )
    failures = [
        r
        for r in decision["observations"]
        if r["control_log_spread"] >= abs(r["predicted_log"])
    ]
    grouped = [v["same_wave_55"] for v in device["seeds"].values()]
    need(
        len(grouped) == 2
        and not device["matched_prompts"]
        and not device["ttft_measured"],
        "unmatched transfer",
    )
    inadequate = all(
        not r["by_exact_symbol"]["single_family_can_beat"]
        and r["shared_savings"]["gap_if_all_mmq_free_ns"] > 0
        for r in grouped
    )
    return {
        "post_hoc": True,
        "roles": roles,
        "spread_at_least_prediction": len(failures),
        "position_confounded": all(len(r["positions"]) < 3 for r in roles.values()),
        "specific_to_candidate": all(
            len(roles["C"]["clear"]) > len(roles[a]["clear"]) for a in "AX"
        ),
        "single_shared_symbol_insufficient_in_archive": inadequate,
        "reuse_cold_claim": False,
        "transfer_to_gpu": False,
        "causal_proof": False,
        "future_control_orders": ["".join(x) for x in permutations("ACX")],
        "next": "compare_device_work_at_equal_prompt_count"
        if inadequate
        else "review_device_shape_attribution",
        **plan.DENY,
    }


def remember(store):
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        a, b = [plan.record(db, k) for k in ("decision", "device")]
        need(a and b and b["dependencies"] == [a["id"]], "missing device decision")
        raw = study.read("run")
        _, design = plan.design(db)
        need(raw["design"] == sha(encode(design)), "wrong design")
        result = analyze(raw, design, a["payload"], b["payload"])
        original, _ = counterfactual(raw, design)
        need(
            encode(original)
            == encode(json.loads(db.read_artifact(a["id"], "timing.json"))),
            "timing drift",
        )
        plan.save(db, "lesson", plan.scope("lesson"), result, [a["id"], b["id"]])
        db.verify()
        return result
    finally:
        os.close(fd)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", type=Path, required=True)
    print(encode(remember(cli.parse_args().store)).decode())
