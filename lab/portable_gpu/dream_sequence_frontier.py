"""Narrow the next diagnostic without reclassifying a preliminary logit veto."""

import json

from ironmule._experience_store import encode, sha

from . import dream_sequence_memory as memory
from .dream_match import need

p = memory.p
PARENT = "ce3fba74c85a0b141c6354ceb652980d069bdac5e5a4178f6a4edc73d07cb41f"


def compare(one, two):
    matches = []
    for a, b in zip(one, two, strict=True):
        layers = []
        for x, y in zip(a["trace"], b["trace"], strict=True):
            layers.append(
                {
                    "stage": [
                        m["stage"] == n["stage"]
                        for m, n in zip(x["layers"], y["layers"], strict=True)
                    ],
                    "edge": x["edge"] == y["edge"],
                }
            )
        matches.append(
            {
                "calls": layers,
                "prefill": [
                    u == v for u, v in zip(a["prefill"], b["prefill"], strict=True)
                ],
                "decode": [
                    u == v for u, v in zip(a["decode"], b["decode"], strict=True)
                ],
            }
        )
    return matches


def narrow(comparison):
    need(len(comparison) == 2, "both streams required")
    errors = []
    for s, one in enumerate(comparison):
        need(
            len(one["prefill"]) == len(one["calls"]) in (1, 2)
            and len(one["decode"]) == 2,
            "call drift",
        )
        for i, (row, matched) in enumerate(
            zip(one["calls"], one["prefill"], strict=True)
        ):
            need(len(row["stage"]) == 3, "missing layer")
            if not all(row["stage"]) or not row["edge"]:
                return "earlier_path", []
            if not matched:
                errors.append([s, i, i == len(one["calls"]) - 1])
        if not all(one["decode"]):
            return "decode_difference", []
    return ("output_interval" if errors else "matched"), errors


def localize(lesson, raw):
    need(
        sha(encode(lesson)) == PARENT
        and lesson["followup"]["action"] == "trace_first_changed_serial_layer"
        and lesson["followup"]["fresh_only"]
        and not lesson["adopt"]
        and sha(raw) == memory.PINS["reader.json"],
        "different diagnostic",
    )
    rows = {tuple(x["key"]): x["streams"] for x in json.loads(raw)}
    conflicts = []
    compared = []
    for mode in memory.study.panel.SIZES:
        ref = "serial" if mode == "copy" else "chunk"
        for i, j in memory.audit.PAIRS:
            key = (mode, i, j)
            for rep in (0, 1, 2):
                selected = rows[mode, i, j, lesson["selection"], rep]
                pair = compare(selected, rows[mode, i, j, ref, rep])
                alt = compare(selected, rows[mode, i, j, "split", rep])
                if not rep:
                    baseline = pair, alt
                need((pair, alt) == baseline, "order-dependent explanation")
            state, errors = narrow(pair)
            if state == "output_interval":
                conflicts.extend([*key, *item] for item in errors)
            compared.append(
                {
                    "key": list(key),
                    "status": state,
                    "split_same": narrow(alt)[0] == "matched",
                }
            )
    ready = bool(conflicts) and all(
        v["status"] in ("matched", "output_interval") and v["split_same"]
        for v in compared
    )
    return {
        "parent": PARENT,
        "post_hoc": True,
        "pairs": compared,
        "differences": conflicts,
        "known_cause": False,
        "interval_only": ready,
        "next": {
            "target": "compare_attention_and_output_head"
            if ready
            else "isolate_earlier_path",
            "required": [
                "new_prompts",
                "same_segmentation",
                "both_slots",
                "both_streams",
                "final_norm",
                "final_logits",
                "unmodified_joint",
                "unmodified_serial",
            ],
            "max_plans": 1,
            "execute": False,
            "allow_payment": False,
        },
        "gpu": False,
        "service_change": False,
        "quality_measured": False,
        "timing_eligible": False,
        **p.plan.DENY,
    }


def remember(store):
    with p.locked(store) as db:
        source = p.plan.record(db, "sequence_evidence")
        lesson = p.plan.record(db, "sequence_lesson")
        need(
            source
            and lesson
            and lesson["dependencies"][0] == source["id"]
            and sha(encode(source["payload"])) == lesson["payload"]["evidence"],
            "wrong family",
        )
        result = localize(
            lesson["payload"], db.read_artifact(source["id"], "reader.json")
        )
        p.plan.save(
            db,
            "sequence_frontier",
            p.scope("sequence_frontier"),
            result,
            [lesson["id"], source["id"]],
        )
    return result
