"""Audit whether the search objective preserved either reference, after selection."""

from ironmule._experience_store import encode, sha

from . import dream_prefill_memory as memory
from .dream_match import need

p = memory.p
PARENT = "3869d69b7ad12ed933250ed0caa37f9998453d80844582d446ba715bf9cb75ed"


def discrepancy(comparison):
    need(
        set(comparison) == {"final_prompt", "decode_first", "decode_second"}
        and len(comparison["decode_first"]) == len(comparison["decode_second"]) == 2,
        "incomplete reference",
    )
    values = [
        comparison["final_prompt"],
        *comparison["decode_first"],
        *comparison["decode_second"],
    ]
    need(all(type(v) is bool for v in values), "missing comparison")
    return any(values)


def reflect(report):
    """This is a post-hoc falsification check. It cannot change the prior ranking."""
    evidence = report["evidence"]
    detail = evidence["report"]
    need(sha(encode(evidence)) == report["lesson"]["evidence"], "detached evidence")
    by_key = {
        (s, w, m): row
        for row in detail["tests"]
        for s, w, mode, m in [row["key"]]
        if mode == "joint"
    }
    need(
        len(by_key) == len(detail["fidelity"]) == 20
        and [list(k) for k in by_key] == [r["key"] for r in detail["fidelity"]],
        "paired references",
    )
    changed = []
    stable = []
    for ref in detail["fidelity"]:
        key = ref["key"]
        trial = by_key[tuple(key)]
        need(ref["stable"] is trial["stable"], "stability drift")
        for step, match in enumerate(trial["argmax"][2:]):
            if not match:
                changed.append([*key, step])
        if ref["stable"]:
            stable.append(
                {
                    "key": key,
                    "joint_changed": discrepancy(ref["versus_stock"]),
                    "serial_changed": discrepancy(ref["versus_serial"]),
                }
            )
    stock_misses = sum(int(item["joint_changed"]) for item in stable)
    serial_misses = sum(int(item["serial_changed"]) for item in stable)
    return {
        "parent": sha(encode(evidence)),
        "post_hoc": True,
        "argmax_flips_at_forced_decode": changed,
        "stable_masks": stable,
        "stock_misses": stock_misses,
        "serial_misses": serial_misses,
        "invariance_implies_fidelity_falsified": bool(stock_misses or serial_misses),
        "require": [
            "same_companion_pair",
            "original_joint",
            "original_serial",
            "both_output_streams",
            "separate_full_quality_gate",
        ],
        "avoid_reissuing": [
            r["key"] for r in stable if r["serial_changed"] or r["joint_changed"]
        ],
        "followup": {
            **report["lesson"]["followup"],
            "reject_same_fixture": True,
            "test": "per_sequence_expert_counts"
            if serial_misses
            else "independent_reference",
        },
        "quality_measured": False,
        "service_change": False,
        "select_for_speed": False,
        **p.plan.DENY,
    }


def remember(store):
    with p.locked(store) as db:
        raw = p.plan.record(db, "prefill_evidence")
        lesson = p.plan.record(db, "prefill_lesson")
        need(
            raw
            and lesson
            and lesson["dependencies"][0] == raw["id"]
            and sha(encode(raw["payload"])) == PARENT,
            "missing linked diagnosis",
        )
        result = reflect({"evidence": raw["payload"], "lesson": lesson["payload"]})
        p.plan.save(
            db,
            "prefill_guard",
            p.scope("prefill_guard"),
            result,
            [lesson["id"], raw["id"]],
        )
    return result
