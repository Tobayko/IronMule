"""Plan one discriminating follow-up from the rejected transfer and both width controls."""

from ironmule._experience_store import encode, sha

from . import dream_output_memory as memory
from .dream_match import need

p = memory.p
PARENT = "6de667a083b9eb13cc1a73c41477ab7c3b633787362fe2020c769bfabf102b64"
ROUTER = "ffn_moe_logits-3"
SIGNATURE = {
    ROUTER,
    "ffn_moe_probs-3",
    "ffn_moe_weights_norm-3",
    "ffn_moe_out-3",
    "ffn_out-3",
    "l_out-3",
    "result_norm",
}


def classify(x):
    delta = x["delta"]
    if not all(
        x[k] for k in ("matched_width", "prefix_equal", "control", "sibling")
    ) or any(delta.get(k) for k in ("all", "last", "early", "edge")):
        return "unresolved_controls"
    nodes = delta["head"]
    if not nodes:
        return "unobserved" if x["different"] else "unchanged"
    want = SIGNATURE | ({"result_output"} if x["different"] else set())
    if (
        len(nodes) != len(want)
        or set(nodes) != want
        or nodes[0] != ROUTER
        or not x["wide_changes"] == x["different"] == x["narrow_changes"] == x["repair"]
    ):
        return "other_branch"
    return "visible" if x["different"] else "hidden"


def derive(lesson, evidence):
    need(
        sha(encode(lesson)) == PARENT
        and lesson["evidence"] == sha(encode(evidence))
        and lesson["next"]["target"] == "isolate_first_changed_head_branch"
        and lesson["forecast_passed"]
        and not lesson["transfer_passed"]
        and not lesson["retain_grouping_for_retest"]
        and not lesson["next"]["execute"],
        "invalid transfer",
    )
    report = evidence["report"]
    cases = evidence["cases"]
    need(
        report["reciprocal"]
        and not report["transfer"]["passed"]
        and not report["partner_effects"]
        and len(cases) == 8,
        "inconsistent decisions",
    )
    counts = {}
    for mode in memory.audit.panel.SIZES:
        group = [c for c in cases if c["key"][0] == mode]
        need(
            len(group) == 4
            and all(c["stable"] and c["slots"][0] == c["slots"][1] for c in group),
            "slot disagreement",
        )
        labels = [classify(x) for c in group for x in c["slots"][0]]
        need(
            len(labels) == 8 and set(labels) == {"visible", "hidden"},
            "mixed or incomplete signature",
        )
        counts[mode] = {k: labels.count(k) for k in ("visible", "hidden")}
    return {
        "parent": PARENT,
        "first_observed": ROUTER,
        "counts": counts,
        "causal_kernel_identified": False,
        "expert_ids_inferred": False,
        "risk_grouping_retired": True,
        "post_hoc": True,
        "next": {
            "target": "compare_router_per_row",
            "max_plans": 1,
            "fresh_only": True,
            "controls": ["stock", "adaptive", "router_only", "adaptive_plus_router"],
            "require": [
                "same_rows",
                "both_slots",
                "router_inputs",
                "router_scores",
                "top8_ids",
                "normalized_weights",
                "shared_branch",
                "final_norm",
                "all_logits",
                "kv_writes",
                "both_streams",
                "reverse_repeat",
            ],
            "mixed_pair_size": lesson["archive_scope"]["mixed_control_length"],
            "keep_separate_55_26": True,
            "allow_payment": False,
            "execute": False,
        },
        "gpu": False,
        "timing_eligible": False,
        "service_change": False,
        **p.plan.DENY,
    }


def remember(store):
    with p.locked(store) as db:
        proof = p.plan.record(db, "output_evidence")
        lesson = p.plan.record(db, "output_lesson")
        need(
            proof and lesson and lesson["dependencies"][0] == proof["id"],
            "missing branch",
        )
        result = derive(lesson["payload"], proof["payload"])
        p.plan.save(
            db,
            "output_branch",
            p.scope("output_branch"),
            result,
            [lesson["id"], proof["id"]],
        )
    return result
