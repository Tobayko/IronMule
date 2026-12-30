"""Bind per-program causal questions, estimates, compiler observations and vetoes."""

from ironmule._experience_store import encode, sha

from . import dream_slots466_private as observation
from .dream_match import need

learn = observation.report
paired = learn.paired
review = paired.review
audit = review.numerical
study = audit.study
proof = study.proof
gen = study.gen
same = study.same
get = study.get


def votes(learning, arm):
    (fold,) = [x for x in learning["folds"] if arm in x["withheld"]]
    need(arm not in fold["training"], "training overlap")
    items = {}
    for count, predictions in fold["forecasts"].items():
        (item,) = [x for x in predictions["items"] if x["id"] == arm]
        items[count] = {
            "forecast": item["forecast"],
            "error": item["error"],
            "risk_loss": item["squared_probability_error"],
            "hit": item["structural_hit"],
        }
    return items


def ordered(raw, report):
    docs = audit.docs(raw)
    bound = docs["diagnostic"]["freeze"]["study"]
    choice = get(raw, "policy459")
    images = get(raw, "attest461")["builds"]
    previous = get(raw, "attest448")["images"]
    deployed = get(raw, "attest462")["rows"]
    ptx = get(raw, "result463")["programs"]
    sass = get(raw, "result464")["programs"]
    learned = get(raw, "learned466")
    charges = learned["account"]["by_program"]
    result = {}
    for arm in gen.ARMS:
        older = gen.ancestor(arm)
        spec = choice["arms"][arm]
        path = spec["treatment"]
        before = previous[older]
        late = bound["order"][arm]
        commits = [stage["early"] for stage in late["events"]]
        issued = [stage["issued"] for stage in late["events"]]
        same(issued, path["lead"])
        same(sum(commits), sass[arm]["committed_before_read"])
        question = report["vs_parent"][arm]
        reasons = question["vetoes"]
        prediction = votes(learned["evaluation"], arm)
        measured = report["totals"][arm]
        need(
            all(p["hit"] is (not reasons) for p in prediction.values())
            and measured["overlap_candidates"] == sum(commits)
            and measured["issued_before_read"] == sum(issued)
            and (
                ("overlap-order" in reasons) == late["rejected"] == (issued != commits)
            )
            and spec["parent"] == older
            and images[arm]["header"] == get(raw, "begin459")["sources"][arm]["header"],
            "mismatched result",
        )
        counter = [
            i for i, x in enumerate(report["paired"]) if arm in (x["from"], x["to"])
        ]
        need(
            counter and ptx[arm]["values"] == sass[arm]["fused"] == 443392,
            "missing controlled response",
        )
        result[arm] = {
            "code_parent": older,
            "previous_code": before["section"],
            "code": images[arm]["code"],
            "header": images[arm]["header"],
            "change": path["mode"],
            "period": path["period"],
            "expression": path["change"],
            "phase": before["state"],
            "previous_veto": question["parent_vetoes"],
            "recorded_host_dispatch": deployed[arm]["digest"],
            "early_commit_target": path["lead"],
            "early_commit_observed": commits,
            "early_issue_observed": issued,
            "strict_overlap_failed": late["rejected"],
            "counterexamples": late["events"] if late["rejected"] else [],
            "diagnostic_only": sass[arm]["diagnostic_only"],
            "sm86_read_excess": sass[arm]["extra_words_per_cta"],
            "sm86_traces": sass[arm]["traces"],
            "ptx_leads": ptx[arm]["counters"]["leads"],
            "sm86_leads": sass[arm]["main"]["leads"],
            "whole": measured,
            "delta": question["delta"],
            "order_risks": question["risk"],
            "errors": report["which"][arm],
            "questions": question["prediction_checks"],
            "vetoes": reasons,
            "status": "blocked" if reasons else "instruction_count_only",
            "matched_interventions": counter,
            "contrast_beyond_unrolling": report["interaction"].get(arm),
            "decision_checks": prediction,
            "worker_ns": charges[arm],
            "latency_attribution": None,
            "transfer": None,
            "reward_for_service": None,
        }
    return result


def pack(raw):
    report = get(raw, "result466")
    learning = get(raw, "learned466")
    earlier = get(raw, "lesson449")["report"]
    workload = get(raw, "exposure437")["paired_55"]
    same(workload, earlier["paired_55"])
    verification = get(raw, "result464")
    known = get(raw, "linked466")
    built = get(raw, "attest461")
    corpus = get(raw, "expected414")
    confirm = ordered(raw, report)
    missing = [k for k, t in confirm.items() if t["strict_overlap_failed"]]
    same(missing, list(audit.veto.BLOCKED))
    proposed = [k for k, t in confirm.items() if not t["vetoes"]]
    same(proposed, report["count_advances"])
    need(not set(missing) & set(report["geometry"]["frontier"]), "lost mandatory veto")
    return {
        "schema": "physical_slot_interventions/v1",
        "scope": "frozen CPU vectors and correlated PTX and SASS simulations only",
        "lineage": {
            "journal_parent": sha(encode(get(raw, "lesson458"))),
            "compiler_parent": sha(encode(get(raw, "lesson449"))),
            "local_service_generation": None,
            "hardware_qualification": False,
        },
        "device_requested": "SM86 offline",
        "cpu_capture": {
            "hardware": earlier["hardware"],
            "software": earlier["engine"],
            "scope": earlier["identity_scope"],
            "n": corpus["count"],
            "archive": corpus["from_cpu"],
            "other": corpus["count"] - corpus["from_cpu"],
            "evidence": sha(raw["expected414.json"]),
        },
        "compiler": get(raw, "begin459")["toolchain"],
        "width": 8,
        "operator": "Q4_K gate/up projection",
        "markers_55": workload,
        "bottleneck_hypothesis": "physical_address_instructions_and_reload_cost_at_fixed_Q4_work",
        "attribution": "changes_in_compiler_output_for_specific_equal_inputs",
        "device_cause": None,
        "preactivation_commitment": known["linked"],
        "independent_replications": 0,
        "activation_math": False,
        "cpu_checks_per_program": built["host"]["oracle"],
        "sass_arithmetic_values": verification["fused"],
        "ptx_arithmetic_values": get(raw, "result463")["values"],
        "strict_reader_values": verification["regular_values"],
        "blocked_reader_values": verification["diagnostic_values"],
        "correlated_projections": known["bytes"] // 4,
        "programs": confirm,
        "vetoed_overlap": missing,
        "count_only": proposed,
        "ablations": report["paired"],
        "frontier": report["geometry"],
        "observed_prediction_errors": report["missed"],
        "budget": learning["account"],
        "search": learning["evaluation"],
        "watcher": "no qualifying service run",
        "new_gpu_actions": 0,
        "predicted_speed": None,
        "ttft": None,
        "throughput": None,
        "g2": False,
        "adopt": False,
        "service": False,
        "next": "pause",
    }
