"""Score the fixed selection. Failed transfers and mixed mechanisms remain vetoes."""

from fractions import Fraction
from itertools import combinations

from . import dream_output_audit as audit
from .dream_match import need

study = audit.study
prior = study.prior


def transfer(labels, forecast):
    if labels is None:
        return {"eligible": False, "reason": "context_dependence", "passed": False}
    tables = {**forecast["scores"], "half": ["1/2"] * 4}
    scores = {}
    for mode, values in tables.items():
        table = dict(zip(prior.CELLS, map(Fraction, values), strict=True))
        scores[mode] = [prior.loss(labels, table.__getitem__, k) for k in (0, 1)]
    chosen = forecast["chosen"]
    passed = all(
        scores[chosen][i] < min(scores["pooled"][i], scores["half"][i]) for i in (0, 1)
    )
    return {
        "eligible": True,
        "changed": sum(labels.values()),
        "unique": len(labels),
        "chosen": chosen,
        "brier": {k: list(map(str, v)) for k, v in scores.items()},
        "means": {k: str(sum(v) / 2) for k, v in scores.items()},
        "passed": passed,
    }


def coverage(items, stream):
    need(
        len(items) == 4 and type(stream) is int and stream in (0, 1),
        "invalid query budget",
    )

    def score(picks):
        return {
            k: sum(items[i][k] for i in picks)
            for k in ("repair", "narrow_changes", "different")
        }

    probes = {
        "dream": [stream * 2, stream * 2 + 1],
        "grid": [0, 3],
        "coordinate": [0, 1],
    }
    return {
        "budget": 2,
        "choices": probes,
        "achieved": {k: score(v) for k, v in probes.items()},
        "random": [score(v) for v in combinations(range(4), 2)],
        "total": score(range(4)),
    }


def summary(cases, forecast, partner_effects):
    need(
        [tuple(c["key"]) for c in cases] == list(prior.KEYS)
        and all(
            len(c["slots"]) == 2 and all(len(x) == 2 for x in c["slots"]) for c in cases
        ),
        "incomplete comparisons",
    )
    stable = all(c["stable"] and c["slots"][0] == c["slots"][1] for c in cases)
    rows = {(*c["key"], s): x for c in cases for s, x in enumerate(c["slots"][0])}
    labels = (
        prior.collapse({k: v["different"] for k, v in rows.items()})
        if stable and not partner_effects
        else None
    )
    result = transfer(labels, forecast)
    searches = {}
    totals = {}
    for wave in audit.panel.SIZES:
        group = [c["slots"][0] for c in cases if c["key"][0] == wave]
        if stable and not partner_effects:
            diagonal = [rows[wave, i, i, s] for s in (0, 1) for i in (0, 1)]
            searches[wave] = coverage(diagonal, forecast["probe_stream"][wave])
        totals[wave] = {
            k: sum(all(x["endpoints"][k] for x in pair) for pair in group)
            for k in ("segmented", "joint", "full")
        }
        totals[wave]["exact"] = sum(
            all(x["adaptive_exact"] for x in pair) for pair in group
        )
        totals[wave]["segmentation"] = sum(
            any(x["segmentation_changed"] for x in pair) for pair in group
        )
        totals[wave]["argmax"] = {
            k: sum(any(any(x["argmax"][k]) for x in pair) for pair in group)
            for k in ("segmented", "joint", "full")
        }
    tests = {
        k: sum(x[k] for x in rows.values())
        for k in (
            "prefix_equal",
            "control",
            "sibling",
            "matched_width",
            "different",
            "repair",
            "wide_changes",
            "narrow_changes",
            "argmax_change",
        )
    }
    clean = (
        stable
        and not partner_effects
        and all(tests[k] == len(rows) for k in ("prefix_equal", "control", "sibling"))
    )
    reciprocal = clean and tests["matched_width"] == len(rows)
    changed = [x for x in rows.values() if x["different"]]
    supported = reciprocal and bool(changed) and tests["repair"] == tests["different"]
    changed_nodes = [x["head_first"] for x in changed]
    # The first *observed* difference does not identify a kernel or a root cause.
    if not stable:
        next_test = "isolate_placement"
    elif partner_effects:
        next_test = "isolate_companion"
    elif not clean:
        next_test = "separate_pre_crop_geometry"
    elif not changed:
        next_test = "unsegmented_reference"
    elif not supported:
        next_test = "cross_output_content_and_position"
    elif all(x == "result_output" for x in changed_nodes):
        next_test = "isolate_vocabulary_projection"
    else:
        next_test = "isolate_first_changed_head_branch"
    return {
        "stable": stable,
        "partner_effects": partner_effects,
        "counts_first_placement": tests,
        "pairs_first_placement": totals,
        "changed_head_nodes": changed_nodes,
        "reciprocal": supported,
        "transfer": result,
        "search": searches,
        "next_test": next_test,
    }


def lesson(report):
    return {
        "forecast_passed": report["reciprocal"],
        "transfer_passed": report["transfer"]["passed"],
        "retain_grouping_for_retest": report["transfer"]["passed"]
        and report["reciprocal"],
        "unknown_root_cause": True,
        "next": {
            "target": report["next_test"],
            "fresh_only": True,
            "max_plans": 1,
            "allow_payment": False,
            "execute": False,
        },
        "gpu": False,
        "quality_measured": False,
        "timing_eligible": False,
        "service_change": False,
        **study.p.plan.DENY,
    }
