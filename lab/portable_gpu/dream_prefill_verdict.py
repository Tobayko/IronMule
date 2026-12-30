"""Separate causal localization, paired stability and fidelity to the reference."""

from . import dream_prefill_collect as study
from . import dream_prefill_search as search

audit = search.audit
p = study.p


def mechanism(entries):
    study.need(set(entries) == set(audit.w.panels(True)), "incomplete ablation")
    joint = [v for k, v in entries.items() if k[2] == "joint"]
    totals = audit.combine(joint)
    first_ok = all(
        not r["first"] or (r["first"][1] == "down" and r["first"][0] < len(r["scores"]))
        for r in joint
    )
    exact = (
        first_ok and all(row["scores"] for row in joint) and not totals["errors"]["8"]
    )
    serial = all(r["stable"] for k, r in entries.items() if k[2] == "serial")
    disabled = all(r["stable"] for k, r in entries.items() if k[3] == 0)
    standard = [r for k, r in entries.items() if k[1:] == ("copy2", "joint", 7)]
    predicted = all(any(r["cache"]) and all(r["endpoints"][2:]) for r in standard)
    informative = all(audit.combine([r])["predicted"] > 0 for r in standard)
    return {
        "all_mask_counts": totals,
        "serial_invariant": serial,
        "fallback_invariant": disabled,
        "first_is_down_or_equal": first_ok,
        "rank_rule_no_errors": exact,
        "both_copy_seeds_informative": informative,
        "cache_and_decode_prediction": predicted,
        "copy_mechanism_supported": serial
        and disabled
        and exact
        and predicted
        and informative,
    }


def preservation(raw, entries):
    """Stable within one mask can still mean different from production arithmetic."""
    reviews = []
    for key, test in entries.items():
        s, w, mode, mask = key
        if mode != "joint":
            continue

        def diffs(ref, key=key):
            base = raw[key[0], key[1], ref, 7]["ends"][0]
            current = raw[key]["ends"][0]
            return {
                "final_prompt": base["first"][1] != current["first"][1],
                "decode_first": [
                    a != b
                    for a, b in zip(
                        base["first"][2:], current["first"][2:], strict=True
                    )
                ],
                "decode_second": [
                    a != b
                    for a, b in zip(base["second"], current["second"], strict=True)
                ],
            }

        reviews.append(
            {
                "key": [s, w, mask],
                "stable": test["stable"],
                "versus_stock": diffs("joint"),
                "versus_serial": diffs("serial"),
            }
        )
    return reviews


def learn(report):
    checks = report["mechanism"]
    book = report["book"]
    transfer = book["count_model"]
    assessments = transfer["checks"]
    visible = all(t["sensitivity_tested"] for t in assessments)
    failed = any(t["error_range"] and t["error_range"][1] > 0 for t in assessments)
    # No optimizer can be promoted on this two-seed retrospective exercise.
    if not checks["serial_invariant"] or not checks["fallback_invariant"]:
        action = "isolate_residual_with_first_cache_write"
    elif not checks["copy_mechanism_supported"]:
        action = "audit_first_unexplained_position"
    elif not visible or failed or not transfer["unique"]:
        action = "seek_discriminating_counts_without_reusing_panels"
    else:
        action = "cross_check_fresh_pairs_and_distinct_arithmetic"
    return {
        "mechanism_supported_within_excerpt": checks["copy_mechanism_supported"],
        "fit_identified": transfer["unique"],
        "positive_support_everywhere": visible,
        "fit_contradicted_or_ambiguous_on_transfer": failed,
        "followup": {
            "action": action,
            "max_plans": 1,
            "allow_payment": False,
            "execute": False,
        },
        "source_threshold_is_learned": False,
        "adopt_selector": False,
        "independent_devices": 0,
        "scope": "CPU_four_blocks_fixed_continuations_only",
        "timing_eligible": False,
        "quality_measured": False,
        "previous_veto_retained": True,
        "gpu": False,
        "service_change": False,
        **p.plan.DENY,
    }


def review(raw):
    entries = {k: audit.evaluate(k, row) for k, row in raw.items()}
    report = {
        "tests": list(entries.values()),
        "book": search.benchmark(entries),
        "mechanism": mechanism(entries),
        "fidelity": preservation(raw, entries),
    }
    return report, learn(report)
