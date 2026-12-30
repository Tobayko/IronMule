"""Score causal controls, calibration and query budgets without promoting a CPU trial."""

from fractions import Fraction

from . import dream_router_audit as audit
from .dream_match import need

panel = audit.panel


def evaluate(rows, forecast):
    need(
        len(rows) == 4
        and all(len(r) == 4 and all(type(t) is bool for t in r) for r in rows),
        "incomplete factorial",
    )
    query = panel.ARMS.index(forecast["query"])
    need(query > 0, "duplicate anchor")
    probabilities = [Fraction(forecast["scores"][arm]) for arm in panel.ARMS]
    constant = Fraction(forecast["constant"])
    need(all(0 <= v <= 1 for v in [constant, *probabilities]), "bad probability")
    rescue = [sum(not row[0] and row[i] for row in rows) for i in range(4)]

    def loss(ps):
        return str(
            sum((int(t) - p) ** 2 for row in rows for t, p in zip(row, ps, strict=True))
            / 16
        )

    return {
        "exact": [sum(row[i] for row in rows) for i in range(4)],
        "rescue": rescue,
        "harm": [sum(row[0] and not row[i] for row in rows) for i in range(4)],
        "unsolved": sum(not any(row) for row in rows),
        "from_single": [sum(not row[i] and row[3] for row in rows) for i in (1, 2)],
        "single_harmed": [sum(row[i] and not row[3] for row in rows) for i in (1, 2)],
        "both_required": sum(row[3] and not any(row[:3]) for row in rows),
        "search": {
            "dream": rescue[query],
            "grid": rescue[3],
            "coordinate": rescue[1],
            "random_hits": sum(rescue[1:]),
            "random_trials": 12,
        },
        "brier": {
            "dream": loss(probabilities),
            "constant": loss([constant] * 4),
            "half": loss([Fraction(1, 2)] * 4),
        },
    }


def summarize(results, forecast):
    need(
        all(
            tuple(x["arm"] for x in r["results"]) == panel.ARMS
            and len(r["toggles"]) == 2
            and all(len(pair) == 2 for pair in r["toggles"])
            for r in results
        ),
        "unknown intervention",
    )
    stats = evaluate([[x["exact"] for x in r["results"]] for r in results], forecast)
    for endpoint in ("segmented", "full", "joint"):
        stats[endpoint] = [
            sum(r["results"][i][endpoint]["same"] for r in results) for i in range(4)
        ]
        stats[endpoint + "_argmax_changes"] = [
            sum(
                not all(all(v) for v in r["results"][i][endpoint]["argmax"])
                for r in results
            )
            for i in range(4)
        ]
    stats["toggles"] = []
    for arm in range(2):
        group = [x for r in results for x in r["toggles"][arm]]
        stats["toggles"].append(
            {
                "prefix_drift": sum(not x["prefix"] for x in group),
                "tail_drift": sum(
                    not (x["continuation"] and x["decode"]) for x in group
                ),
                "shared_drift": sum(not x["shared"] for x in group),
                **{
                    k: sum(r[k] for r in group)
                    for k in ("scores", "ids", "weights", "output", "argmax")
                },
                "final_norm": sum(x["norm"] for x in group),
            }
        )
    return stats


def report(cases, partners, forecast):
    need(
        [tuple(c["key"]) for c in cases] == list(panel.KEYS)
        and all(len(c["slots"]) == 2 for c in cases),
        "incomplete pair panel",
    )
    stable = all(c["stable"] and c["slots"][0] == c["slots"][1] for c in cases)
    tables = {}
    for mode in panel.SIZES:
        group = [c for c in cases if c["key"][0] == mode]
        tables[mode] = [
            summarize([c["slots"][slot] for c in group], forecast) for slot in (0, 1)
        ]
    return {
        "stable": stable,
        "partners": partners,
        "tables": tables,
        "search_budget": 2,
        "forecast": forecast,
        "timing": False,
        "holdout": "equal",
        "rank_chosen_on_holdout": False,
    }


def decide(report):
    need(
        set(report["tables"]) == set(panel.SIZES)
        and all(len(t) == 2 for t in report["tables"].values()),
        "missing wave or slot",
    )
    group = [b for waves in report["tables"].values() for b in waves]
    stable = report["stable"] and all(a == b for a, b in report["tables"].values())
    independent = not any(
        k[3] in ("serial", "chunk", panel.ARMS[3]) for k in report["partners"]
    )
    isolated = all(
        not (t["prefix_drift"] or t["tail_drift"] or t["shared_drift"])
        for b in group
        for t in b["toggles"]
    )
    changed = all(t["scores"] > 0 for b in group for t in b["toggles"])
    restored = all(b["exact"][3] == 4 and min(b["from_single"]) > 0 for b in group)
    valid = stable and independent and isolated
    supported = valid and restored and changed
    calibrated = valid and all(
        Fraction(b["brier"]["dream"])
        < min(Fraction(b["brier"][k]) for k in ("half", "constant"))
        for b in group
    )
    mixed = report["tables"]["mixed"]
    full = all(b["full"][3] == 4 for b in mixed)
    if not valid:
        action = "isolate_failed_control"
    elif not supported:
        action = "locate_residual_or_null_effect"
    elif not full:
        action = "isolate_full_prompt_segmentation"
    else:
        action = "separate_crop_from_full_layer"
    return {
        "controls_passed": valid,
        "slot_stable": stable,
        "companion_invariant": independent,
        "router_isolated": isolated,
        "score_change_observed": changed,
        "factorial_supported": supported,
        "risk_test_passed": calibrated,
        "mixed_full_endpoints": full,
        "position_rule_retired": True,
        "generalization_proven": False,
        "full_model_transfer": False,
        "next": {
            "target": action,
            "max_plans": 1,
            "fresh_only": True,
            "allow_payment": False,
            "execute": False,
        },
        "service_change": False,
        "quality_measured": False,
        "gpu": False,
        "timing_eligible": False,
        **audit.study.p.plan.DENY,
    }
