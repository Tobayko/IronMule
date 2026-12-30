"""Evaluate the frozen selector on two probes, then look for reference failures."""

from collections import Counter

from . import dream_sequence_audit as audit
from .dream_match import need

panel = audit.panel


def comparison(rows):
    need(len(rows) == 4, "incomplete panel")
    return {
        "pairs": len(rows),
        "slot_exact": sum(r["slot_exact"] for r in rows),
        "segment_exact": sum(r["exact_segment"] for r in rows),
        "invariant": sum(all(r["peer_exact"]) for r in rows),
        "splits": [sum(r["splits"][b] for r in rows) for b in range(3)],
        "forecast": dict(
            Counter(
                "upstream"
                if not d["comparable"]
                else "miss"
                if not d["passed"]
                else "changed"
                if d["changed"]
                else "equal"
                for r in rows
                for d in r["forecast"]
            )
        ),
        "refs": {
            k: {
                field: sum(all(z[field] for z in r["refs"][k]) for r in rows)
                for field in ("prefill", "decode", "endpoints", "argmax")
            }
            for k in ("segment", "joint", "serial")
        },
    }


def mask_score(rows):
    """Only slot-invariant pairs exact in both placements enter the diagnostic oracle."""
    need(
        len(rows) == 2
        and len({tuple(r["key"][:-1]) for r in rows}) == 1
        and [r["key"][-1] for r in rows] == [0, 1],
        "order controls",
    )
    if not all(r["exact_segment"] and r["slot_exact"] for r in rows):
        return None
    need(rows[0]["splits"] == rows[1]["splits"], "unreproducible split cost")
    return sum(rows[0]["splits"])


def score(cost, query):
    need(set(cost) == set(panel.ARMS) and query in panel.ARMS[1:], "budgeted arms")
    active = [v for v in cost.values() if v is not None]
    best = [a for a in panel.ARMS if active and cost[a] == min(active)]

    def hit(b):
        return 1 if "joint" in best else (2 if b in best else None)

    return {
        "cost": cost,
        "best": best,
        "first": {
            "dream": hit(query),
            "grid": hit("split"),
            "coordinate": hit("minimum"),
        },
        "random_hits": sum(hit(b) is not None for b in panel.ARMS[1:]),
    }


def evaluate(data, forecast):
    fixed = forecast["query"]
    need(forecast["anchor"] == "joint" and fixed in panel.ARMS[1:], "changed proposal")
    panels = []
    tests = []
    for mode in panel.SIZES:
        arms = (
            [panel.SERIAL]
            + ([panel.CHUNK] if mode == "mixed" else [])
            + list(panel.ARMS)
        )
        for arm in arms:
            for rep in range(2):
                result = comparison(
                    [data[mode, i, j, arm, rep] for i, j in audit.PAIRS]
                )
                panels.append({"key": [mode, arm, rep], **result})
        for i, j in audit.PAIRS:
            costs = {
                arm: mask_score([data[mode, i, j, arm, r] for r in range(2)])
                for arm in panel.ARMS
            }
            tests.append({"case": [mode, i, j], **score(costs, fixed)})
    methods = {
        k: sum(r["first"][k] is not None for r in tests)
        for k in ("dream", "grid", "coordinate")
    }
    trials = {
        "tested": len(tests),
        "anchor_and_one": methods,
        "no_solution": sum(not r["best"] for r in tests),
        "random_hits": sum(r["random_hits"] for r in tests),
        "random_orders": 3 * len(tests),
        "time_matched": False,
        "gpu": False,
        "objective": "match_segment_minimize_splits",
    }
    return {"panels": panels, "tests": tests, "search": trials}


def review(report):
    controls = report["panels"]
    need(len(controls) == 22, "missing groups")

    def groups(arm):
        cells = [c for c in controls if c["key"][1] == arm]
        need(
            [v["key"] for v in cells]
            == [[mode, arm, rep] for mode in panel.SIZES for rep in (0, 1)],
            "missing placement",
        )
        return cells

    checks = {}
    for arm in panel.ARMS:
        cells = groups(arm)
        checks[arm] = {
            "reproduces_segment": all(c["segment_exact"] == 4 for c in cells),
            "order_invariant": all(c["slot_exact"] == 4 for c in cells),
            "companion_invariant": all(c["invariant"] == 4 for c in cells),
            "dispatch_prediction": all(
                sum(c["forecast"].get(k, 0) for k in ("changed", "equal")) == 8
                for c in cells
            ),
            **{
                k + "_endpoints": all(c["refs"][k]["endpoints"] == 4 for c in cells)
                for k in ("serial", "joint")
            },
        }
    copy = [
        (sum(a["splits"]), sum(b["splits"]))
        for a, b in zip(groups("adaptive"), groups("split"), strict=True)
        if a["key"][0] == "copy"
    ]
    narrower = all(a < b for a, b in copy)
    facts = checks["adaptive"]
    if not facts["dispatch_prediction"]:
        probe = "localize_unmatched_projection_inputs"
    elif (
        not facts["reproduces_segment"]
        or not facts["order_invariant"]
        or not facts["companion_invariant"]
    ):
        probe = "trace_first_changed_serial_layer"
    elif not facts["serial_endpoints"]:
        probe = "isolate_prompt_partition_effect"
    elif not facts["joint_endpoints"]:
        probe = "separate_joint_arithmetic_from_quality"
    else:
        probe = "check_fresh_full_model_quality"
    return {
        "checks": checks,
        "fewer_splits_on_copy": narrower,
        "all_recorded_references_match": all(facts.values()),
        "followup": {
            "action": probe,
            "fresh_only": True,
            "max_plans": 1,
            "allow_payment": False,
            "execute": False,
        },
        "cost_is_split_count": True,
        "cpu_excerpt_only": True,
        "selectors_adopted": False,
        "quality_measured": False,
        "timing_eligible": False,
        "service_change": False,
        "gpu": False,
        **panel.p.plan.DENY,
    }
