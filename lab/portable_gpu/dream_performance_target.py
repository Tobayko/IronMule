"""Bridge a measured native hot phase to a bounded offline synthesis menu.

One normalized warp address count is a work proxy. It cannot be substituted
for memory transactions, an execution time or a completed GPU experiment.
"""

from __future__ import annotations

from dataclasses import asdict

from ironmule import expert_block_period as periods
from ironmule import performance_limits as limits
from ironmule import performance_plan as plan
from ironmule._experience_store import encode, sha
from ironmule.resource_roofline import Demand, _key, _nat

from . import dream_performance_qwen as qwen

SCHEMA = "ironmule.mechanism-selection/1"
BASIS = "per_instruction_32B_regions"
NEGATIVE = {
    "permission": False,
    "service": False,
    "g2": False,
    "grant": False,
    "device_performance": None,
}


def _check(rule):
    if not rule:
        raise ValueError("unverified optimization target")


def exposure(panel, source):
    t = panel["totals"]
    rows = tuple(sorted(panel["exclusive_ns"].items()))
    _check(
        _nat(t["wall_ns"], 1)
        and _nat(t["uncovered_ns"])
        and _nat(t["parallel_families_ns"])
        and t["union_ns"] + t["uncovered_ns"] == t["wall_ns"]
        and sum(v for _, v in rows) + t["parallel_families_ns"] == t["union_ns"]
    )
    return plan.Exposure(t["wall_ns"], rows, source)


def _screened(context, prior):
    _check(not prior["pool"] and prior["header"] == context.algorithm)
    tested = prior["models"]
    _check(len(tested) == 8 and set(tested) == set("01234567"))
    failed = []
    for i, k in enumerate(sorted(tested), 1):
        m = tested[k]
        _check(
            m["reasons"]
            and m["probe_only"] is False
            and m["grant"] is False
            and m["device"] is False
        )
        failed.append(
            limits.Screened(context, m["code"], sha(encode(m)), i, "structural_veto")
        )
    return tuple(failed)


def _cost(context, target, count, scope):
    return Demand(
        context.scope, target, "proxy", BASIS, count, None, None, None, None, scope
    )


def profile(
    trace, estimates, prior, *, cost, allowance, remaining, exploration_left, at_ns
):
    """Select a finite panel to investigate on CPU. No implementation permission."""
    _check(
        trace["model"] == qwen.MODEL
        and trace["clock"] == "synchronized_native_markers"
        and trace["http_ns"] is None
        and trace["approved"] is False
        and estimates["interpretation"] == "modelled_warp_requests_only"
        and estimates["device"] is False
        and _key(estimates["records"])
        and _key(trace["observations"])
    )
    panel = trace["pair55"]
    clock = exposure(panel, trace["observations"])
    # The phase and workload are fixed by the requested prefill target.
    # Do not replace them with a faster looking, unrelated case after scoring.
    leader = min(clock.times, key=lambda s: (-clock.times[s], s))
    layouts = periods.choices()[:2]
    _check(encode(estimates["anchors"]) == encode([p.wire() for p in layouts]))
    spec = sha(
        encode(
            [
                trace["model"],
                trace["scope"],
                trace["observations"],
                estimates["records"],
                "pair55",
            ]
        )
    )
    context = limits.Context(
        trace["device"], spec, prior["header"], sha(encode([SCHEMA, BASIS]))
    )
    screened = _screened(context, prior)
    gate = limits.classify(
        context,
        proposed=tuple(v.candidate for v in screened),
        contrasts=screened,
        now_ns=at_ns,
        max_age_ns=1,
    )
    _check(
        gate["exhausted"]
        and gate["consider_new_algorithm"]
        and not gate["hardware_maximum"]
    )
    coverage = estimates["coverage"]
    prices = {}
    for name in ("primary55", "fresh55", "original", "expanded", "heldout"):
        record = coverage[name]
        old, new = record["sectors"]
        active = record["active_pairs"]
        _check(
            all(_nat(x, 1) for x in (old, new, active))
            and new < old
            and old - new == active * 4096
        )
        conversion = periods.payback(0)["conversion"] * 768
        _check(
            old - new - conversion == record["after_full_conversion"]
            and record["passes_for_positive_full"] == conversion // (old - new) + 1
        )
        prices[name] = {
            "proxy_delta": new - old,
            "without_conversion": (old - new) / old,
            "with_full_conversion": (old - new - conversion) / old,
            "passes_for_positive": record["passes_for_positive_full"],
        }
    nominal = coverage["primary55"]
    active = nominal["active_pairs"]
    before, after = nominal["sectors"]
    one_pass = (
        prices["primary55"]["with_full_conversion"] > 0
        and prices["fresh55"]["with_full_conversion"] > 0
    )
    units = tuple(a.wire() for a in layouts)
    # Both placements are a single family intervention including controls.
    source = sha(
        encode(
            [SCHEMA, context.algorithm, units, "permutation_inside_two_adjacent_blocks"]
        )
    )
    family = "q4_j8"
    contract = plan.WorkChange(
        _cost(context, context.algorithm, before, active),
        _cost(context, source, after, active),
    )
    alternatives = [plan.Arm(source, family, "algorithm", cost, work=contract)]
    # No counter observation on this system can be obtained from an offline
    # compiler. The cost of the missing GPU experiment is explicitly unknown.
    for name in sorted(clock.times):
        probe = sha(
            encode([SCHEMA, context.algorithm, name, "measure_physical_counters"])
        )
        alternatives.append(
            plan.Arm(probe, name, "measure", plan.Resources(0, 1, 1, None))
        )
    history = tuple(
        plan.Record(context, v.candidate, v.source, "layout", family, False, None, None)
        for v in screened
    )
    ranked = plan.prioritize(
        context,
        clock,
        tuple(alternatives),
        history,
        allowance,
        remaining=remaining,
        plateau=True,
        exploration_left=exploration_left,
    )
    _check(ranked["next"] in (source, None))
    allowed = leader == family and ranked["next"] == source
    return {
        "schema": SCHEMA,
        "leader": leader,
        "phase": "prefill",
        "exposure": asdict(clock),
        "exhaustion": gate,
        "proposal": ranked,
        "work_proxy": BASIS,
        "program": source,
        "recommendation": "check_constant_pair_offsets" if allowed else "pause",
        "formats": list(units) if allowed else [],
        "pressure": prices,
        "one_shot_supported": one_pass,
        "prepack_required": not one_pass,
        "phase_elimination_scenario": clock.times[leader] / clock.wall,
        "conditional_proportional_scenario": clock.times[family]
        / clock.wall
        * prices["primary55"]["without_conversion"],
        "expected_http_gain": None,
        "timing_claim": False,
        "hardware_maximum": False,
        **NEGATIVE,
    }
