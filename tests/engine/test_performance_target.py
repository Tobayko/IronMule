"""Vetoes are not timings. Repacking and profile mismatch must remain visible."""

from copy import deepcopy

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_performance_target as target


def source():
    def key(a):
        return sha(encode(a))

    trace = {
        "model": target.qwen.MODEL,
        "clock": "synchronized_native_markers",
        "http_ns": None,
        "approved": False,
        "observations": key("capture"),
        "device": key("host"),
        "scope": key("scope"),
        "pair55": {
            "totals": {
                "wall_ns": 100,
                "uncovered_ns": 20,
                "parallel_families_ns": 10,
                "union_ns": 80,
            },
            "exclusive_ns": {"mmvq": 20, "q4_j8": 50},
        },
    }
    coverage = {
        "active_pairs": 100,
        "sectors": [4096000, 3686400],
        "after_full_conversion": 409600 - 768 * 73728,
        "passes_for_positive_full": 768 * 73728 // 409600 + 1,
    }
    work = {
        "interpretation": "modelled_warp_requests_only",
        "device": False,
        "records": key("charges"),
        "anchors": [p.wire() for p in target.periods.choices()[:2]],
        "coverage": {
            name: coverage.copy()
            for name in ("original", "expanded", "fresh55", "primary55", "heldout")
        },
    }
    screens = {
        "pool": [],
        "header": key("algorithm"),
        "models": {
            str(i): {
                "code": key(i),
                "reasons": ["short_lead_pair"],
                "probe_only": False,
                "grant": False,
                "device": False,
            }
            for i in range(8)
        },
    }
    return trace, work, screens


def score(fields, **kw):
    cpu = target.plan.Resources(100, 50, 0, 0)
    return target.profile(
        *fields,
        **{
            "cost": cpu,
            "allowance": cpu,
            "remaining": 1,
            "exploration_left": 1,
            "at_ns": 1,
            **kw,
        },
    )


def test_unmeasured_veto_has_no_latency_and_zero_budget_does_not_repeat():
    fields = source()
    chosen = score(fields)
    gate = chosen["exhaustion"]
    assert gate["state"] == "search_exhausted" and not gate["hardware_maximum"]
    assert len(gate["untimed"]) == 8 and gate["observed_savings"] == [None] * 8
    assert chosen["conditional_proportional_scenario"] == pytest.approx(0.05)
    assert chosen["expected_http_gain"] is None and not chosen["timing_claim"]
    assert chosen["prepack_required"] and not chosen["one_shot_supported"]
    assert chosen["recommendation"] == "check_constant_pair_offsets"
    assert (
        chosen["proposal"]["next"] == chosen["program"] and len(chosen["formats"]) == 2
    )
    for change in (
        {"remaining": 0},
        {"exploration_left": 0},
        {"allowance": target.plan.Resources(99, 50, 0, 0)},
    ):
        paused = score(fields, **change)
        assert not paused["formats"] and paused["recommendation"] == "pause"
    other = deepcopy(fields)
    other[0]["pair55"]["exclusive_ns"] = {"q4_j8": 30, "mmvq": 40}
    assert score(other)["recommendation"] == "pause"


def test_repeated_source_overlap_and_false_conversion_fail_closed():
    for fault in (
        "duplicate",
        "price",
        "coverage",
        "other_model",
        "missing_trial",
        "winner",
    ):
        trace, costs, veto = source()
        if fault == "duplicate":
            veto["models"]["6"]["code"] = veto["models"]["5"]["code"]
        if fault == "price":
            costs["coverage"]["fresh55"]["after_full_conversion"] = 1
        if fault == "coverage":
            trace["pair55"]["totals"]["uncovered_ns"] -= 1
        if fault == "other_model":
            trace["model"] = "c" * 64
        if fault == "missing_trial":
            del veto["models"]["7"]
        if fault == "winner":
            veto["pool"] = ["1"]
        with pytest.raises(ValueError):
            score((trace, costs, veto))
