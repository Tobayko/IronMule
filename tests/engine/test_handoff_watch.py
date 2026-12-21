"""Synthetic, sealed HTTP snapshots. No fixture authorizes a serving image."""
from copy import deepcopy

import pytest
from test_early_watch import trial as early_trial  # noqa: F401
from test_load_watch import load_trial  # noqa: F401
from test_odd_evidence import parity_trial  # noqa: F401
from test_paired_watch import archive  # noqa: F401
from test_partial_watch import _wide
from test_partial_watch import trial as partial_trial  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as cuda_trial  # noqa: F401
from test_wide_lead_evidence import _states, native_trial  # noqa: F401

from ironmule import arrival_policy
from lab.portable_gpu import handoff_watch as watch


def _scope(trial):
    for name in ("scope", "champion"):
        trial[name]["runtime"].update(cold_handoff=arrival_policy.HANDOFF, width8="exact-eight-v1",
                                      width_search="two-countermap-v1")


def _stamp(arm, wide):
    events = []
    for state in _states(arm):
        prefill = state["prefill"]
        prefill.update(dict.fromkeys(watch._TOTALS, 0), moe_handoff_events=[])
    for wave, event in zip(arm["result"]["quality_waves"], [wide, {
            "initial": [26, 55], "early": [26], "arrived": [], "slots": [26, 55], "joint": 2}], strict=True):
        if event is not None:
            events.append(event)
        prefill = wave["worker"]["prefill"]
        prefill.update(moe_handoff_events=deepcopy(events), moe_handoff_checks=len(events),
                       moe_handoff_initial=sum(len(e["initial"]) for e in events),
                       moe_handoff_early=sum(len(e["early"]) for e in events),
                       moe_handoff_arrived=sum(len(e["arrived"]) for e in events),
                       moe_handoff_joint=sum(e["joint"] for e in events))
    arm["after"] = deepcopy(_states(arm)[-1])


@pytest.fixture
def trial(early_trial):  # noqa: F811
    _scope(early_trial)
    for period in early_trial["rounds"]:
        _stamp(_candidate(period), {"initial": [26, 55], "early": [26], "arrived": [26] * 13 + [55],
                                    "slots": [26] * 14 + [55, 55], "joint": 16})
    return early_trial


def test_catch_only_in_timed_mixed_waves(trial):
    assert watch.verify(trial) == [1, 1]
    _stamp(_candidate(trial["rounds"][0]), None)
    assert watch.verify(trial) == [0, 1]
    _stamp(_candidate(trial["rounds"][1]), None)
    assert watch.verify(trial) == [0, 0]


def test_short_pair_released_before_later_arrivals(trial):
    arm = _candidate(trial["rounds"][0])
    # Prefix of 10 includes the complete first stream packet. Native
    # pair then the six late streams. This is a different grouping.
    _stamp(arm, {"initial": [26] * 9 + [55], "early": [26, 26], "arrived": [26] * 5 + [55],
                 "slots": [26] * 14 + [55, 55], "joint": 16})
    for state in [*_states(arm)[-2:], arm["after"]]:
        state["prefill"]["rows"] += 52
        state["prefill"]["calls"] += 1
        state["prefill"]["prompts"] += 2
    assert watch.verify(trial) == [1, 1]


def test_credit_excludes_a_valid_miss(trial):
    # The second poll received nothing. The later unobserved suffix
    # could contain exactly the measured seven rectangles.
    arm = _candidate(trial["rounds"][1])
    _stamp(arm, {"initial": [26, 55], "early": [26], "arrived": [], "slots": [26, 55], "joint": 2})
    for state in [*_states(arm)[-2:], arm["after"]]:
        state["prefill"]["rows"] -= 110
        state["prefill"]["calls"] -= 1
        state["prefill"]["prompts"] -= 2
    assert watch.verify(trial) == [1, 0]


def test_legacy_and_parent_replay(early_trial):  # noqa: F811
    assert watch.verify(early_trial) == []
    _scope(early_trial)
    plan = early_trial["scope"].pop("strategy")
    assert watch.verify(early_trial) == []
    early_trial["scope"]["strategy"] = dict(plan, burst=0)
    assert watch.verify(early_trial) == []
    early_trial["rounds"][0]["arms"][1]["before"]["prefill"]["moe_handoff_checks"] = 0
    with pytest.raises(ValueError):
        watch.verify(early_trial)


@pytest.mark.parametrize("fault", [
    "early_not_shortest", "wrong_rows", "non_contiguous", "impossible_length", "no_handoff",
    "full_initial", "equal_initial", "eligible_pair_ignored", "non_integer", "partial_packet",
    "invented_arrival", "reordered", "late_joint", "no_decode", "mixed_with_cached", "wrong_pair_count",
    "cross_command", "wrong_prompt", "extra", "too_many", "wrong_shape", "bool", "missing", "unknown",
    "warmup", "copy", "history", "after", "no_champion", "no_plan", "not_assigned", "wrong_order",
    "unknown_version", "control", "mid_control", "compact_off", "fallback", "too_huge", "missing_order",
    "compact", "completion", "cancelled",
])
def test_forged_evidence_never_earns_a_catch(trial, fault):
    arm, other, _ = trial["rounds"][1]["arms"]
    wave = arm["result"]["quality_waves"][0]
    state = wave["worker"]
    pf = state["prefill"]
    event = deepcopy(pf["moe_handoff_events"][0])
    if fault == "early_not_shortest":
        event["early"] = [55]
    elif fault == "wrong_rows":
        pf["rows"] -= 2
    elif fault == "non_contiguous":
        event["slots"].reverse()
    elif fault == "impossible_length":
        event["arrived"][0] = 28
        event["arrived"].sort()
        event["slots"][13] = 28
    elif fault == "no_handoff":
        event.update(joint=0, slots=[])
    elif fault == "full_initial":
        event.update(initial=event["slots"], early=[26, 26], arrived=[])
    elif fault == "equal_initial":
        event.update(initial=[26, 26], arrived=[26] * 12 + [55, 55])
    elif fault == "eligible_pair_ignored":
        event.update(initial=[26] * 9 + [55], arrived=[26] * 5 + [55])
    elif fault == "non_integer":
        event["initial"][0] = 26.
    elif fault == "partial_packet":
        event.update(initial=[26] * 3 + [55], early=[26, 26], arrived=[26] * 11 + [55])
    elif fault == "invented_arrival":
        event["arrived"].append(55)
    elif fault == "reordered":
        event["arrived"].reverse()
    elif fault == "late_joint":
        event.update(joint=15)
    elif fault == "no_decode":
        request = wave["requests"][0]
        request.update(completion_tokens=1, total_tokens=request["prompt_tokens"] + 1)
    elif fault == "mixed_with_cached":
        wave["requests"][0]["reused"] = 1
    elif fault == "wrong_pair_count":
        pf["calls"] -= 1
        pf["prompts"] -= 2
        pf["rows"] -= 52
    elif fault == "cross_command":
        for row in _wide(arm):
            row["streamed"] -= 1
    elif fault == "wrong_prompt":
        wave["requests"][0]["prompt_sha256"] = "0" * 64
    elif fault == "extra":
        event["unassigned"] = True
    elif fault == "too_many":
        pf["moe_handoff_events"] *= 65
    elif fault == "wrong_shape":
        event["slots"] = tuple(event["slots"])
    elif fault == "bool":
        pf["moe_handoff_early"] = True
    elif fault == "missing":
        del pf["moe_handoff_arrived"]
    elif fault == "unknown":
        pf["moe_handoff_unsafe"] = 1
    elif fault == "warmup":
        arm["before"]["prefill"]["moe_handoff_joint"] = 2
    elif fault == "copy":
        arm["result"]["copy_waves"][0]["worker"]["prefill"].update(pf)
    elif fault == "history":
        arm["result"]["quality_waves"][-1]["worker"]["prefill"]["moe_handoff_events"][0]["joint"] -= 1
    elif fault == "after":
        arm["after"]["prefill"]["moe_handoff_checks"] = 0
    elif fault == "no_champion":
        trial["champion"] = None
    elif fault == "no_plan":
        del trial["scope"]["strategy"]
    elif fault == "not_assigned":
        trial["scope"]["strategy"]["bins"] = 1
    elif fault == "wrong_order":
        trial["rounds"].reverse()
    elif fault == "unknown_version":
        trial["scope"]["runtime"]["cold_handoff"] = "legacy"
    elif fault == "control":
        other["before"]["prefill"]["moe_handoff_joint"] = 0
    elif fault == "mid_control":
        other["result"]["copy_waves"][2]["worker"]["prefill"]["moe_handoff_events"] = []
    elif fault == "compact":
        state["compact"] -= 1
    elif fault == "completion":
        state["requests"]["completed"] += 1
    elif fault == "cancelled":
        state["requests"]["cancelled"] = 1
    elif fault == "compact_off":
        state["argmax_on_device"] = False
    elif fault == "fallback":
        state["fallback"] += 1
    elif fault == "too_huge":
        pf["moe_handoff_checks"] = 2**63
    elif fault == "missing_order":
        trial["rounds"].pop()
    else:
        raise AssertionError(fault)
    if fault in {"early_not_shortest", "non_contiguous", "impossible_length", "no_handoff",
                 "full_initial", "equal_initial", "eligible_pair_ignored", "non_integer", "partial_packet",
                 "invented_arrival", "reordered", "late_joint", "extra", "wrong_shape"}:
        _stamp(arm, event)
    with pytest.raises(ValueError):
        watch.verify(trial)
