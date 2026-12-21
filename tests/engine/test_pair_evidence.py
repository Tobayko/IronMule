"""CPU replay of the bounded first-call long-prefill rendezvous."""

import copy

import pytest
from test_arrival_policy import attach
from test_paired_watch import _generation, archive  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as cuda_trial  # noqa: F401
from test_wave_policy import readings
from test_wide_lead_evidence import (
    _states,
    native_trial,  # noqa: F401
)

from ironmule import arrival_policy, layout_policy, mixed_policy, wave_policy
from lab.portable_gpu import paired_watch, wave_watch

RUNTIME = {"arrival_policy": arrival_policy.DRAIN, "stream_dispatch": arrival_policy.NATIVE_FIRST,
           "mixed_cuda": layout_policy.SHORT_CUDA, "mixed_lead": mixed_policy.SPLIT,
           "mixed_policy": mixed_policy.VERSION, "wave_policy": wave_policy.VERSION,
           "prefill_rendezvous": wave_watch.PAIR_RENDEZVOUS}


def _readings(arm):
    history = []
    compact = arm["before"]["argmax_on_device"]
    for index, state in enumerate(_states(arm)):
        row = dict(state["arrivals"]["events"][-1], scan_us=None, drain_us=None, drained=0, drain_gaps_us=[])
        # A controlled singleton plus one streamed join exercises the retry.
        if compact and index in (1, 2):
            row.update(depth=1, streamed=1, first_us=125)
            if "dispatch" in row:
                row["dispatch"] = dict(row["dispatch"], consumers=1)
        history.append(row)
        state["arrivals"].update(version=arrival_policy.DRAIN, events=copy.deepcopy(history[-16:]),
                                 drain_checks=0, drained=0)
        if compact:
            state["prefill"].update(pair_checks=1 + min(index, 2), pair_waits=1 + int(index >= 1),
                                    pair_caught=int(index >= 1), pair_max_us=2000 if index else 0)
    arm["after"] = copy.deepcopy(_states(arm)[-1])


@pytest.fixture
def g1(archive):  # noqa: F811
    data = _generation(archive, champion=False)
    data["scope"]["runtime"].update(RUNTIME)
    for period in data["rounds"]:
        for arm in period["arms"]:
            readings(arm)
            attach(arm)
            _readings(arm)
            prior_rows = arm["result"]["copy_waves"][-1]["worker"]["prefill"]["rows"]
            for wave in arm["result"]["quality_waves"]:
                for request in wave["requests"]:
                    request.update(prompt_tokens=26, total_tokens=26 + request["completion_tokens"])
                if arm["name"] == "B":
                    prior_rows += 26 * wave["width"]
                    wave["worker"]["prefill"]["rows"] = prior_rows
            arm["after"] = copy.deepcopy(_states(arm)[-1])
    return data


def test_g1_rendezvous_can_count_an_expired_warmup_and_an_immediate_join(g1):
    verdict = paired_watch.judge(g1)
    assert verdict["passed"], verdict["reasons"]


def test_frozen_g1_controls_supply_the_same_rendezvous_fields(native_trial):  # noqa: F811
    for target in (native_trial["scope"], native_trial["champion"]):
        target["runtime"]["prefill_rendezvous"] = wave_watch.PAIR_RENDEZVOUS
    for period in native_trial["rounds"]:
        for arm in period["arms"]:
            _readings(arm)
    verdict = paired_watch.judge(native_trial)
    assert verdict["passed"], verdict["reasons"]
    warm = native_trial["rounds"][0]["arms"][0]["before"]
    del warm["prefill"]["pair_checks"]
    assert paired_watch.judge(native_trial)["reasons"] == ["missing or invalid prefill rendezvous counters"]


@pytest.mark.parametrize("field,value", [
    ("pair_checks", None), ("pair_waits", False), ("pair_waits", 2), ("pair_max_us", 2001),
])
def test_warm_snapshot_rejects_bad_rendezvous_fields(g1, field, value):
    before = _candidate(g1["rounds"][0])["before"]
    before["prefill"][field] = value
    verdict = paired_watch.judge(g1)
    assert verdict["status"] == "invalid"
    assert verdict["reasons"] == ["missing or invalid prefill rendezvous counters"]


def test_warm_snapshot_accepts_cold_absence_and_only_streamed_catches(g1):
    state = copy.deepcopy(_candidate(g1["rounds"][0])["before"])
    scope = g1["scope"]
    cold = copy.deepcopy(state)
    cold["requests"]["completed"] = 0
    cold["prefill"] = None
    cold["arrivals"].update(groups=0, covered=0, events=[])
    paired_watch.check_worker(cold, scope, "B", 0)
    state["prefill"].update(pair_caught=1, pair_max_us=10)
    with pytest.raises(ValueError, match="FIFO singleton coverage"):
        paired_watch.check_worker(state, scope, "B", 1)
    state["prefill"]["pair_max_us"] = 0
    with pytest.raises(ValueError, match="missing or invalid prefill rendezvous"):
        paired_watch.check_worker(state, scope, "B", 1)


@pytest.mark.parametrize("reason", ["wait", "catch", "decrease", "max", "extra check", "mixed"])
def test_wave_requires_feasible_counter_changes(g1, reason):
    arm = _candidate(g1["rounds"][0])
    states = _states(arm)
    if reason == "wait":
        # A cumulative bound alone wrongly accepts one wait in the first wave.
        states[0]["prefill"].update(pair_waits=0)
        states[1]["prefill"].update(pair_checks=1, pair_waits=1)
    elif reason == "catch":
        states[0]["prefill"].update(pair_waits=1, pair_max_us=10)
        states[1]["prefill"].update(pair_waits=1, pair_max_us=10)
    elif reason == "decrease":
        states[2]["prefill"]["pair_max_us"] = 1999
    elif reason == "max":
        states[1]["prefill"]["pair_max_us"] = 1999
    elif reason == "extra check":
        # Reassign an unused previous singleton to a later full group.
        states[0]["prefill"].update(pair_checks=0, pair_waits=0)
        states[1]["prefill"].update(pair_checks=1, pair_waits=1)
        states[2]["prefill"].update(pair_checks=2, pair_waits=1)
        states[3]["prefill"].update(pair_checks=3, pair_waits=1)
    else:
        # Add an otherwise eligible singleton plus joins on the short panel.
        states[-2]["arrivals"]["events"][-1].update(depth=1, streamed=15, first_us=125)
        states[-1]["arrivals"]["events"][-2].update(depth=1, streamed=15, first_us=125)
        for state in states[-2:]:
            state["prefill"]["pair_checks"] += 1
        arm["after"] = copy.deepcopy(states[-1])
    verdict = paired_watch.judge(g1)
    assert verdict["status"] == "invalid", verdict["reasons"]
    expected = {"extra check": "prefill rendezvous exceeds per-wave FIFO singleton coverage",
                "mixed": "prefill rendezvous used on mixed short wave"}
    assert verdict["reasons"] == [expected.get(reason, "invalid prefill rendezvous change")]


@pytest.mark.parametrize("fault", ["legacy", "unknown", "dispatch", "original"])
def test_unqualified_workers_cannot_report_rendezvous(g1, fault):
    runtime = g1["scope"]["runtime"]
    if fault == "legacy":
        del runtime["prefill_rendezvous"]
    elif fault == "unknown":
        runtime["prefill_rendezvous"] = "unexpected"
    elif fault == "dispatch":
        del runtime["stream_dispatch"]
    else:
        state = g1["rounds"][0]["arms"][0]["before"]
        state["prefill"].update(dict.fromkeys(wave_watch.PAIR_FIELDS, 0))
    expected = ("unbound prefill rendezvous protocol" if fault in ("unknown", "dispatch")
                else "unexpected prefill rendezvous counters")
    assert paired_watch.judge(g1)["reasons"] == [expected]


def test_paid_singleton_wait_disables_the_worker_rendezvous(native_trial):  # noqa: F811
    scope = native_trial["scope"]
    scope["runtime"]["prefill_rendezvous"] = wave_watch.PAIR_RENDEZVOUS
    strategy = dict(scope["strategy"], gather=2, gather_map=[2] + [0] * 7)
    assert not wave_watch.pair_rendezvous_enabled(scope, strategy, compact=True)
    assert wave_watch.pair_rendezvous_enabled(scope, dict(strategy, gather_map=[0, 2] + [0] * 6), compact=True)
    state = {"prefill": dict.fromkeys(wave_watch.PAIR_FIELDS, 0)}
    with pytest.raises(ValueError, match="unexpected prefill rendezvous counters"):
        wave_watch.pair_rendezvous_snapshot(state, False, 0)


def test_regular_rendezvous_rejects_an_unbound_prompt_length(g1):
    arm = _candidate(g1["rounds"][0])
    wave = arm["result"]["copy_waves"][0]
    for request in wave["requests"]:
        request["prompt_tokens"] = 64
    with pytest.raises(ValueError, match="rendezvous used"):
        wave_watch._wave(arm["before"], wave["worker"], wave, {}, copy=True, scope=g1["scope"])
