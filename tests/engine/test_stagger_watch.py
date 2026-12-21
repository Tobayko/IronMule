"""CPU replay of the observed split and independent cohort dispatch evidence."""

import copy

import pytest
from test_load_watch import load_trial  # noqa: F401
from test_odd_evidence import (
    _fifo,
    _snapshot,
    parity_trial,  # noqa: F401
)
from test_paired_watch import archive  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as cuda_trial  # noqa: F401
from test_wide_lead_evidence import (
    _states,
    native_trial,  # noqa: F401
)

from lab.portable_gpu import paired_watch, wave_watch


def _activate(data):
    for scope in (data["scope"], data["champion"]):
        scope["runtime"].update(load_advice={"source": "a" * 64, "loads": {}},
                                stagger_dispatch="observed-split-v1", stagger_prefix=7)
    # The inherited replay fixture isolates the watcher from separate direct
    # sample, CUDA and DLL validators. Only the nomination must prove activity.
    data["confirmation"]["mixed"]["stagger"] = {
        "split": 7, "first_ms": list(range(1, 17)), "elapsed": 20, "digest": "1" * 64,
        "short_calls": 429, "pairs": 5, "moves": 1,
    }


@pytest.fixture
def trial(load_trial):  # noqa: F811
    data = load_trial
    _activate(data)
    plan = data["scope"]["strategy"]
    del plan["bins"]
    plan["cohort"] = 7
    sample = data["confirmation"]["mixed"]
    del sample["bin_moves"], sample["stagger"]["moves"]
    sample.update(deferrals=[0, 0])
    sample["stagger"].update(short_calls=390, pairs=6, deferred=1)
    for period in data["rounds"]:
        arm = _candidate(period)
        states = _states(arm)
        for state in states:
            state["strategy"] = plan
            del state["prefill"]["moe_bin_moves"]
            state["prefill"]["moe_cohort_deferrals"] = 0
        for i, state in enumerate(states[-2:]):
            row = state["arrivals"]["events"][-1 - i]
            row.update(depth=7, streamed=9)
            row["dispatch"]["consumers"] = 7
            state["prefill"]["moe_cohort_deferrals"] = 1
        arm["after"] = copy.deepcopy(states[-1])
    return data


@pytest.mark.parametrize("deferred", [0, 1])
def test_observed_probe_requires_activity_but_http_may_miss_the_split(trial, deferred):
    for period in trial["rounds"]:
        arm = _candidate(period)
        for state in _states(arm)[-2:]:
            state["prefill"]["moe_cohort_deferrals"] = deferred
        arm["after"] = copy.deepcopy(_states(arm)[-1])
    verdict = paired_watch.judge(trial)
    assert verdict["passed"], verdict["reasons"]


@pytest.mark.parametrize("bins", [True, False])
def test_observed_split_without_cohort_carries_no_deferral_counter(load_trial, bins):  # noqa: F811
    _activate(load_trial)
    if not bins:
        del load_trial["scope"]["strategy"]["bins"]
        mixed = load_trial["confirmation"]["mixed"]
        del mixed["stagger"]["moves"], mixed["bin_moves"]
        for period in load_trial["rounds"]:
            arm = _candidate(period)
            for state in _states(arm):
                del state["prefill"]["moe_bin_moves"]
            arm["after"] = copy.deepcopy(_states(arm)[-1])
    verdict = paired_watch.judge(load_trial)
    assert verdict["passed"], verdict["reasons"]


@pytest.mark.parametrize("flag,field", [("bins", "moves"), ("cohort", "deferred")])
@pytest.mark.parametrize("bad", [True, 0, 2, None])
def test_nomination_requires_real_action_on_observed_split(request, flag, field, bad):
    data = request.getfixturevalue("load_trial" if flag == "bins" else "trial")
    if flag == "bins":
        _activate(data)
    probe = data["confirmation"]["mixed"]["stagger"]
    if bad is None:
        del probe[field]
    else:
        probe[field] = bad
    verdict = paired_watch.judge(data)
    assert verdict["status"] == "invalid"
    assert verdict["reasons"] == [f"unconfirmed observed split action: {flag}"]


@pytest.mark.parametrize("fault", ["marker", "prefix", "advice", "runtime", "out of range", "both", "bool",
                                   "split", "extra action"])
def test_cohort_receipts_cannot_cross_experiment_boundaries(trial, fault):
    scope = trial["scope"]
    runtime = scope["runtime"]
    if fault == "marker":
        del runtime["stagger_dispatch"]
    elif fault == "prefix":
        runtime["stagger_prefix"] = 6
    elif fault == "advice":
        del runtime["load_advice"]
    elif fault == "runtime":
        del runtime["load_dispatch"]
    elif fault == "out of range":
        runtime["stagger_prefix"] = scope["strategy"]["cohort"] = 9
    elif fault == "both":
        scope["strategy"]["bins"] = 1
    elif fault == "bool":
        scope["strategy"]["cohort"] = True
    elif fault == "split":
        trial["confirmation"]["mixed"]["stagger"]["split"] = 6
    else:
        trial["confirmation"]["mixed"]["stagger"]["moves"] = 0
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == "invalid", verdict["reasons"]


@pytest.mark.parametrize("fault", ["missing", "extra", "control", "bool", "negative", "overflow",
                                   "warmup", "copy", "probe", "decrease", "two requests", "too many", "too late"])
def test_replay_rejects_unassigned_or_unwitnessed_deferrals(trial, fault):
    period = trial["rounds"][0]
    arm = _candidate(period)
    wide, narrow = arm["result"]["quality_waves"]
    prefill = wide["worker"]["prefill"]
    key = "moe_cohort_deferrals"
    if fault == "missing":
        del arm["before"]["prefill"][key]
    elif fault == "extra":
        arm["before"]["prefill"]["moe_cohort_waits"] = 0
    elif fault == "control":
        period["arms"][0]["before"]["prefill"][key] = 0
    elif fault == "warmup":
        arm["before"]["prefill"][key] = 1
    elif fault == "copy":
        arm["result"]["copy_waves"][-1]["worker"]["prefill"][key] = 1
    elif fault == "probe":
        wide["requests"][0]["hardware_probe"] = True
    elif fault == "decrease":
        narrow["worker"]["prefill"][key] = 0
        arm["after"] = copy.deepcopy(narrow["worker"])
    elif fault == "two requests":
        prefill[key] = 0
    elif fault == "too late":
        for i, wave in enumerate((wide, narrow)):
            row = wave["worker"]["arrivals"]["events"][-1 - i]
            row.update(depth=9, streamed=7)
            row["dispatch"]["consumers"] = 9
        arm["after"] = copy.deepcopy(narrow["worker"])
    else:
        prefill[key] = {"bool": True, "negative": -1, "overflow": 2**63, "too many": 2}[fault]
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == "invalid", verdict["reasons"]
    assert "cohort" in verdict["reasons"][0]


def test_v10_rejects_an_unassigned_counter_even_when_zero(load_trial):  # noqa: F811
    _candidate(load_trial["rounds"][0])["before"]["prefill"]["moe_cohort_deferrals"] = 0
    assert paired_watch.judge(load_trial)["reasons"] == ["unexpected or missing mixed cohort counters"]


def test_rollover_bound_accounts_for_each_earlier_group():
    wave_watch.cohort_snapshot({"prefill": None}, 7, 0)
    for extra in (11, 12):
        state = _snapshot([_fifo(1)] * 16, extra_groups=2, extra_requests=extra)
        state["prefill"].update(calls=2, moe_cohort_deferrals=2)
        if extra == 11:
            with pytest.raises(ValueError, match="FIFO coverage"):
                wave_watch.cohort_snapshot(state, 7, 16 + extra)
        else:
            wave_watch.cohort_snapshot(state, 7, 16 + extra)


def test_fifo_first_admission_is_bounded_even_when_jobs_stream_early():
    events = [_fifo(2, streamed=3), _fifo(1, joined=1, drained=1, streamed=3), _fifo(6),
              _fifo(7, streamed=9), _fifo(8), _fifo(9)]
    assert list(wave_watch._cohort_ranges(events, 7)) == [(6, 6, 6), (6, 6, 6), (7, 8, 16), (8, 8, 8)]


@pytest.mark.parametrize("lengths,pairs,rows,expected", [
    ([26] * 6 + [55], 3, 156, True),
    ([26] * 6 + [55], 2, 104, False),  # all complete pairs must have run
    ([26] * 6 + [55], 3, 158, False),
    ([26] * 7, 3, 156, False),  # homogeneous
    ([26] * 4 + [55] * 2, 3, 214, False),  # no leftovers
    ([26, 27, 28, 29, 30, 31], 1, 52, False),  # no pairs
    ([26] * 3 + [55] * 3, 2, 162, True),  # two leftovers with no late jobs
])
def test_no_arrival_still_requires_mixed_pairs_and_odd_leftovers(lengths, pairs, rows, expected):
    assert wave_watch._cohort_feasible([_fifo(len(lengths))], 7, lengths, 1, pairs, rows) is expected


def test_one_pair_or_one_leftover_cannot_feed_two_separate_deferrals():
    events = [_fifo(4), _fifo(4)]
    assert wave_watch._cohort_feasible(events, 5, [26, 26, 31, 55] * 2, 2, 2, 104)
    assert wave_watch._cohort_feasible(events, 5, [26] * 6 + [31, 55], 2, 2, 104)
    assert not wave_watch._cohort_feasible(events, 5, [26] * 7 + [31], 2, 2, 104)
    assert not wave_watch._cohort_feasible(events, 5, [26] * 4 + [31, 31, 55, 55], 2, 3, 166)
    assert wave_watch._cohort_feasible([_fifo(7, streamed=1)], 7, [26] * 6 + [55] * 2, 1, 4, 266)
