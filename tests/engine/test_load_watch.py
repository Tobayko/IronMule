"""Replay candidate-only mixed remaps on the existing two-order CPU fixture."""

import copy

import pytest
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


@pytest.fixture
def load_trial(parity_trial):  # noqa: F811
    data = parity_trial
    for scope in (data["scope"], data["champion"]):
        scope["runtime"]["load_dispatch"] = "load-aware-v1"
    plan = data["scope"]["strategy"]
    del plan["lead"]
    plan.update(bins=1, stripe_map=[32, 16, 8])
    data["confirmation"]["mixed"] = {"bin_moves": [1, 1]}
    for period in data["rounds"]:
        arm = _candidate(period)
        states = _states(arm)
        narrow_calls = previous = 0
        for state in states:
            state["strategy"] = plan
            del state["prefill"]["moe_leads"]
            state["prefill"]["moe_bin_moves"] = 0
            completed = state["requests"]["completed"]
            if completed - previous == 2:
                narrow_calls += 39
            state["prefill"]["stripe_calls"][2] = narrow_calls
            previous = completed
        # A 2+14 mixed FIFO split permits one remap. A 2+0 split cannot.
        for state in states[-2:]:
            state["prefill"]["moe_bin_moves"] = 1
        arm["after"] = copy.deepcopy(states[-1])
    return data


@pytest.mark.parametrize("mode", ["remap", "no trigger", "no bins"])
def test_v10_accepts_bounded_remaps_without_assuming_the_split_occurs(load_trial, mode):
    if mode == "no bins":
        del load_trial["scope"]["strategy"]["bins"]
        del load_trial["confirmation"]["mixed"]["bin_moves"]
    if mode != "remap":
        for period in load_trial["rounds"]:
            arm = _candidate(period)
            for state in _states(arm):
                if mode == "no bins":
                    del state["prefill"]["moe_bin_moves"]
                else:
                    state["prefill"]["moe_bin_moves"] = 0
            arm["after"] = copy.deepcopy(_states(arm)[-1])
    verdict = paired_watch.judge(load_trial)
    assert verdict["passed"], verdict["reasons"]


@pytest.mark.parametrize("fault", ["legacy", "unknown", "missing parity", "unassigned", "control",
                                   "missing", "extra", "bool", "negative", "overflow", "warmup",
                                   "decrease", "copy", "probe", "two requests", "too many"])
def test_replay_rejects_unassigned_and_impossible_moves(load_trial, fault):
    period = load_trial["rounds"][0]
    arm = _candidate(period)
    wide, narrow = arm["result"]["quality_waves"]
    prefill = wide["worker"]["prefill"]
    if fault in ("legacy", "unknown", "missing parity"):
        for scope in (load_trial["scope"], load_trial["champion"]):
            if fault == "legacy":
                del scope["runtime"]["load_dispatch"]
            elif fault == "unknown":
                scope["runtime"]["load_dispatch"] = "unknown"
            else:
                del scope["runtime"]["parity_dispatch"]
    elif fault == "unassigned":
        del load_trial["scope"]["strategy"]["bins"]
    elif fault == "control":
        period["arms"][0]["before"]["prefill"]["moe_bin_moves"] = 0
    elif fault == "missing":
        del arm["before"]["prefill"]["moe_bin_moves"]
    elif fault == "extra":
        arm["after"]["prefill"]["moe_bin_checks"] = 0
    elif fault == "warmup":
        arm["before"]["prefill"]["moe_bin_moves"] = 1
    elif fault == "copy":
        arm["result"]["copy_waves"][-1]["worker"]["prefill"]["moe_bin_moves"] = 1
    elif fault == "probe":
        wide["requests"][0]["hardware_probe"] = True
    elif fault in ("decrease", "two requests"):
        if fault == "two requests":
            prefill["moe_bin_moves"] = 0
        else:
            narrow["worker"]["prefill"]["moe_bin_moves"] = 0
            arm["after"] = copy.deepcopy(narrow["worker"])
    else:
        prefill["moe_bin_moves"] = {"bool": True, "negative": -1, "overflow": 2**63, "too many": 2}[fault]
    verdict = paired_watch.judge(load_trial)
    assert verdict["status"] == "invalid", verdict["reasons"]
    if fault not in ("legacy", "unknown", "missing parity"):
        assert "bin" in verdict["reasons"][0]


def test_v9_rejects_even_zero_counter_on_candidate(parity_trial):  # noqa: F811
    arm = _candidate(parity_trial["rounds"][0])
    arm["before"]["prefill"]["moe_bin_moves"] = 0
    assert paired_watch.judge(parity_trial)["reasons"] == ["unexpected or missing mixed bin counters"]


@pytest.mark.parametrize("changes", [
    {"bins": True}, {"bins": 0}, {"lead": 1}, {"short": 3}, {"triple": 1},
    {"stripe": 8}, {"stripe_map": None}, {"stripe_map": [32, True, 8]},
])
def test_watch_rejects_invalid_load_strategy_before_device_receipts(load_trial, changes):
    scope = load_trial["scope"]
    scope["strategy"].update(changes)
    with pytest.raises(ValueError):
        paired_watch._scope(scope)


def test_snapshot_bounds_rollover_and_does_not_reuse_prior_streams():
    wave_watch.bin_snapshot({"prefill": None}, True, 0)
    retained = [_fifo(1)] * 16
    for extra in (7, 8):
        state = _snapshot(retained, extra_groups=2, extra_requests=extra)
        state["prefill"]["moe_bin_moves"] = 2
        if extra == 7:
            with pytest.raises(ValueError, match="FIFO coverage"):
                wave_watch.bin_snapshot(state, True, 16 + extra)
        else:
            wave_watch.bin_snapshot(state, True, 16 + extra)
    prior = _fifo(2, streamed=2)
    before = _snapshot([prior])
    after = _snapshot([prior, _fifo(3, streamed=1)])
    before["prefill"]["moe_bin_moves"] = 0
    after["prefill"]["moe_bin_moves"] = 1
    with pytest.raises(ValueError, match="per-wave mixed bin"):
        wave_watch._bin_wave(before, after, enabled=True, copy=False, lengths=[26, 55, 26, 55], requests=[{}]*4)


def test_streamed_jobs_may_join_before_first_prefill():
    rows = [_fifo(1, streamed=2), _fifo(1, streamed=3), _fifo(1, joined=1, drained=1, streamed=2)]
    assert wave_watch._bin_widths(rows) == [2, 3]


@pytest.mark.parametrize("widths,lengths,moves,allowed", [
    ([2], [26, 55, 26, 55], 1, True),
    ([2], [26, 26, 26, 26], 1, False),
    ([2], [26, 26, 41, 55], 1, False),
    ([2], [26, 26, 65, 65], 1, False),
    ([2], [26, 55, 26, 55, 60], 1, True),
    ([3], [26, 55, 26, 55, 60], 1, False),
    ([2, 2], [26, 26, 55, 55, 26, 26, 55, 55], 2, True),
    ([2, 2], [26, 26, 55, 55, 26, 26, 26, 55], 2, False),
    ([2], [26, 26, 55, 55, 26, 26, 55, 55], 2, False),
])
def test_matching_maxima_and_shorter_late_prompts_are_disjoint(widths, lengths, moves, allowed):
    assert wave_watch._bin_feasible(widths, lengths, moves) is allowed


@pytest.mark.parametrize("moves", [[1, 0], [0, 1], [0, 0]])
def test_both_frozen_placement_splits_must_activate(load_trial, moves):
    load_trial["confirmation"]["mixed"]["bin_moves"] = moves
    verdict = paired_watch.judge(load_trial)
    assert verdict["status"] == "invalid"
    assert verdict["reasons"] == ["unconfirmed late sequence placement"]
