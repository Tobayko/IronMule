"""Synthetic CPU replay for the first shared decode, including disjoint FIFO evidence."""
from __future__ import annotations

import copy
from collections import Counter, defaultdict
from itertools import product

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
from test_stagger_watch import _activate
from test_wide_lead_evidence import (
    _states,
    native_trial,  # noqa: F401
)

from ironmule import ggml_engine
from lab.portable_gpu import paired_watch, strategy_probe, wave_watch
from tests.engine.test_load_bins import trial as streams  # noqa: F401
from tests.engine.test_stagger_cohort import _mixed


def _set(state, steps=0, early=0, late=0):
    state["prefill"].update(moe_join_steps=steps, moe_join_early=early, moe_join_late=late)


@pytest.fixture
def trial(load_trial):  # noqa: F811
    """Retain the two HTTP orders while isolating the separately tested compiler and GPU probes."""
    data = load_trial
    _activate(data)
    for scope in (data["scope"], data["champion"]):
        scope["runtime"].update(
            stagger_dispatch="observed-split-v2",
            stagger_feedback={"source": "a" * 64, "split": 7, "mismatches": 12},
            join_dispatch="first-decode-v1",
            join_advice={"source": "b" * 64, "split": 7, "delayed": 4, "full": 2},
        )
    plan = data["scope"]["strategy"]
    del plan["bins"]
    plan["join"] = 1
    panel = data["confirmation"]["mixed"]
    del panel["bin_moves"], panel["stagger"]["moves"]
    panel["join_steps"] = [0, 1]
    panel["stagger"]["joined"] = 1
    for period in data["rounds"]:
        arm = _candidate(period)
        states = _states(arm)
        for state in states:
            state["strategy"] = plan
            del state["prefill"]["moe_bin_moves"]
            _set(state)
        for i, state in enumerate(states[-2:]):
            # Two initially submitted, five streamed before prefill, nine on the next poll.
            state["arrivals"]["events"][-1 - i]["first_us"] = 40
            _set(state, 1, 7, 9)
        arm["after"] = copy.deepcopy(states[-1])
    return data


@pytest.mark.parametrize("inactive", [(), (0,), (1,), (0, 1)])
def test_both_measured_orders_need_a_live_decode_even_after_a_good_direct_probe(trial, inactive):
    for index in inactive:
        arm = _candidate(trial["rounds"][index])
        for state in _states(arm)[-2:]:
            _set(state)
        arm["after"] = copy.deepcopy(_states(arm)[-1])
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == ("veto" if inactive else "passed"), verdict["reasons"]
    assert verdict["reasons"] == [",".join(paired_watch.ORDERS[i]) + ": inactive synchronized decode" for i in inactive]
    assert verdict["records"] and "pairing" in verdict["observation"]


@pytest.mark.parametrize("bad", [None, [False, 1], [0, True], [0, 1.], [1, 0], [1, 1], [0, 0], [0, 1, 0]])
def test_both_fixed_splits_require_exact_typed_dispatch(trial, bad):
    trial["confirmation"]["mixed"]["join_steps"] = bad
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == "invalid" and verdict["reasons"] == ["unconfirmed synchronized decode splits"]


@pytest.mark.parametrize("bad", [None, True, 0, 2, 1.0])
def test_observed_split_requires_exactly_one_step(trial, bad):
    trial["confirmation"]["mixed"]["stagger"]["joined"] = bad
    assert paired_watch.judge(trial)["reasons"] == ["unconfirmed observed split action: join"]


@pytest.mark.parametrize("fault", ["marker", "advice", "protocol", "bool", "bins", "lead", "short", "cohort"])
def test_join_cannot_cross_plan_or_runtime_bindings(trial, fault):
    scope = trial["scope"]
    if fault == "marker":
        del scope["runtime"]["join_dispatch"]
    elif fault == "advice":
        scope["runtime"]["join_advice"]["source"] = "a" * 64
    elif fault == "protocol":
        scope["runtime"]["stagger_dispatch"] = "observed-split-v1"
    elif fault == "bool":
        scope["strategy"]["join"] = True
    else:
        scope["strategy"][fault] = {"bins": 1, "lead": 1, "short": 3, "cohort": 7}[fault]
    with pytest.raises(ValueError):
        paired_watch._scope(scope)


@pytest.mark.parametrize("fault", ["extra", "missing", "control", "warmup", "copy", "probe", "cache", "limit",
                                   "bool", "negative", "overflow", "decrease", "second wave", "two groups",
                                   "never streamed", "after first", "disjoint pairs", "too many early", "fewer tokens"])
def test_impossible_or_unassigned_activation_cannot_create_a_record(trial, fault):
    period = trial["rounds"][0]
    arm = _candidate(period)
    wide, narrow = arm["result"]["quality_waves"]
    state = wide["worker"]
    if fault == "extra":
        arm["before"]["prefill"]["moe_join_waits"] = 0
    elif fault == "missing":
        del arm["before"]["prefill"]["moe_join_late"]
    elif fault == "control":
        _set(period["arms"][0]["before"])
    elif fault == "warmup":
        _set(arm["before"], 1, 3, 2)
    elif fault == "copy":
        _set(arm["result"]["copy_waves"][-1]["worker"], 1, 7, 9)
    elif fault in ("probe", "cache", "limit"):
        key = {"probe": "hardware_probe", "cache": "cached_tokens", "limit": "max_tokens"}[fault]
        wide["requests"][0][key] = 1
    elif fault == "decrease":
        _set(narrow["worker"])
    elif fault == "second wave":
        _set(state)
    elif fault == "two groups":
        _set(state, 2, 6, 8)
    elif fault == "never streamed":
        for i, wave in enumerate((wide, narrow)):
            row = wave["worker"]["arrivals"]["events"][-1 - i]
            row.update(depth=8, streamed=8)
            row["dispatch"]["consumers"] = 8
    elif fault == "after first":
        for i, wave in enumerate((wide, narrow)):
            row = wave["worker"]["arrivals"]["events"][-1 - i]
            row["first_us"] = row["dispatch"]["frame_us"] + 1
    elif fault == "disjoint pairs":
        # Two even, full cohorts cannot leave one unmatched 26 in each
        # while also using the entire pair of 55s.
        _set(state, 1, 10, 6)
    elif fault == "fewer tokens":
        wide["requests"][0].update(completion_tokens=1, total_tokens=27)
        wide["requests"][1].update(completion_tokens=3, total_tokens=29)
    else:
        state["prefill"]["moe_join_early"] = {"bool": True, "negative": -1, "overflow": 2**63,
                                             "too many early": 8}[fault]
    arm["after"] = copy.deepcopy(narrow["worker"])
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == "invalid" and "records" not in verdict
    if fault in ("decrease", "second wave"):
        counter = "moe_join_steps" if fault == "decrease" else "moe_join_early"
        assert verdict["reasons"] == [f"invalid per-wave counter: {counter}"]
    else:
        assert "synchronized decode" in verdict["reasons"][0]


@pytest.mark.parametrize("fault", ["http", "observed", "fixed"])
def test_legacy_worker_cannot_supply_unassigned_join_evidence(load_trial, fault):  # noqa: F811
    _activate(load_trial)
    if fault == "http":
        _set(_candidate(load_trial["rounds"][0])["before"])
    elif fault == "observed":
        load_trial["confirmation"]["mixed"]["stagger"]["joined"] = 0
    else:
        load_trial["confirmation"]["mixed"]["join_steps"] = [0, 0]
    assert paired_watch.judge(load_trial)["status"] == "invalid"


def test_fifo_coverage_charges_each_expired_group_and_rejects_reuse_across_waves():
    wave_watch.join_snapshot({"prefill": None}, True, 0)
    for extra in (14, 15):
        state = _snapshot([_fifo(1)] * 16, extra_groups=3, extra_requests=extra)
        _set(state, 2, 7, 7)
        if extra == 14:
            with pytest.raises(ValueError, match="FIFO coverage"):
                wave_watch.join_snapshot(state, True, 16 + extra)
        else:
            wave_watch.join_snapshot(state, True, 16 + extra)
    first = _fifo(3, streamed=2)
    before, after = _snapshot([first]), _snapshot([first, _fifo(5)])
    _set(before)
    _set(after, 1, 3, 2)
    with pytest.raises(ValueError, match="per-wave"):
        wave_watch._join_wave(before, after, enabled=True, copy=False, calls=2, rows=120,
                              requests=[{"prompt_tokens": 30, "completion_tokens": 2}] * 5)


def test_two_fresh_commands_cannot_share_a_stream_or_pair_across_admissions():
    events = [_fifo(2, joined=1, drained=1, streamed=2), _fifo(1, streamed=4)]
    possible = wave_watch._join_feasible
    assert possible(events, 2, 7, 4, [30] * 11, 5, 300)
    assert not possible(events, 2, 6, 5, [30] * 11, 5, 300)
    assert not possible(events, 2, 7, 4, [30] * 11, 4, 240)
    assert not possible([_fifo(7, streamed=9)], 1, 7, 9, [30] * 16, 8, 480)
    assert possible([_fifo(3, streamed=5)], 1, 3, 2, [30] * 8, 3, 180)


def test_pair_feasibility_matches_all_three_length_placements_on_a_seven_slot_command():
    # Build an independent oracle by physically placing each prompt on one
    # side of the poll. The Watcher sees only the multiset and the totals.
    oracle = defaultdict(set)
    for ordering in product((26, 33, 55), repeat=7):
        pairs = [n for cohort in (ordering[:3], ordering[3:])
                 for n, count in Counter(cohort).items() for _ in range(count // 2)]
        oracle[tuple(sorted(ordering))].add((len(pairs), 2 * sum(pairs)))
    universe = set().union(*oracle.values())
    for lengths, allowed in oracle.items():
        feasible = {(n, rows) for n, rows in universe if wave_watch._join_pairs(lengths, n, rows, (3, 4), 0)}
        assert feasible == allowed


def test_real_scheduler_counters_on_stub_native_calls_replay_across_consecutive_splits(streams, monkeypatch):  # noqa: F811
    engine, _ = streams
    monkeypatch.delenv("IRONMULE_MOE_BINS")
    monkeypatch.setenv("IRONMULE_MOE_JOIN", "1")
    engine._moe_bins = ggml_engine._bin_trial()
    engine._moe_join = ggml_engine._join_trial()
    events = []
    before = _snapshot(events)
    before["prefill"] = engine.summary()["prefill_batch"]
    for split, expected in ((2, (0, 0, 0)), (7, (1, 7, 9)), (10, (2, 17, 15))):
        jobs = _mixed()
        strategy_probe._stagger(engine, jobs, split)
        requests = [{"prompt_tokens": len(job.ids), "completion_tokens": len(job.tokens), "max_tokens": job.limit,
                     "reused": job.reused} for job in jobs]
        events = [*events, _fifo(split, streamed=16 - split)]
        after = _snapshot(events)
        pf = after["prefill"] = engine.summary()["prefill_batch"]
        assert tuple(pf[k] for k in wave_watch.JOIN_FIELDS) == expected
        wave_watch._join_wave(before, after, enabled=True, copy=False, requests=requests,
                              calls=pf["calls"] - before["prefill"]["calls"],
                              rows=pf["rows"] - before["prefill"]["rows"])
        before = after
