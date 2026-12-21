"""Synthetic HTTP replay of cold, odd equal-length runs. No performance claims."""

from copy import deepcopy

import pytest
from test_early_watch import trial as early_trial  # noqa: F401
from test_load_watch import load_trial  # noqa: F401
from test_odd_evidence import _fifo, parity_trial  # noqa: F401
from test_paired_watch import archive  # noqa: F401
from test_partial_watch import trial as partial_trial  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as cuda_trial  # noqa: F401
from test_wide_lead_evidence import _states, native_trial  # noqa: F401

from lab.portable_gpu import paired_watch, wave_watch

LENGTHS = [31, 55, 27, 31, 55, 26, 31, 55, 35, 30, 55, 26, 31, 55, 30, 30]


def _receipts(arm, fired):
    # The early fixture isolates HTTP replay from independent device probes.
    # Initial 2+14 may reach the engine together, or in separate admissions.
    candidate = arm["name"] == "B"
    states = _states(arm)
    prior = states[-3]["prefill"]
    for row, n in zip(arm["result"]["quality_waves"][0]["requests"], LENGTHS, strict=True):
        row.update(prompt_tokens=n, total_tokens=n + row["completion_tokens"])
    if candidate:
        for state in states:
            state["prefill"].update(moe_short_triples=0, moe_short_quads=0)
    calls, grouped, rows, batches = (6, 12, 456, 10)
    if candidate:
        calls, grouped, rows, batches = (6, 13, 511, 8) if fired else (5, 10, 394, 11)
    for i, state in enumerate(states[-2:]):
        pf = state["prefill"]
        pf.update(calls=prior["calls"] + calls, prompts=prior["prompts"] + grouped, rows=prior["rows"] + rows)
        if candidate:
            pf.update(moe_column_calls=pf["calls"], moe_short_triples=int(fired),
                      short_mmq_calls=prior["short_mmq_calls"] + 39 * (batches + 2 * i))
    arm["after"] = deepcopy(states[-1])


@pytest.fixture
def trial(early_trial):  # noqa: F811
    data = early_trial
    for target in ("scope", "champion"):
        data[target]["runtime"]["odd_dispatch"] = "odd-triple-v1"
    plan = data["scope"]["strategy"]
    plan["odd_triple"] = 1
    data["confirmation"].update(pairs=40, triples=0)
    panel = data["confirmation"]["mixed"]
    panel.update(odd_triples=[0, 1], short_calls=[429, 390], triples=2, quads=0)
    panel["stagger"].update(odd_triples=1, pairs=4, short_calls=351)
    for period in data["rounds"]:
        for arm in period["arms"]:
            if arm["name"] == "B":
                for state in _states(arm):
                    state["strategy"] = plan
            _receipts(arm, True)
    return data


@pytest.mark.parametrize("orders", [(), (0,), (1,), (0, 1)])
def test_only_measured_odd_triples_count_across_both_orders(trial, orders):
    for i, period in enumerate(trial["rounds"]):
        if i not in orders:
            _receipts(_candidate(period), False)
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == ("passed" if orders else "veto"), verdict["reasons"]
    assert verdict["reasons"] == ([] if orders else ["inactive odd triple dispatch across both orders"])
    assert not verdict["observation"]["performance_regression"]


@pytest.mark.parametrize("field,value", [
    ("odd_triple", True), ("odd_triple", 0), ("lead", 3), ("bins", 1),
    ("triple", 1), ("short", 3), ("cohort", 7), ("join", 1),
])
def test_odd_mode_is_exclusive_and_typed(trial, field, value):
    trial["scope"]["strategy"][field] = value
    with pytest.raises(ValueError):
        paired_watch._scope(trial["scope"])


@pytest.mark.parametrize("fault", [
    "unassigned", "version", "no predecessor", "fixed", "split", "bool", "missing", "extra", "control",
    "warmup", "copy", "negative", "decrease", "quad", "probe", "cache", "rows", "width", "low J8", "high J8",
])
def test_odd_receipts_require_a_real_eligible_call_and_exact_evidence(trial, fault):
    period = trial["rounds"][0]
    arm = _candidate(period)
    states = _states(arm)
    runtime = trial["scope"]["runtime"]
    mixed = trial["confirmation"]["mixed"]
    pf = states[-2]["prefill"]
    key = "moe_short_triples"
    if fault == "unassigned":
        del trial["scope"]["strategy"]["odd_triple"]
    elif fault == "version":
        runtime["odd_dispatch"] = "odd-triple-v2"
    elif fault == "no predecessor":
        del runtime["early_dispatch"]
    elif fault == "fixed":
        mixed["odd_triples"] = [False, 1]
    elif fault == "split":
        mixed["stagger"]["odd_triples"] = True
    elif fault == "bool":
        pf[key] = True
    elif fault == "missing":
        del states[0]["prefill"]["moe_short_quads"]
    elif fault == "extra":
        states[0]["prefill"]["moe_odd_triples"] = 0
    elif fault == "control":
        period["arms"][0]["before"]["prefill"][key] = 0
    elif fault == "warmup":
        states[0]["prefill"][key] = 1
    elif fault == "copy":
        states[-3]["prefill"][key] = 1
    elif fault == "negative":
        pf[key] = -1
    elif fault == "decrease":
        states[-1]["prefill"][key] = 0
        states[-1]["prefill"]["prompts"] -= 1
    elif fault == "quad":
        pf["moe_short_quads"] = 1
    elif fault in ("probe", "cache"):
        row = arm["result"]["quality_waves"][0]["requests"][1]
        row["hardware_probe" if fault == "probe" else "cached_tokens"] = 1
    elif fault == "rows":
        pf["rows"] -= 1
    elif fault == "width":
        pf[key] = 0
        pf["prompts"] -= 1
        pf["rows"] -= 55
        pf["short_mmq_calls"] += 2 * 39
    elif fault == "low J8":
        pf["short_mmq_calls"] -= 1
    else:
        pf["short_mmq_calls"] += 9  # 321 > 8 * 40, a 3x55 batch is not J8
    arm["after"] = deepcopy(states[-1])
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == "invalid", verdict["reasons"]
    assert "records" not in verdict


@pytest.mark.parametrize("length", [26, 42, 43, 55, 64, 65, 149])
def test_only_the_selected_range_is_eligible(length):
    ok = 43 <= length <= 64
    assert wave_watch._odd_feasible([_fifo(3)], [length] * 3, 1, 1, 3 * length) is ok
    assert wave_watch._odd_feasible([_fifo(3)], [length] * 3, 1, 0, 2 * length) is not ok


def test_unbroken_even_run_cannot_be_split_to_invent_a_triple():
    feasible = wave_watch._odd_feasible
    assert feasible([_fifo(6)], [55] * 6, 3, 0, 330)
    assert not feasible([_fifo(6)], [55] * 6, 2, 2, 330)
    assert not feasible([_fifo(4, streamed=2)], [55] * 6, 2, 2, 330)
    assert feasible([_fifo(3, streamed=3)], [55] * 6, 2, 2, 330)
    assert feasible([_fifo(3), _fifo(3)], [55] * 6, 2, 2, 330)
    assert not feasible([_fifo(2), _fifo(4)], [55] * 6, 2, 2, 330)
    assert feasible([_fifo(5)], [55] * 5, 2, 1, 275)
    assert not feasible([_fifo(5)], [55] * 5, 2, 0, 220)
    assert feasible([_fifo(6)], [43, 55] * 3, 2, 2, 294)
    assert not feasible([_fifo(6)], [31, 55] * 3, 2, 2, 258)


def test_late_arrival_cannot_complete_a_triple_after_the_first_frame():
    event = dict(_fifo(2, streamed=1), first_us=50, dispatch={"frame_us": 49})
    assert not wave_watch._odd_feasible([event], [55] * 3, 1, 1, 165)
    assert wave_watch._odd_feasible([event], [55] * 3, 1, 0, 110)
    event["first_us"] = 49
    assert wave_watch._odd_feasible([event], [55] * 3, 1, 1, 165)


def test_one_early_packet_cannot_be_partly_consumed_by_the_first_admission():
    event = _fifo(2, streamed=2)
    assert wave_watch._odd_feasible([event], [55] * 4, 1, 1, 165)
    event["early"] = {"sent": 2}
    assert not wave_watch._odd_feasible([event], [55] * 4, 1, 1, 165)
    assert wave_watch._odd_feasible([event], [55] * 4, 2, 0, 220)


@pytest.mark.parametrize("split,pairs,triples,rows,batches", [
    (2, 5, 0, 394, 11), (7, 4, 1, 459, 9), (10, 3, 1, 397, 10), (16, 5, 1, 511, 8),
])
def test_three_observed_splits_and_sorted_wave_share_exact_group_and_j8_bounds(split, pairs, triples, rows, batches):
    events = [_fifo(split)]
    if split < 16:
        events.append(_fifo(16 - split))
    calls = pairs + triples
    assert wave_watch._odd_feasible(events, LENGTHS, calls, triples, rows)
    hits = wave_watch._group_shapes(LENGTHS, calls, triples, rows, odd=True, track_short=True)
    assert hits == {batches - (16 - 2 * pairs - 3 * triples)}
