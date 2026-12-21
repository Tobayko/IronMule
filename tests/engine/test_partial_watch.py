"""Synthetic HTTP replay of a deferred FIFO suffix. No device performance claims."""

import copy

import pytest
from test_dual_dispatch_watch import _snapshot
from test_load_watch import load_trial  # noqa: F401
from test_odd_evidence import parity_trial  # noqa: F401
from test_paired_watch import archive  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as cuda_trial  # noqa: F401
from test_stagger_watch import _activate
from test_wide_lead_evidence import (
    _states,
    native_trial,  # noqa: F401
)

from ironmule import arrival_policy
from lab.portable_gpu import arrival_watch, paired_watch


def _bind(data):
    _activate(data)
    for scope in (data["scope"], data["champion"]):
        scope["runtime"].update(
            stagger_dispatch="observed-split-v2",
            stagger_feedback={"source": "a" * 64, "split": 7, "mismatches": 12},
            partial_dispatch="partial-stream-v1",
            partial_advice={"source": "b" * 64, "split": 7, "mismatches": 12, "threshold": 6})


def _marker(depth=2, width=8):
    gaps = [3 + i // 2 for i in range(width - depth)]
    return {"width": width, "gaps_us": gaps, "matched": len(gaps), "max_tokens": 32}


@pytest.fixture
def trial(load_trial):  # noqa: F811
    """Keep the original controls, 16-entry ring, and two independent HTTP orders."""
    data = load_trial
    _bind(data)
    plan = data["scope"]["strategy"]
    del plan["bins"]
    plan["burst"] = 1
    sample = data["confirmation"]["mixed"]
    del sample["bin_moves"], sample["stagger"]["moves"]
    for period in data["rounds"]:
        arm = _candidate(period)
        history = []
        bursts = 0
        states = _states(arm)
        for i, state in enumerate(states):
            state["strategy"] = plan
            pf = state["prefill"]
            del pf["moe_bin_moves"]
            trace = state["arrivals"]
            row = copy.deepcopy(trace["events"][-1])
            row["partial"] = None
            if row["depth"] < 16:
                row.update(scan_us=12, drain_us=15)
            if i == len(states) - 2:
                # The locked check saw 2+6; eight later streams joined too.
                row.update(first_us=3, partial=_marker())
            elif row["depth"] >= 8:
                bursts += 1
            pf["moe_bursts"] = bursts
            history.append(row)
            trace.update(events=copy.deepcopy(history[-16:]),
                         drain_checks=sum(e["scan_us"] is not None for e in history))
        arm["after"] = copy.deepcopy(states[-1])
    return data


def _wide(arm):
    # The same immutable event remains in both quality snapshots and at exit.
    return [s["arrivals"]["events"][i] for s, i in
            zip([*_states(arm)[-2:], arm["after"]], (-1, -2, -2), strict=True)]


@pytest.mark.parametrize("inactive", [(), (0,), (1,), (0, 1)])
def test_only_measured_mixed_evidence_counts_across_both_orders(trial, inactive):
    for index in inactive:
        for row in _wide(_candidate(trial["rounds"][index])):
            row.update(partial=None, first_us=row["drain_us"])
    verdict = paired_watch.judge(trial)
    if len(inactive) == 2:
        assert verdict["status"] == "veto", verdict
        assert verdict["reasons"] == ["inactive partial stream dispatch across both orders"]
        assert not verdict["observation"]["performance_regression"]
    else:
        assert verdict["passed"], verdict["reasons"]


def test_zero_burst_retains_old_fifo_schema_and_requires_no_firing(load_trial):  # noqa: F811
    _bind(load_trial)
    assert load_trial["scope"]["strategy"]["burst"] == 0
    verdict = paired_watch.judge(load_trial)
    assert verdict["passed"], verdict["reasons"]
    _candidate(load_trial["rounds"][0])["before"]["arrivals"]["events"][0]["partial"] = None
    assert paired_watch.judge(load_trial)["status"] == "invalid"


@pytest.mark.parametrize("depth,width", [(1, 6), (2, 15), (3, 6), (3, 15)])
def test_held_suffix_is_not_a_lesson_to_buy_a_wait(trial, depth, width):
    scope = trial["scope"]
    plan = scope["strategy"]
    row = _wide(_candidate(trial["rounds"][0]))[0]
    row.update(depth=depth, streamed=16 - depth, partial=_marker(depth, width))
    row["dispatch"]["consumers"] = depth
    after = _snapshot([row])
    arrival_watch.snapshot(after, scope, plan, 16)
    assert arrival_watch.wave(_snapshot([]), after, plan, 16, 16, elapsed_s=.001, scope=scope) is None


@pytest.mark.parametrize("fault", ["absent", "null", "shape", "scope", "control", "changed",
                                   "overflow", "too small", "too deep", "unmatched", "handback",
                                   "fewer times", "gap order", "negative", "after scan", "wrong first",
                                   "bool gap", "bool width", "bool matched", "max", "wrong limit", "probe",
                                   "nonstream", "request limit", "ineligible wait", "consumers"])
def test_forged_marker_cannot_be_credited_in_either_order(trial, fault):
    period = trial["rounds"][1]
    arm = _candidate(period)
    request = arm["result"]["quality_waves"][0]["requests"][0]
    for row in _wide(arm):
        marker = row["partial"]
        if fault == "absent":
            del row["partial"]
        elif fault == "null":
            row["partial"] = None  # join timestamp predates a claimed empty drain
        elif fault == "shape":
            marker["extra"] = 0
        elif fault == "scope":
            trial["scope"]["runtime"]["partial_advice"]["threshold"] = True
        elif fault == "control":
            period["arms"][1]["before"]["arrivals"]["events"][0]["partial"] = None
        elif fault == "changed":
            marker["gaps_us"][-1] += 1  # still plausible alone; not immutable
            break
        elif fault == "overflow":
            row["partial"] = _marker(width=16)
        elif fault == "too small":
            row["partial"] = _marker(width=5)
        elif fault == "too deep":
            row.update(depth=4, streamed=12, partial=_marker(depth=4))
            row["dispatch"]["consumers"] = 4
        elif fault == "unmatched":
            marker["matched"] -= 1
        elif fault == "handback":
            row["streamed"] = 5
        elif fault == "fewer times":
            marker["gaps_us"].pop()
        elif fault == "gap order":
            marker["gaps_us"][1] = 9
        elif fault == "negative":
            marker["gaps_us"][0] = -1
        elif fault == "after scan":
            marker["gaps_us"][-1] = row["scan_us"] + 1
        elif fault == "wrong first":
            row["first_us"] += 1
        elif fault == "bool gap":
            marker["gaps_us"][0] = row["first_us"] = False
        elif fault == "bool width":
            marker["width"] = True
        elif fault == "bool matched":
            marker["matched"] = True
        elif fault == "max":
            marker["max_tokens"] = 65
        elif fault == "wrong limit":
            marker["max_tokens"] = 31
        elif fault == "probe":
            request["hardware_probe"] = True
        elif fault == "nonstream":
            request["stream"] = False
        elif fault == "request limit":
            request["max_tokens"] = 64
        elif fault == "ineligible wait":
            row["waited_us"] = 1
        else:
            row["dispatch"]["consumers"] = marker["width"]
    verdict = paired_watch.judge(trial)
    assert verdict["status"] == "invalid", verdict["reasons"]


@pytest.mark.parametrize("width", [5, 6, 15, 16])
def test_direct_drain_only_outside_the_eligible_width(trial, width):
    arm = _candidate(trial["rounds"][1])
    for row in _wide(arm):
        row.update(partial=None, drained=width - 2, streamed=16 - width, drain_gaps_us=[3] * (width - 2))
        row["dispatch"]["consumers"] = width
    for state in [*_states(arm)[-2:], arm["after"]]:
        state["arrivals"]["drained"] = width - 2
    verdict = paired_watch.judge(trial)
    if width in (6, 15):
        assert verdict["reasons"] == ["eligible partial stream suffix drained directly"]
    else:
        assert verdict["passed"], verdict["reasons"]


def test_canary_and_copy_workload_cannot_teach_partial_activation(trial):
    arm = _candidate(trial["rounds"][0])
    scope = trial["scope"]
    state = arm["after"]
    with pytest.raises(ValueError, match="partial stream activity during copy canary"):
        paired_watch.check_worker(state, scope, "B", state["requests"]["completed"])
    # A plausible 8-request FIFO event, attributed to a long copy workload.
    states = _states(arm)
    i = next(i for i, s in enumerate(states) if s["arrivals"]["events"][-1]["depth"] == 8)
    for offset, state in enumerate(states[i:]):
        row = state["arrivals"]["events"][-1 - offset]
        row.update(depth=2, streamed=6, first_us=3, partial=_marker())
        row["dispatch"]["consumers"] = 2
    arm["after"] = copy.deepcopy(states[-1])
    assert paired_watch.judge(trial)["reasons"] == ["partial stream outside eligible factual group"]


def test_paid_gather_map_cannot_enable_marker_even_on_an_even_depth(trial):
    scope = trial["scope"]
    plan = dict(scope["strategy"], gather=2, gather_map=[2] + [0] * 7)
    assert arrival_policy.partial_threshold(scope, plan) == 0
    row = _wide(_candidate(trial["rounds"][0]))[0]
    with pytest.raises(ValueError, match="malformed FIFO observation"):
        arrival_watch.snapshot(_snapshot([row]), scope, plan, 16)


def test_standalone_snapshot_rejects_a_phantom_untimed_gather_without_a_hold(trial):
    scope = trial["scope"]
    row = _wide(_candidate(trial["rounds"][0]))[0]
    row.update(partial=None, joined=1, first_us=0, streamed=0)
    row["dispatch"]["consumers"] = 3
    with pytest.raises(ValueError, match="unexpected timed gather"):
        arrival_watch.snapshot(_snapshot([row]), scope, scope["strategy"], 3)
