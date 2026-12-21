"""CPU replay of native-first FIFO receipts and wide-wave lead evidence."""

import copy

import pytest
from test_paired_watch import archive  # noqa: F401
from test_short_cuda_watch import _candidate
from test_short_cuda_watch import trial as cuda_trial  # noqa: F401

from ironmule import arrival_policy, mixed_policy
from lab.portable_gpu import arrival_watch, paired_watch


def _states(arm):
    result = arm["result"]
    return [arm["before"], *(wave["worker"] for wave in result["copy_waves"] + result["quality_waves"])]


@pytest.fixture
def native_trial(cuda_trial):  # noqa: F811
    data = cuda_trial
    for scope in (data["scope"], data["champion"]):
        scope["runtime"].update(mixed_lead=mixed_policy.SPLIT, arrival_policy=arrival_policy.DRAIN,
                                stream_dispatch=arrival_policy.NATIVE_FIRST)
    plan = data["scope"]["strategy"]
    plan["lead"] = 3
    for period in data["rounds"]:
        for arm in period["arms"]:
            history = []
            for state in _states(arm):
                row = dict(state["arrivals"]["events"][-1], scan_us=None, drain_us=None, drained=0, drain_gaps_us=[])
                if arm["name"] == "B":
                    state["strategy"] = plan
                    row["dispatch"] = {"batch_us": 10, "sent_us": 25, "ready_us": 45, "frame_us": 80,
                                       "consumers": row["depth"] + row["joined"]}
                history.append(row)
                state["arrivals"].update(version=arrival_policy.DRAIN, events=copy.deepcopy(history[-16:]),
                                         drain_checks=0, drained=0)
            arm["after"] = copy.deepcopy(_states(arm)[-1])
    return data


@pytest.mark.parametrize("narrow_only", [None, 0, 1])
def test_lead_three_needs_wide_dispatch_in_each_order(native_trial, narrow_only):
    if narrow_only is not None:
        arm = _candidate(native_trial["rounds"][narrow_only])
        wide, narrow = arm["result"]["quality_waves"]
        wide["worker"]["prefill"]["moe_leads"] = 0
        assert narrow["worker"]["prefill"]["moe_leads"] == 1
    verdict = paired_watch.judge(native_trial)
    if narrow_only is None:
        assert verdict["passed"], verdict["reasons"]
    else:
        order = ",".join(paired_watch.ORDERS[narrow_only])
        assert verdict["status"] == "veto", verdict["reasons"]
        assert verdict["reasons"] == [f"{order}: inactive mixed lead dispatch"]
    assert all(set(order) == {"missed", "unmatched_waits"} for order in verdict["observation"]["pairing"]["orders"])


def test_legacy_split_scope_keeps_existing_lead_receipt_contract(native_trial):
    for scope in (native_trial["scope"], native_trial["champion"]):
        del scope["runtime"]["stream_dispatch"]
    for period in native_trial["rounds"]:
        arm = _candidate(period)
        arm["result"]["quality_waves"][0]["worker"]["prefill"]["moe_leads"] = 0
        for state in [*_states(arm), arm["after"]]:
            for event in state["arrivals"]["events"]:
                del event["dispatch"]
    verdict = paired_watch.judge(native_trial)
    assert verdict["passed"], verdict["reasons"]


def test_native_first_binding_requires_dual_layout_and_fifo_map(native_trial):
    scope = native_trial["scope"]
    plan = scope["strategy"]
    assert arrival_policy.native_first(scope, plan)
    assert not arrival_policy.native_first(native_trial["champion"], None)
    for field in ("short_bits", "gather_map"):
        invalid = copy.deepcopy(plan)
        target = invalid["layout"] if field == "short_bits" else invalid
        del target[field]
        with pytest.raises(ValueError, match="missing dual layout for stream dispatch"):
            arrival_policy.native_first(scope, invalid)


@pytest.mark.parametrize("mutation,explanation", [
    ("missing", "malformed FIFO observation"),
    ("control", "malformed FIFO observation"),
    ("scope", "unbound stream dispatch protocol"),
    ("frame", "dispatch timeline exceeds the HTTP wave"),
])
def test_paired_replay_rejects_unassigned_or_impossible_dispatch(native_trial, mutation, explanation):
    period = native_trial["rounds"][0]
    arm = _candidate(period)
    wide = arm["result"]["quality_waves"][0]
    event = wide["worker"]["arrivals"]["events"][-1]
    if mutation == "missing":
        del event["dispatch"]
    elif mutation == "control":
        control = period["arms"][0]
        control_wide = control["result"]["quality_waves"][0]
        control_wide["worker"]["arrivals"]["events"][-1]["dispatch"] = copy.deepcopy(event["dispatch"])
    elif mutation == "scope":
        for scope in (native_trial["scope"], native_trial["champion"]):
            scope["runtime"]["stream_dispatch"] = "unknown"
    else:
        event["dispatch"]["frame_us"] = 1_000_000
    verdict = paired_watch.judge(native_trial)
    assert verdict["status"] == "invalid", verdict["reasons"]
    assert verdict["reasons"] == [explanation]
    assert "records" not in verdict


def _drained_event():
    return {"depth": 3, "capacity": 16, "limit_ms": 2, "waited_us": 850, "joined": 1,
            "streamed": 11, "first_us": 60, "scan_us": 875, "drain_us": 900, "drained": 1,
            "drain_gaps_us": [100], "dispatch": {"batch_us": 870, "sent_us": 915, "ready_us": 950,
                                                "frame_us": 990, "consumers": 4}}


def test_timeline_covers_only_the_original_and_paid_prefix():
    plan = {"burst": 1, "gather": 2, "gather_map": [0, 2, 0, 0, 0, 0, 0, 0]}
    assert arrival_watch._event(_drained_event(), plan, drain=True, dispatch=True) == 16
    for field, value in (("batch_us", 849), ("batch_us", 876), ("sent_us", 899), ("ready_us", 914),
                         ("frame_us", 949), ("consumers", 5), ("consumers", 16)):
        row = _drained_event()
        row["dispatch"][field] = value
        with pytest.raises(ValueError, match="inconsistent dispatch timeline"):
            arrival_watch._event(row, plan, drain=True, dispatch=True)
    for field, value in (("consumers", True), ("frame_us", 2**53)):
        row = _drained_event()
        row["dispatch"][field] = value
        with pytest.raises(ValueError, match="invalid dispatch timing"):
            arrival_watch._event(row, plan, drain=True, dispatch=True)


def test_wave_checks_total_elapsed_time_across_disjoint_dispatches(native_trial):
    scope = native_trial["scope"]
    plan = scope["strategy"]
    arm = _candidate(native_trial["rounds"][0])
    one = arm["before"]["arrivals"]["events"][0]
    first = {"arrivals": {"version": arrival_policy.DRAIN, "groups": 0, "covered": 0, "events": [],
                          "drain_checks": 0, "drained": 0}}
    second = copy.deepcopy(first)
    rows = [copy.deepcopy(one) for _ in range(2)]
    for row in rows:
        row["dispatch"]["frame_us"] = 3_000
    second["arrivals"].update(groups=2, covered=2, events=rows)
    assert arrival_watch.wave(first, second, plan, 2, 2, elapsed_s=.006, scope=scope) is None
    with pytest.raises(ValueError, match="dispatch timeline exceeds the HTTP wave"):
        arrival_watch.wave(first, second, plan, 2, 2, elapsed_s=.005, scope=scope)
