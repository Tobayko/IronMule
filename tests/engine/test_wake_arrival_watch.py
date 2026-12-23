"""Replay bounded FIFO wake receipts without granting credit for ordinary polls."""
from copy import deepcopy

import pytest
from test_paired_watch import archive  # noqa: F401
from test_short_wave_watch import _trial

from ironmule import arrival_policy, mixed_policy, wave_policy
from lab.portable_gpu import arrival_watch, profile_watch, wave_watch

WAKE_COSTS = [[8, 0, 0, 66562], [32, 1, 0, 126803], [8, 1, 0, 17068]]


@pytest.fixture
def scope():
    device = "a" * 64
    return {
        "hardware": {"gpu": "NVIDIA RTX A6000", "cc": "8.6", "device_sha256": device},
        "strategy": {"stripe": 8, "tile": 0, "rows": 2, "burst": 0, "triple": 0, "packed": 0,
                     "ordered": 0, "gather": 0, "graph": 0},
        "runtime": {
            "arrival_policy": arrival_policy.DRAIN, "wave_policy": wave_policy.VERSION,
            "mixed_policy": mixed_policy.VERSION, "fifo_wake": "fifo-wake-v1", "short_wave": "short-first-v1",
            "wake_costs": WAKE_COSTS,
            "profile_mmq": {"version": "j8-j16-wake-v1", "panel": "7" * 64, "device": device,
                            "header": profile_watch.HEADER, "build": profile_watch.BUILD},
            "profile_pair": {"panel": "8" * 64, "build": profile_watch.PAIR_BUILD},
        },
    }


def _row():
    return {"depth": 1, "capacity": 16, "joined": 0, "limit_ms": 0, "waited_us": 0,
            "drained": 0, "scan_us": None, "drain_us": None, "drain_gaps_us": [],
            "streamed": 3, "first_us": 201,
            "wake": {"sent_us": 200, "frame_us": 500, "joins": [[201, 1], [500, 2]]}}


def _state(rows):
    return {"arrivals": {
        "events": [deepcopy(r) for r in rows[-16:]], "version": arrival_policy.DRAIN, "groups": len(rows),
        "covered": sum(r["depth"] + r["drained"] + r["joined"] + r["streamed"] for r in rows),
        "drained": sum(r["drained"] for r in rows), "drain_checks": sum(r["scan_us"] is not None for r in rows),
    }}


def _check(scope, *rows, elapsed=.001):
    plan = scope["strategy"]
    current = _state(rows)
    count = current["arrivals"]["covered"]
    arrival_watch.snapshot(current, scope, plan, count)
    arrival_watch.wave(_state([]), current, plan, count, count, elapsed_s=elapsed, scope=scope)


@pytest.mark.parametrize("burst", [0, 1])
def test_candidate_and_g1_controls_across_startup_copy_mixed_and_rolling_history(archive, burst):  # noqa: F811
    data = _trial(archive, burst)
    for identity in (data["scope"], data["champion"]):
        identity["runtime"]["fifo_wake"] = "fifo-wake-v1"
        identity["runtime"]["wake_costs"] = WAKE_COSTS
        identity["runtime"]["profile_mmq"]["version"] = "j8-j16-wake-v1"
    for period in data["rounds"]:
        for arm in period["arms"]:
            candidate = arm["name"] == "B"
            target = data["scope" if candidate else "champion"]
            plan = target.get("strategy")
            before = arm["before"]
            if candidate:
                waves = arm["result"]["copy_waves"] + arm["result"]["quality_waves"]
                for state in [before, *(w["worker"] for w in waves), arm["after"]]:
                    trace = state["arrivals"]
                    for i, row in enumerate(trace["events"], start=trace["groups"] - len(trace["events"])):
                        if i == 1:  # first copy pair arrived in two batches
                            row.update(depth=1, streamed=1, first_us=750)
                        prefix = row["depth"] + row["drained"]
                        writes = [[900, row["streamed"]]] if row["streamed"] else []
                        row["wake"] = None if prefix == 16 else {"sent_us": 800, "frame_us": 1000, "joins": writes}
            arrival_watch.snapshot(before, target, plan or {}, before["requests"]["completed"])
            # The wave checker receives the candidate scope even for A and AA.
            wave_watch.check(arm, data["scope"], plan)


def test_empty_notification_list_regular_poll_and_ties_are_valid(scope):
    row = _row()
    row["wake"]["joins"] = []
    row["first_us"] = 700  # first join came from a later ordinary poll
    _check(scope, row)
    row["first_us"] = 0
    row["wake"] = {"sent_us": 0, "frame_us": 0, "joins": [[0, 1], [0, 1]]}
    _check(scope, row)


def test_full_capacity_after_locked_drain_has_no_listener(scope):
    scope["strategy"]["burst"] = 1
    row = dict(_row(), depth=14, drained=2, first_us=100, streamed=0,
               drain_gaps_us=[100, 120], scan_us=130, drain_us=150, wake=None)
    _check(scope, row)
    row["wake"] = {"sent_us": 160, "frame_us": 180, "joins": []}
    with pytest.raises(ValueError, match="full dispatch"):
        _check(scope, row)
    row.update(depth=13, drain_us=161)
    with pytest.raises(ValueError, match="command timing"):
        _check(scope, row)


@pytest.mark.parametrize("marker", [
    None, {}, [], {"sent_us": 200, "frame_us": 500}, {"sent_us": 200, "frame_us": 500, "joins": [], "extra": 0},
    *({"sent_us": n, "frame_us": 500, "joins": []} for n in (-1, True, 200., 501)),
    *({"sent_us": 0, "frame_us": n, "joins": []} for n in (False, 500., 2**53)),
    *({"sent_us": 200, "frame_us": 500, "joins": joins} for joins in (
        None, {}, [[201]], [[201, 1, 0]], [(201, 1)], [[201, True]], [[201., 1]], [[201, 1.]],
        [[201, 0]], [[201, -1]], [[201, 4]], [[201, 2], [300, 2]], [[200, 1]], [[501, 1]], [[300, 1], [299, 2]],
    )),
])
def test_reject_invalid_or_impossible_receipts(scope, marker):
    with pytest.raises(ValueError, match="FIFO wake"):
        _check(scope, dict(_row(), wake=marker))


def test_writes_must_follow_sent_even_when_the_enqueue_is_earlier(scope):
    row = _row()
    row["first_us"] = 50
    row["wake"]["joins"] = [[199, 1]]
    with pytest.raises(ValueError, match="stream write"):
        _check(scope, row)


def test_group_timelines_are_disjoint_and_rounded_up_once_each(scope):
    first, second = _row(), _row()
    second["wake"]["frame_us"] = 501
    _check(scope, first, second)
    second["wake"]["frame_us"] = 502
    with pytest.raises(ValueError, match="HTTP wave"):
        _check(scope, first, second)
    first["wake"]["frame_us"] = 1001
    with pytest.raises(ValueError, match="HTTP wave"):
        _check(scope, first)


def test_cannot_rewrite_notification_history_as_a_poll(scope):
    earlier = _state([_row()] * 16)
    current = _state([_row()] * 17)
    current["arrivals"]["events"][0]["wake"]["joins"] = []
    with pytest.raises(ValueError, match="changed after"):
        arrival_watch.wave(earlier, current, scope["strategy"], 4, 4, elapsed_s=.001, scope=scope)


@pytest.mark.parametrize("field", [
    "fifo_wake", "wake_costs", "short_wave", "profile_mmq", "profile_pair", "arrival_policy", "wave_policy", "mixed_policy",
])
def test_unbound_wake_rejected_even_on_a_valid_event(scope, field):
    del scope["runtime"][field]
    with pytest.raises(ValueError):
        _check(scope, _row())


@pytest.mark.parametrize("other", [
    "stream_dispatch", "dual_dispatch", "prefill_rendezvous", "parity_dispatch", "partial_dispatch",
    "packet_dispatch", "early_dispatch", "late_pair_dispatch", "cold_handoff",
])
def test_no_other_admission_protocol_allowed(scope, other):
    scope["runtime"][other] = None
    with pytest.raises(ValueError):
        _check(scope, _row())


@pytest.mark.parametrize("damage", ["paid", "wait", "ordered", "old_j8", "old_j16", "version", "scope",
                                    "strategy", "typed", "control", "candidate", "g1"])
def test_no_cross_arm_or_prior_receipts_and_no_wait(scope, damage):
    state = _state([_row()])
    plan = scope["strategy"]
    runtime = scope["runtime"]
    if damage == "paid":
        state["admission"] = {"limit_ms": 0, "waits": 1, "joins": 1}
    elif damage == "wait":
        plan["gather"] = 2
    elif damage == "ordered":
        plan["ordered"] = 1
    elif damage == "old_j8":
        runtime["profile_mmq"]["panel"] = "54c19483cda6b36e523b3b1a6a9e4f242821be008bbc4c76747e8fed6ff7997b"
    elif damage == "old_j16":
        runtime["profile_pair"]["panel"] = "37ad9962c9884fef2523b1641cee6eb5b0b2d95702312602409a69d5c9e793e8"
    elif damage == "version":
        runtime["profile_mmq"]["version"] = profile_watch.SHORT_VERSION
    elif damage == "scope":
        runtime["fifo_wake"] = "fifo-wake-v2"
    elif damage == "strategy":
        plan = dict(plan, stripe=32)
    elif damage == "typed":
        plan = dict(plan, packed=False)
    elif damage == "candidate":
        del state["arrivals"]["events"][0]["wake"]
    elif damage == "control":
        plan = {}
    elif damage == "g1":
        del scope["strategy"]
        plan = {}
    with pytest.raises(ValueError):
        arrival_watch.snapshot(state, scope, plan, 4)
