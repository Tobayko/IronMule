"""Regrade synthetic short-first archives, including both fresh G1 controls."""
from copy import deepcopy

import pytest
from test_paired_watch import archive  # noqa: F401
from test_profile_watch import _regroup_trial

from ironmule import mixed_policy, ttft_feedback, ttft_policy
from lab.portable_gpu import paired_watch, profile_watch

FIELD = profile_watch.SHORT_FIELD


def _trial(fixture, burst=0, *, wake_costs=None, before=False):
    data = _regroup_trial(fixture, counts=(0, 0))
    for identity in (data["scope"], data["champion"]):
        runtime = identity["runtime"]
        runtime.update(short_wave=profile_watch.SHORT_WAVE, mixed_policy=mixed_policy.VERSION,
                       ttft_feedback=ttft_feedback.VERSION, panel_feedback=ttft_feedback.PANELS)
        runtime["profile_mmq"]["version"] = profile_watch.SHORT_VERSION
        if before:
            runtime.update(before_send=profile_watch.BEFORE)
            runtime["profile_mmq"]["version"] = profile_watch.BEFORE_VERSION
        if wake_costs is not None:
            runtime.update(fifo_wake=profile_watch.FIFO_WAKE, wake_costs=deepcopy(wake_costs))
            runtime["profile_mmq"]["version"] = profile_watch.WAKE_VERSION
    active = "6" * 64
    history = [dict(active=active, status="passed", champion="original", at_ns=1,
                    shape=data["champion"]["shape"], control_spread=0., performance_regression=False)]
    screen = ttft_policy.start(data["champion"], [], protocol=ttft_policy.POOLED, active=active, history=history)
    preferred = dict(data["scope"]["strategy"], burst=burst)
    while (plan := ttft_policy.next_plan(screen)) is not None:
        sample = deepcopy(data["confirmation"])
        sample["bursts"] = 4 * plan["burst"]
        first = (10, 20) if plan == preferred else (30, 40) if plan["stripe"] else (40, 30)
        sample["short_wave"] = [[26, first[0], 95], [55, first[1], 100]]
        screen["rows"].append({"plan": plan, "sample": sample})
    assert ttft_policy.winner(screen) == preferred
    data["scope"]["strategy"] = preferred
    data.update(screen=screen, watch_history=history,
                confirmation=deepcopy(next(r["sample"] for r in screen["rows"] if r["plan"] == preferred)))
    for period in data["rounds"]:
        for arm in period["arms"]:
            first, last = arm["result"]["quality_waves"]
            times = {"A": (24, 40), "AA": (31, 35), "B": (34, 24)}[arm["name"]]
            for r, length, ttft in zip(last["requests"], (55, 26), times, strict=True):
                r.update(prompt_tokens=length, total_tokens=length + r["completion_tokens"], ttft_ms=ttft)
            if arm["name"] != "B":
                continue
            for state in [arm["before"], *(w["worker"] for w in arm["result"]["copy_waves"]),
                          first["worker"], last["worker"]]:
                state["strategy"] = preferred
                pf = state["prefill"]
                pf[FIELD] = int(state is last["worker"])
                if not burst:
                    del pf["profile_pair_regroups"], pf["moe_bursts"]
                    trace = state["arrivals"]
                    trace["drain_checks"] = trace["drained"] = 0
                    for event in trace["events"]:
                        event.update(scan_us=None, drain_us=None, depth=event["depth"] + event["drained"],
                                     drained=0, drain_gaps_us=[])
            # One request was streamed to the worker before its first poll.
            last["worker"]["arrivals"]["events"][-1].update(depth=1, streamed=1, first_us=500)
            arm["after"] = deepcopy(last["worker"])
    return data


def _candidate(data, order):
    return next(arm for arm in data["rounds"][order]["arms"] if arm["name"] == "B")


@pytest.fixture(scope="module")
def _templates():
    return {}


@pytest.fixture
def trial(archive, _templates):  # noqa: F811
    # Build each complete direct search once and isolate all subsequent edits.
    def build(burst=0):
        if burst not in _templates:
            _templates[burst] = _trial(archive, burst)
        return deepcopy(_templates[burst])
    return build


@pytest.mark.parametrize("burst", [0, 1])
def test_streamed_short_wave_and_fresh_g1_controls(trial, burst):
    data = trial(burst)
    assert profile_watch.short_deltas(data) == [[0, 1], [0, 1]]
    verdict = paired_watch.judge(data)
    assert verdict["status"] == "passed", verdict
    for order in verdict["rounds"]:
        times = order["short_wave"]
        assert times["B"] == {"26": 24, "55": 34, "median": 29, "max": 34}
        assert times["A"]["median"] == 32 and times["AA"]["max"] == 35


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize(("times", "reason"), [
    ((34, 30), "median TTFT"), ((34, 31), "median TTFT"), ((36, 24), "maximum TTFT"),
    ((24, 25), "shorter prompt"), ((24, 24), "shorter prompt"), ((35, 24), None),
])
def test_aggregate_can_hide_the_worse_tail(trial, order, times, reason):
    data = trial()
    for row, value in zip(_candidate(data, order)["result"]["quality_waves"][-1]["requests"], times, strict=True):
        row["ttft_ms"] = value
    verdict = paired_watch.judge(data)
    if reason is None:
        assert verdict["passed"]
    else:
        assert verdict["status"] == "veto" and len(verdict["reasons"]) == 1
        assert reason in verdict["reasons"][0] and verdict["reasons"][0].startswith(",".join(paired_watch.ORDERS[order]))
        assert verdict["observation"]["performance_regression"] == (sum(times) > 64 or max(times) > 35)


@pytest.mark.parametrize("order", [0, 1])
def test_prior_two_in_sixteen_cannot_cover_inactive_final_two(trial, order):
    data = trial()
    first, last = _candidate(data, order)["result"]["quality_waves"]
    first["worker"]["prefill"][FIELD] = 1
    for state in (first["worker"], last["worker"], _candidate(data, order)["after"]):
        state["arrivals"]["events"][-1 if state is first["worker"] else -2].update(
            depth=2, streamed=6 if not order else 14, first_us=700)
    assert profile_watch.short_deltas(data)[order] == [1, 0]
    verdict = paired_watch.judge(data)
    assert verdict["status"] == "veto" and "inactive short-first" in verdict["reasons"][0]


@pytest.mark.parametrize("damage", [
    "warmup", "copy", "negative", "float", "bool", "overflow", "twice", "control", "changed", "missing",
    "extra", "removed", "swap", "legacy", "stale_j8", "stale_j16", "plan", "scope", "widened", "decrease",
    "confirmation", "late_confirmation", "first_order", "second_order",
])
def test_short_first_requires_bound_evidence(trial, damage):
    data = trial()
    b, a, _ = data["rounds"][1]["arms"]
    first, last = b["result"]["quality_waves"]
    pf = last["worker"]["prefill"]
    if damage == "warmup":
        b["before"]["prefill"][FIELD] = 1
    elif damage == "copy":
        b["result"]["copy_waves"][0]["worker"]["prefill"][FIELD] = 1
    elif damage in ("negative", "float", "bool", "overflow", "twice"):
        pf[FIELD] = {"negative": -1, "float": 1., "bool": True, "overflow": 2**63, "twice": 2}[damage]
    elif damage == "control":
        a["result"]["quality_waves"][0]["worker"]["prefill"][FIELD] = 0
    elif damage == "changed":
        b["after"]["prefill"][FIELD] = 2
    elif damage == "missing":
        del pf[FIELD]
    elif damage == "extra":
        pf[FIELD + "_shadow"] = 1
    elif damage == "plan":
        data["scope"]["strategy"]["ordered"] = 1
    elif damage == "scope":
        del data["champion"]["runtime"]["short_wave"]
    elif damage in ("removed", "swap", "legacy", "stale_j8", "stale_j16"):
        for scope in (data["scope"], data["champion"]):
            runtime = scope["runtime"]
            if damage == "removed":
                del runtime["short_wave"]
            elif damage == "swap":
                runtime["short_wave"] = "unbound"
            elif damage == "legacy":
                runtime["profile_mmq"]["version"] = profile_watch.VERSION
            elif damage == "stale_j8":
                runtime["profile_mmq"]["panel"] = profile_watch.V25[0]
            else:
                runtime["profile_pair"]["panel"] = profile_watch.V25[1]
    elif damage in ("widened", "decrease"):
        first["worker"]["prefill"][FIELD] = 1
        if damage == "decrease":
            pf[FIELD] = 0
            for state in (first["worker"], last["worker"]):
                state["arrivals"]["events"][-1 if state is first["worker"] else -2].update(
                    depth=2, streamed=14, first_us=700)
    elif damage == "confirmation":
        del data["confirmation"]["short_wave"]
    elif damage == "late_confirmation":
        data["confirmation"]["short_wave"][0][1] = 30
    elif damage in ("first_order", "second_order"):
        period = data["rounds"][int(damage == "second_order")]
        for arm in period["arms"]:
            record = arm["result"]["quality_waves"][-1]["requests"][1]
            record.update(prompt_tokens=27, total_tokens=27 + record["completion_tokens"])
    if damage != "changed":
        b["after"] = deepcopy(last["worker"])
    verdict = paired_watch.judge(data)
    assert verdict["status"] == "invalid" and "records" not in verdict


def test_disjoint_admissions_and_pairs_required():
    def event(depth, streamed=0):
        return dict(depth=depth, streamed=streamed, joined=0)

    check = profile_watch._short_feasible
    assert not check([event(1), event(1)], [55, 26], 0, 0, 0, 1)
    assert not check([event(2, 2)], [55, 55, 26, 26], 1, 52, 0, 1)
    assert check([event(1, 3)], [55, 26, 26, 26], 1, 52, 0, 1)
    # A single group cannot start with both two and seven jobs.
    lengths = [26, 55, 31, 31, 31, 31, 55, 55, 30]
    assert not check([event(2, 7)], lengths, 3, 234, 1, 1)
    assert check([event(1, 1), event(7)], lengths, 3, 234, 1, 1)
