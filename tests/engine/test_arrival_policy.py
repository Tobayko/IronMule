"""Controlled FIFO traces and negative evidence tests. No measured GPU results."""
import copy
from types import SimpleNamespace

import pytest
from test_paired_watch import _generation, archive  # noqa: F401
from test_product_group_scheduler import (
    _LateJoinTransport,
    _request,
    _service,
    _Session,
    _Transport,
)
from test_wave_policy import (
    BINARY,
    PARENT,
    RUNTIME,
    WINNER,
    _complete,
    _start,
    readings,
)

from ironmule import arrival_policy, evolution, moe_codegen, ttft_policy
from ironmule_product import service as serving
from ironmule_product.queue_arrivals import ArrivalLog
from lab.portable_gpu import arrival_watch, paired_watch, trial_worker

PROTOCOL = dict(RUNTIME, arrival_policy=arrival_policy.VERSION)
MAP = [0, 2, 0, 0, 0, 0, 0, 0]


def event(depth, streamed=0, *, wait=0, added=0, gap=None):
    return {"depth": depth, "capacity": 16, "limit_ms": wait, "waited_us": 0 if not wait else 850,
                "joined": added, "streamed": streamed, "first_us": gap}


def trace(rows):
    return {"version": arrival_policy.VERSION, "groups": len(rows), "events": copy.deepcopy(rows[-16:]),
                "covered": sum(r["depth"]+r["joined"]+r["streamed"] for r in rows)}


def attach(arm, plan=None, *, miss=False):
    """Start warm, then simulate a late live join versus an early gathered join."""
    rows = [event(1)]
    arm["before"]["arrivals"] = trace(rows)
    waves = arm["result"]["copy_waves"] + arm["result"]["quality_waves"]
    for index, wave in enumerate(waves):
        width = wave["width"]
        if plan and width == 4 and index < 14:
            row = event(3, wait=2, added=1, gap=600)
        elif miss and index == 2:
            row = event(3, 1, gap=600)
        else:
            row = event(width)
        rows.append(row)
        wave["worker"]["arrivals"] = trace(rows)
    arm["after"]["arrivals"] = trace(rows)


def test_both_orders_and_actual_pairing_control_the_fit():
    fast, slow = [3, 0, 600, 0, 2], [7, 0, 2700, 0, 2]
    paired, one_sided = [1, 0, 700, 0, 0], [5, 0, 100, 0, 2]
    history = [dict(WINNER, arrival_orders=[[fast, slow, paired, one_sided], [fast, slow, paired]])]
    model = arrival_policy.fit(history, PARENT, {})
    assert model["gather_map"] == [0, 2, 0, 4, 0, 0, 0, 0]
    assert model["counts"][1][3] == [1, 0, 1]
    assert arrival_policy.fit([WINNER], PARENT, {})["gather_map"] == [0]*8
    failure = dict(WINNER, status="veto", champion=PARENT, arrival_orders=[[[3, 2, 1000, 1, 2]]]*2)
    assert arrival_policy.fit([*history, failure], PARENT, {})["gather_map"][1] == 0
    assert arrival_policy.fit([failure, dict(WINNER, status="revoked")], PARENT, {})["trials"] == 0
    with pytest.raises(ValueError, match="history"):
        arrival_policy.fit(history, "b"*64, {})
    for bad in ([3, 0, 5, True, 2], [2, 0, 300, 0, 2], [3, 2, 2100, 1, 2], [3, 0, 3, 1, 2]):
        with pytest.raises(ValueError, match="arrival"):
            arrival_policy.fit([dict(WINNER, arrival_orders=[[fast], [bad]])], PARENT, {})


def test_map_is_bound_to_measurements_and_native_marker():
    champion = {"runtime": PROTOCOL, "hardware": {"cc": "8.6"}, "binary": dict.fromkeys(BINARY, "d"*64)}
    history = [dict(WINNER, arrival_orders=[[[3, 0, 600, 0, 2]]]*2)]
    screen = _start(champion, PARENT, history)
    plan = _complete(screen, champion)
    assert plan["gather_map"] == MAP and plan["gather"] == 2
    assert moe_codegen._plan(plan) == plan
    evolution.validate_screen(screen, plan, champion, history=history)
    assert ttft_policy._key(plan) != ttft_policy._key(dict(plan, gather_map=MAP[::-1]))
    spoof = copy.deepcopy(screen)
    spoof["wave"]["arrival"]["counts"][0][1][0] += 1
    with pytest.raises(ValueError, match="wave policy"):
        evolution.validate_screen(spoof, plan, champion, history=history)
    with pytest.raises(ValueError, match="wave policy"):
        evolution.validate_screen(screen, plan, champion, history=[WINNER])
    for invalid in ([0]*8, MAP+[0], [False, *MAP[1:]], [4]*8, "2"):
        with pytest.raises(ValueError, match="wait map"):
            evolution.validate(dict(plan, gather_map=invalid))


def test_watcher_reconstructs_first_generation_opportunities_and_rejects_edits(archive):  # noqa: F811
    archive["scope"]["runtime"].update(PROTOCOL)
    data = _generation(archive, champion=False)
    for period in data["rounds"]:
        for arm in period["arms"]:
            readings(arm, miss=True)
            attach(arm, miss=True)
    result = paired_watch.judge(data)
    assert result["passed"], result["reasons"]
    assert result["observation"]["arrival_orders"] == [[[3, 0, 600, 0, 2]]]*2
    for fault in ("gap", "claimed", "extra", "prefix", "wrong warmup", "count", "version", "missing"):
        bad = copy.deepcopy(data)
        arm = bad["rounds"][0]["arms"][0 if fault == "prefix" else 1]
        worker = arm["result"]["copy_waves"][2]["worker"]
        log = worker["arrivals"]
        last = log["events"][-1]
        if fault == "gap":
            last["first_us"] = False
        elif fault == "claimed":
            last.update(joined=1, streamed=0)
        elif fault == "extra":
            last["streamed"] += 1
        elif fault == "prefix":
            log["events"][0]["capacity"] = 15
        elif fault == "wrong warmup":
            arm["before"]["arrivals"]["covered"] = 0
        elif fault == "count":
            log["covered"] += 1
        elif fault == "version":
            del bad["scope"]["runtime"]["arrival_policy"]
        else:
            del worker["arrivals"]
        assert paired_watch.judge(bad)["status"] == "invalid", fault


def test_watcher_checks_assigned_depth_elapsed_time_and_group_boundaries():
    plan = {"gather": 2, "gather_map": MAP}
    a = {"arrivals": trace([]), "admission": {"waits": 0, "joins": 0}}
    b = {"arrivals": trace([event(3, added=1, wait=2, gap=600)]), "admission": {"waits": 1, "joins": 1}}
    assert arrival_watch.wave(a, b, plan, 4, 0, elapsed_s=.1) == [3, 2, 600, 1, 0]
    for mutation in ({"waited_us": 2001}, {"limit_ms": 0}, {"first_us": 900}, {"depth": 1, "streamed": 2}):
        changed = copy.deepcopy(b)
        changed["arrivals"]["events"][0].update(mutation)
        with pytest.raises(ValueError, match="FIFO"):
            arrival_watch.wave(a, changed, plan, 4, 0, elapsed_s=.1)
    with pytest.raises(ValueError, match="counts"):
        arrival_watch.wave(a, dict(b, admission=a["admission"]), plan, 4, 0, elapsed_s=.1)
    assert arrival_watch.wave(a, dict(a, arrivals=trace([event(1), event(1)])), plan, 2, 2, elapsed_s=.1) is None


def _scheduler(monkeypatch):
    server = _service(_Transport())
    server.backend.engine_configuration = "ggml"
    server.backend.batch_capacity = 16
    server.backend.ready_payload = {"engine": {"ggml": {"strategy": {"gather": 2, "gather_map": MAP}}}}
    for key in ("IRONMULE_GGML_REDUCTION_TRIAL", "IRONMULE_ARGMAX"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("IRONMULE_MOE_GATHER", "2")
    server._arrival_log = ArrivalLog()
    ticks = [1_000_000_000]
    monkeypatch.setattr(serving, "time", SimpleNamespace(monotonic_ns=lambda: ticks[0]))
    return server, ticks


@pytest.mark.parametrize("block", ["none", "deadline", "queue", "checker", "cancel", "closed", "refused", "late"])
def test_scheduler_rechecks_deadlines_cancellation_and_fifo(monkeypatch, block):
    server, clock = _scheduler(monkeypatch)
    first, second, third, fourth, fifth = [_Session(_request(str(i)), None) for i in range(5)]
    server._pending.put(second)
    server._pending.put(third)
    if block == "deadline":
        third.deadline = 1.0005
    if block == "closed":
        server._closed.set()
    get = server._pending.get
    waits = []

    def retrieve(blocking=True, timeout=None, **kwargs):
        if timeout is None:
            return get(kwargs.get("block", blocking))
        waits.append(timeout)
        clock[0] += 2_100_000 if block == "queue" else 600_000
        if block == "cancel":
            first.cancelled.set()
        if block == "late":
            fourth.deadline = 1.0001
        fourth.submitted_ns = clock[0]
        server._pending.put(fourth)
        server._pending.put(fifth)
        return get(False)

    calls = []

    def allowed(requests):
        calls.append(len(requests))
        if len(calls) == 2 and block == "checker":
            clock[0] += 2_000_000
        return not (len(calls) == 2 and block == "refused")

    monkeypatch.setattr(server._pending, "get", retrieve)
    monkeypatch.setattr(server.backend, "can_batch_requests", allowed)
    # An unassigned singleton must not consume the pending partner.
    assert server._strategy_gather(1, 16) == 0
    group = server._group_for(first)
    assert group == ([first, second, third, fourth] if block == "none" else [first, second, third])
    if block == "closed":
        assert not waits
        return
    monkeypatch.setattr(server._pending, "get", get)
    assert waits == ([.0005] if block == "deadline" else [.002])
    assert getattr(server, "_strategy_joins", 0) == int(block == "none")
    if block != "none":
        assert server._next_session() is fourth
    assert server._next_session() is fifth
    for _ in range(4):
        server._pending.task_done()
    assert not server._pending.unfinished_tasks


def test_wait_for_final_scheduler_accounting_before_reporting(monkeypatch):
    states = iter([{"requests": {"completed": 2, "failed": 0, "cancelled": 0}, "arrivals": {"covered": n}}
                   for n in (1, 2)])
    monkeypatch.setattr(trial_worker, "snapshot", lambda _: next(states))
    assert trial_worker.after_wave("loopback", 2, float("inf"))["arrivals"]["covered"] == 2


def test_no_training_on_regressed_wait_and_bound_to_eight_local_trials():
    def row(example, regression=False):
        return dict(WINNER, status="veto", performance_regression=regression, arrival_orders=[[example]]*2)

    active = {"gather": 2, "gather_map": MAP}
    caught = [3, 2, 900, 1, 0]
    too_late = [3, 2, 2300, 0, 2]
    assert arrival_policy.fit([row(caught, True)], PARENT, active)["gather_map"] == [0]*8
    assert arrival_policy.fit([row(too_late)], PARENT, active)["gather_map"][1] == 4
    assert arrival_policy.fit([row(too_late, True)], PARENT, active)["gather_map"][1] == 0
    assert arrival_policy.fit([row([3, 2, 1900, 0, 2])], PARENT, active)["gather_map"][1] == 0
    fit = arrival_policy.fit([row(too_late)]+[row(caught)]*8, PARENT, active)
    assert fit["trials"] == 8 and fit["counts"][0][1] == [8, 8, 8] and fit["gather_map"] == MAP
    assert arrival_policy.fit([WINNER], PARENT, active)["gather_map"] == MAP
    for bad in ([], (*MAP,), [True]*8, None):
        with pytest.raises(ValueError, match="wait map"):
            arrival_policy.fit([WINNER], PARENT, dict(active, gather_map=bad))


def test_isolated_groups_and_triples_cannot_invent_pairing_opportunities():
    a = {"arrivals": trace([])}
    split = {"arrivals": trace([event(1), event(1)])}
    with pytest.raises(ValueError, match="groups"):
        arrival_watch.wave(a, split, {}, 2, 0, elapsed_s=.2)
    b = {"arrivals": trace([event(3, 1, gap=400)]), "prefill": {"moe_triples": 1}}
    assert arrival_watch.wave(a, b, {"triple": 1}, 4, 1, elapsed_s=.2) is None
    b["arrivals"] = trace([event(2), event(2)])
    with pytest.raises(ValueError, match="groups"):
        arrival_watch.wave(a, b, {"triple": 1}, 4, 1, elapsed_s=.2)
    b["arrivals"] = trace([event(3), event(2)])
    assert arrival_watch.wave(a, b, {"triple": 1}, 5, 0, elapsed_s=.2) is None


def test_ring_continuity_and_timing_bounds_survive_rollover():
    old = [event(1)]*16
    new = [event(1, 1, gap=2500)]
    a = {"arrivals": trace(old)}
    b = {"arrivals": trace(old + new)}
    assert arrival_watch.wave(a, b, {}, 2, 2, elapsed_s=.003) == [1, 0, 2500, 0, 2]
    with pytest.raises(ValueError, match="timing"):
        arrival_watch.wave(a, b, {}, 2, 2, elapsed_s=.002)
    b["arrivals"]["events"][0] = event(2)
    with pytest.raises(ValueError, match="changed"):
        arrival_watch.wave(a, b, {}, 2, 2, elapsed_s=.003)
    a = {"arrivals": trace([]), "admission": {"waits": 0, "joins": 0}}
    b = {"arrivals": trace([event(1, wait=2), event(1, wait=2)]), "admission": {"waits": 2, "joins": 0}}
    with pytest.raises(ValueError, match="timing"):
        arrival_watch.wave(a, b, {"gather": 2}, 2, 2, elapsed_s=.001)


def test_unserved_streams_reenter_fifo_without_counting_as_observations():
    backend = _LateJoinTransport(reuses_slots=True)
    backend.batch_capacity = 16
    server = _service(backend)
    server._arrival_log = ArrivalLog()
    first, second, waiting, behind = [_Session(_request(str(i)), None) for i in range(4)]
    server._pending.put(second)
    first_group = server._group_for(first)
    assert first_group == [first, second]
    server._pending.put(waiting)
    server._pending.put(behind)
    server._perform_batch(first_group)
    server._arrival_log.finish(first_group, 0, 0)
    assert server._arrival_log.snapshot() == trace([event(2)])
    assert list(server._carry) == [waiting, behind]
    second_group = server._group_for(server._next_session())
    assert second_group == [waiting, behind]
    server._perform_batch(second_group)
    server._arrival_log.finish(second_group, 0, 0)
    assert server._arrival_log.snapshot() == trace([event(2), event(2)])
    assert server._completed == 4 and not server._carry
    for _ in range(3):
        server._pending.task_done()
    assert not server._pending.unfinished_tasks
