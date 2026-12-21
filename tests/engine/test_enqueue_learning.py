"""Private queue clock, conditional waiting and independent replay across both orders."""
import copy
import queue
from types import SimpleNamespace

import pytest
from test_arrival_policy import MAP, attach
from test_paired_watch import _generation, archive  # noqa: F401
from test_product_group_scheduler import _request, _Session
from test_wave_policy import (
    BINARY,
    PARENT,
    RUNTIME,
    WINNER,
    _complete,
    _start,
    readings,
)

from ironmule import arrival_policy, evolution
from ironmule_product import queue_arrivals
from lab.portable_gpu import paired_watch

QUEUED = dict(RUNTIME, arrival_policy=arrival_policy.QUEUED)


def test_fifo_uses_actual_insertion_and_keeps_end_to_end_time(monkeypatch):
    monkeypatch.delenv("IRONMULE_GGML_REDUCTION_TRIAL", raising=False)
    monkeypatch.setenv("IRONMULE_MOE_ARRIVALS", arrival_policy.QUEUED)
    assert queue_arrivals.recording() is None
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    log = queue_arrivals.recording()
    fifo = log.pending(1)
    first, blocked = [_Session(_request(str(i)), None, submitted_ns=1_000_000) for i in range(2)]
    log.begin(3, 16, 1_500_000)

    def stamp():
        # This event is atomic with queue insertion. Consumers cannot take it yet.
        assert fifo.mutex.locked() and fifo.queue[0] is first
        return 3_900_001

    monkeypatch.setattr(queue_arrivals, "time", SimpleNamespace(monotonic_ns=stamp))
    fifo.put_nowait(first)
    with pytest.raises(queue.Full):
        fifo.put_nowait(blocked)
    assert blocked.enqueued_ns is None and first.submitted_ns == 1_000_000
    assert fifo.get_nowait() is first
    fifo.task_done()
    log.later([first])
    log.finish([None]*3, 0, 0)
    event, = log.snapshot()["events"]
    assert event["first_us"] == 2401
    assert not {"request_id", "submitted_ns", "enqueued_ns"} & event.keys()
    with pytest.raises(ValueError, match="timestamp"):
        log.later([blocked])
    monkeypatch.setenv("IRONMULE_MOE_ARRIVALS", arrival_policy.VERSION)
    old = queue_arrivals.recording()
    assert type(old.pending(1)) is queue.Queue
    old.begin(3, 16, 1_500_000)
    old.later([first])
    old.finish([None]*3, 0, 0)
    assert old.snapshot()["events"][0]["first_us"] == 0


def _observed():
    return dict(WINNER, arrival_orders=[[[3, 0, 600, 0, 2]], [[3, 0, 1700, 0, 2]]],
                fifo_controls=[{"A": [3], "AA": [3]}, {"A": [3], "AA": [3]}])


def test_candidate_only_depth_and_repetition_in_one_control_cannot_start_a_wait():
    row = _observed()
    row["fifo_controls"][1] = {"A": [3]*14, "AA": []}
    fit = arrival_policy.fit([row], PARENT, {}, queued=True)
    assert fit["control_workers"][1][1] == 1
    assert fit["gather_map"] == [0]*8
    prior = {"gather_map": MAP, "gather": 2}
    for order in row["arrival_orders"]:
        order[0] = [3, 2, 3100, 0, 2]
    assert arrival_policy.fit([row], PARENT, prior, queued=True)["gather_map"] == MAP
    row["fifo_controls"][1]["AA"] = [3]
    assert arrival_policy.fit([row], PARENT, prior, queued=True)["gather_map"][1] == 4
    row.update(status="veto", performance_regression=True)
    assert arrival_policy.fit([row], PARENT, prior, queued=True)["gather_map"] == [0]*8


@pytest.mark.parametrize("bad", [None, [], [{"A": [1], "AA": [3]}], [{"A": [3]}]*2,
                                 [{"A": [True], "AA": [3]}]*2, [{"A": [3], "AA": [3]*15}]*2])
def test_control_coverage_requires_two_distinct_workers_per_order(bad):
    with pytest.raises(ValueError, match="FIFO"):
        arrival_policy.fit([dict(_observed(), fifo_controls=bad)], PARENT, {}, queued=True)


def test_control_observations_reconstructed_from_workers_and_bound_to_new_search(archive):  # noqa: F811
    archive["scope"]["runtime"].update(QUEUED)
    data = _generation(archive, champion=False)
    for period in data["rounds"]:
        for arm in period["arms"]:
            readings(arm, miss=True)
            attach(arm, miss=True)
            for meta in [arm["before"], arm["after"],
                         *(w["worker"] for k in ("copy_waves", "quality_waves") for w in arm["result"][k])]:
                meta["arrivals"]["version"] = arrival_policy.QUEUED
    result = paired_watch.judge(data)
    assert result["passed"], result["reasons"]
    observed = result["observation"]
    assert observed["fifo_controls"] == _observed()["fifo_controls"]
    history = [{**WINNER, **observed}]
    champion = {"runtime": QUEUED, "hardware": {"cc": "8.6"}, "binary": dict.fromkeys(BINARY, "d"*64)}
    screen = _start(champion, PARENT, history)
    plan = _complete(screen, champion)
    assert plan["gather_map"] == MAP
    evolution.validate_screen(screen, plan, champion, history=history)
    wrong = copy.deepcopy(history)
    wrong[0]["fifo_controls"][0]["AA"].clear()
    with pytest.raises(ValueError, match="wave policy"):
        evolution.validate_screen(screen, plan, champion, history=wrong)
    stale = copy.deepcopy(data)
    stale["rounds"][0]["arms"][-1]["before"]["arrivals"]["version"] = arrival_policy.VERSION
    assert paired_watch.judge(stale)["status"] == "invalid"
    with pytest.raises(ValueError, match="incompatible FIFO"):
        arrival_policy.fit(history, PARENT, {})
