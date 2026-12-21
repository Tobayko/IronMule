"""Paired trial overlaps drained readers without accepting an unserved stream as a token."""

import threading

import pytest
from test_dispatch_drain import _group, _put, _run, _snapshot
from test_native_first import SCOPE_V6, _transport, _trial

from ironmule import arrival_policy
from ironmule_product import queue_arrivals
from ironmule_product.backend import MLXWorkerClient
from ironmule_product.errors import BackendUnavailable
from lab.portable_gpu import arrival_watch

SCOPE = {"runtime": dict(SCOPE_V6["runtime"], prefill_rendezvous="first-long-v1",
                         dual_dispatch=arrival_policy.DUAL)}


def _dual(monkeypatch, limit=0):
    monkeypatch.setenv("IRONMULE_MOE_DUAL", arrival_policy.DUAL)
    s = _trial(monkeypatch, limit=limit)
    s.plan["layout"].update(dual=True)
    return s


@pytest.mark.parametrize("limit", [0, 2])
def test_prestart_drained_but_only_measure_distinct_token_frames(monkeypatch, limit):
    s = _dual(monkeypatch, limit)
    before = _snapshot(s)
    group = _group(s, monkeypatch)
    size = len(group) + 1
    _put(s, "direct", 120)
    original = s.backend.complete_batch

    def send(requests, *, on_event, **kw):
        def frames(rid, event):
            s.clock += 10_000
            on_event(rid, {"request_id": rid, "type": "token", "token_id": 1, "text": "x",
                           "prompt_tokens": 1, "completion_tokens": 1})
            on_event(rid, event)
        return original(requests, on_event=frames, **kw)

    monkeypatch.setattr(s.backend, "complete_batch", send)
    order = _transport(monkeypatch, s)
    after = _run(s, group)
    assert order == ["send", *(["consumer"] * size), "read"]
    assert s._completed == size and not s._pending.unfinished_tasks and not s._active
    row, = after["arrivals"]["events"]
    dispatch = row["dispatch"]
    assert row["drained"] == 1 and dispatch["consumers"] == size
    assert dispatch["second_us"] == dispatch["frame_us"] + 10
    arrival_watch.snapshot(after, SCOPE, s.plan, size)
    arrival_watch.wave(before, after, s.plan, size, size, elapsed_s=.003, scope=SCOPE)


@pytest.mark.parametrize("fault", ["read", "twice", "missing", "send"])
def test_failed_drained_pair_has_no_leaks_or_receipt(monkeypatch, fault):
    s = _dual(monkeypatch)
    group = _group(s, monkeypatch)
    _put(s, "direct", 10)
    running = set(threading.enumerate())
    records = _transport(monkeypatch, s, fail=fault)
    after = _run(s, group)
    assert records.count("send") == 1 and not s._completed and s._failed == 2
    assert not s._pending.unfinished_tasks and not s._active
    assert not any(t.name == "ironmule-batch-stream" for t in set(threading.enumerate()) - running)
    with pytest.raises(ValueError):
        arrival_watch.snapshot(after, SCOPE, s.plan, 2)


def test_second_timestamp_never_counts_done_or_repeated_token(monkeypatch):
    s = _dual(monkeypatch)
    log = s._arrival_log
    log.begin(2, 16, s.clock)
    log.batch()
    log.sent()
    log.consumers_ready(2)
    for rid, token in [("a", True), ("a", True), ("b", False)]:
        s.clock += 1000
        log.first_frame(rid, token=token)
        assert not log.dispatch["second_us"]
    s.clock += 1000
    log.first_frame("b", token=True)
    assert log.dispatch["second_us"] == 4 and log._first_token_member is None
    log.begin(1, 16, s.clock)
    assert log.dispatch is None and log._first_token_member is None


def test_strategy_read_isolated_fresh_and_layout_bound(monkeypatch):
    s = _dual(monkeypatch)
    client = object.__new__(MLXWorkerClient)
    client._ready_payload = {"engine": {"ggml": {"strategy": s.plan}}, "unrelated": object()}
    view = client._trial_strategy()
    view["layout"]["short_bits"].clear()
    assert client._trial_strategy()["layout"]["short_bits"] == [0, 1, 2]
    client._ready_payload = None
    assert client._trial_strategy() == {}
    del s.plan["layout"]["dual"]
    with pytest.raises(BackendUnavailable):
        s._strategy_choice(1, 16)
    monkeypatch.delenv("IRONMULE_MOE_DISPATCH")
    assert not queue_arrivals.recording().dual
