"""Private CUDA trial stream ordering. The backend protocol here carries synthetic frames."""

import copy
import threading

import pytest
from test_dispatch_drain import SCOPE, _group, _put, _run, _setup, _snapshot
from test_product_batch_protocol import _request, _spec

from ironmule import arrival_policy, layout_policy, mixed_policy
from ironmule_product import queue_arrivals
from ironmule_product.backend import MLXWorkerClient
from ironmule_product.errors import BackendUnavailable
from lab.portable_gpu import arrival_watch

SCOPE_V6 = {"runtime": dict(SCOPE["runtime"], stream_dispatch=arrival_policy.NATIVE_FIRST,
                            mixed_cuda=layout_policy.SHORT_CUDA, mixed_lead=mixed_policy.SPLIT,
                            group_equal_prompts=True)}


def _trial(monkeypatch, *, limit=0):
    monkeypatch.setenv("IRONMULE_MOE_DISPATCH", arrival_policy.NATIVE_FIRST)
    s = _setup(monkeypatch, limit=limit)
    s.plan.update(layout={"short_bits": [0, 1, 2]})
    assert s._arrival_log.native_first
    return s


def _transport(monkeypatch, s, *, fail=None):
    original = s.backend.complete_batch
    records = []
    start = threading.Thread.start

    def observe(thread):
        if thread.name == "ironmule-batch-stream":
            records.append("consumer")
            s.clock += 50_000
        return start(thread)

    def invoke(requests, *, on_dispatched=None, **kw):
        records.append("send")
        if fail == "send":
            raise BackendUnavailable("send")
        s.clock += 10_000
        if on_dispatched is not None and fail != "missing":
            on_dispatched()
            if fail == "twice":
                on_dispatched()
        if fail == "read":
            raise BackendUnavailable("read")
        s.clock += 20_000
        records.append("read")
        return original(requests, **kw)

    monkeypatch.setattr(threading.Thread, "start", observe)
    monkeypatch.setattr(s.backend, "complete_batch", invoke)
    return records


@pytest.mark.parametrize("limit", [0, 2])
def test_command_before_consumers_preserves_direct_suffix(monkeypatch, limit):
    s = _trial(monkeypatch, limit=limit)
    before = _snapshot(s)
    group = _group(s, monkeypatch)
    n = len(group)
    _put(s, "direct", 120)
    order = _transport(monkeypatch, s)
    after = _run(s, group)
    assert order == ["send", *(["consumer"] * n), "read", "consumer"]
    assert s._completed == n + 1 and not s._failed and not s._pending.unfinished_tasks
    assert not s._active and not s._carry and [i.request.request_id for i in group] == s.backend.batch_calls[0]
    row, = after["arrivals"]["events"]
    offset = 120 + 650 * int(bool(limit))
    assert row["drained"] == 1 and row["scan_us"] == offset
    assert row["dispatch"] == {
        "batch_us": offset, "sent_us": offset+10, "ready_us": offset+10+50*n,
        "frame_us": offset+30+50*n, "consumers": n,
    }
    arrival_watch.snapshot(after, SCOPE_V6, s.plan, n+1)
    arrival_watch.wave(before, after, s.plan, n+1, n+1, elapsed_s=.002, scope=SCOPE_V6)
    with pytest.raises(ValueError):
        arrival_watch.snapshot(after, SCOPE, s.plan, n+1)
    with pytest.raises(ValueError, match="timeline"):
        arrival_watch.wave(before, after, s.plan, n+1, n+1, elapsed_s=(offset+20)/1e6, scope=SCOPE_V6)
    for fault in ({"consumers": n+1}, {"ready_us": offset}, {"sent_us": offset-1}, {"frame_us": True},
                  {"frame_us": -1}, {"batch_us": offset+1}, {"extra": 0}):
        bad = copy.deepcopy(after)
        bad["arrivals"]["events"][0]["dispatch"].update(fault)
        with pytest.raises(ValueError):
            arrival_watch.snapshot(bad, SCOPE_V6, s.plan, n+1)


@pytest.mark.parametrize("fail", ["send", "read", "twice", "missing"])
def test_failed_dispatch_never_replays_or_keeps_a_consumer(monkeypatch, fail):
    s = _trial(monkeypatch)
    group = _group(s, monkeypatch)
    _put(s, "direct", 10)
    running = set(threading.enumerate())
    records = _transport(monkeypatch, s, fail=fail)
    after = _run(s, group)
    assert records.count("send") == 1
    assert not s._completed and s._failed == 2 and not s._pending.unfinished_tasks
    assert not s._active and not s._carry
    assert not any(t.name == "ironmule-batch-stream" for t in set(threading.enumerate()) - running)
    with pytest.raises(ValueError):
        arrival_watch.snapshot(after, SCOPE_V6, s.plan, 2)


@pytest.mark.parametrize("mode", ["no_env", "old", "override", "argmax_off", "no_layout", "replay"])
def test_control_and_unbound_modes_keep_old_order(monkeypatch, mode):
    s = _trial(monkeypatch)
    if mode == "no_env":
        monkeypatch.delenv("IRONMULE_MOE_DISPATCH")
    if mode == "old":
        monkeypatch.setenv("IRONMULE_MOE_ARRIVALS", arrival_policy.QUEUED)
    if mode == "argmax_off":
        monkeypatch.setenv("IRONMULE_ARGMAX", "0")
    if mode == "no_layout":
        s.plan.pop("layout")
    s._arrival_log = queue_arrivals.recording()
    _put(s, "first")
    first = s._pending.get_nowait()
    if mode == "replay":
        first.replay = {"window": 2}
    group = s._group_for(first, width=8 if mode == "override" else None)
    order = _transport(monkeypatch, s)
    after = _run(s, group)
    assert order == ["consumer", "send", "read"]
    assert "dispatch" not in after["arrivals"]["events"][0]


@pytest.mark.parametrize("fault", ["send", "callback", "none"])
def test_real_transport_only_calls_hook_after_successful_command(monkeypatch, fault):
    client = MLXWorkerClient(_spec(), execution_variant="current_engine", engine_configuration="current_profile")
    monkeypatch.setattr(MLXWorkerClient, "ready", property(lambda self: True))
    calls = []

    def send(command, deadline):
        calls.append(command["type"])
        if fault == "send":
            raise BackendUnavailable("send")

    def ready():
        calls.append("callback")
        if fault == "callback":
            raise RuntimeError("consumer startup failed")

    def read(*args, **kwargs):
        calls.append("read")
        raise BackendUnavailable("read")

    monkeypatch.setattr(client, "_send", send)
    monkeypatch.setattr(client, "_read_progress", read)
    monkeypatch.setattr(client, "_mark_unusable", lambda: calls.append("retired"))
    with pytest.raises(RuntimeError if fault == "callback" else BackendUnavailable):
        client.complete_batch([_request("one")], on_dispatched=ready)
    assert calls[0] == "generate_batch" and not client._stream_active
    assert calls.count("callback") == int(fault != "send")
    assert calls.count("read") == int(fault == "none")
    if fault != "send":
        assert calls[-1] == "retired"
