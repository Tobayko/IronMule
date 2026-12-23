"""Model-free FIFO arrivals through the service, client and Linux selector."""
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest
from test_dispatch_drain import _run, _setup

from ironmule_product import backend, queue_arrivals
from ironmule_product.ggml_bridge import _PAIR_MODEL
from ironmule_product.service import _Session
from ironmule_product.types import GenerationRequest, ModelSpec
from lab.portable_gpu import arrival_watch


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.setenv("IRONMULE_PROFILE_WAKE", "fifo-wake-v1")
    monkeypatch.setenv("IRONMULE_PROFILE_SHORT", "short-first-v1")
    monkeypatch.setenv("IRONMULE_MOE_ORDERED", "0")
    monkeypatch.setenv("IRONMULE_TRIAL_GROUP_PREFILL", "1")
    s = _setup(monkeypatch)
    spec = ModelSpec("local/test", "revision", "unused", 1)
    s.backend = backend.MLXWorkerClient(spec, execution_variant="current_engine", engine_configuration="ggml",
                                      ggml_sequences=16, ggml_gguf="fixture.gguf", ggml_gate={"passes": True})
    s.plan = {"burst": 1, "gather": 0, "ordered": 0, "tile": 0, "triple": 0, "packed": 0, "stripe": 8, "rows": 2, "graph": 0}
    s.backend._ready_payload = {"device": "gpu", "engine": {"ggml": {
        "strategy": s.plan, "gguf_sha256": _PAIR_MODEL, "trial": {"argmax_on_device": True}}}}
    read, s.write = os.pipe()
    s.backend._process = SimpleNamespace(stdout=SimpleNamespace(fileno=lambda: read), poll=lambda: None)
    assert s.backend._wake_ready() and s._arrival_log.wake_enabled
    try:
        yield s
    finally:
        os.close(read)
        os.close(s.write)
        assert s._pending._notify_fd is None and not s.backend._stream_active


def _insert(s, name, maximum=128):
    request = GenerationRequest("local/test", (("user", name),), stream=True, request_id=name, max_tokens=maximum)
    s.clock += 100_000
    job = _Session(request, 2., submitted_ns=s.clock)
    s._pending.put_nowait(job)
    return job


def _transport(monkeypatch, s, *, mode="join", maximum=128):
    """Release arrivals after the caller has registered both real pipes."""
    writes, ticks, ids = [], [], []
    select = backend.selectors.DefaultSelector.select

    def send(command, deadline):
        s.clock += 100_000
        writes.append(command["type"])
        if command["type"] == "generate_batch":
            s.batch = command["batch_id"]
            if mode == "ordinary":
                _insert(s, "buffered")
        else:
            assert command["type"] == "join_batch" and command["batch_id"] == s.batch
            if mode == "broken":
                raise backend.BackendUnavailable("write failed")
        ids.extend(r["request_id"] for r in command["requests"])

    def emit(frames):
        s.clock += 100_000
        os.write(s.write, b"".join((json.dumps(dict(f, batch_id=s.batch))+"\n").encode() for f in frames))

    def observe(selector, timeout):
        ticks.append((len(selector.get_map()), timeout))
        assert len(ticks) <= 3
        if len(ticks) == 1 and mode in ("join", "broken", "handback", "cancelled", "simultaneous"):
            def enqueue():
                with s._lock:
                    partner = _insert(s, "second", maximum)
                    if mode == "cancelled":
                        partner.cancelled.set()
                    _insert(s, "third", maximum)

            other = threading.Thread(target=enqueue)
            other.start()
            other.join(timeout=1)
            assert not other.is_alive()
        if len(ticks) > 1 and s._pending._notify_fd is None:
            served = ids[:-1] if mode == "handback" else ids
            emit([{"type": "done", "request_id": rid, "prompt_tokens": 1, "completion_tokens": 1, "finish_reason": "length",
                       "variant": "current_engine", "engine": {}} for rid in served]
                 + [{"type": "batch_done", "request_ids": served}])
        elif len(ticks) == 2 or mode in ("ordinary", "simultaneous", "empty"):
            emit([{"type": "token", "request_id": ids[0], "prompt_tokens": 1, "completion_tokens": 1, "token_id": 1, "text": "x"}])
        return select(selector, timeout)

    monkeypatch.setattr(s.backend, "_send", send)
    monkeypatch.setattr(backend.selectors.DefaultSelector, "select", observe)
    return writes, ticks, ids


@pytest.mark.parametrize(("maximum", "burst"), [(128, 0), (32, 1)])
def test_real_notifications_only_before_first_frame(monkeypatch, trial, maximum, burst):
    s = trial
    s.plan["burst"] = burst
    monkeypatch.setenv("IRONMULE_MOE_BURST", str(burst))
    _insert(s, "first", maximum)
    group = s._group_for(s._pending.get_nowait())
    writes, ticks, ids = _transport(monkeypatch, s, maximum=maximum)
    row, = _run(s, group)["arrivals"]["events"]
    assert writes == ["generate_batch", "join_batch"] and ids == ["first", "second", "third"]
    assert ticks == [(2, .002), (2, .002), (1, .002)]
    assert row["wake"] == {"sent_us": 100, "joins": [[400, 2]], "frame_us": 500}
    assert row["first_us"] == 200 and row["streamed"] == 2 and row["waited_us"] == 0
    assert arrival_watch._event(row, s.plan, wake=True, drain=True) == 3
    assert s._completed == 3 and not s._active and not s._carry and not s._pending.unfinished_tasks


@pytest.mark.parametrize(("width", "maximum", "enabled"), [(1, 128, True), (1, 32, False), (16, 32, True)])
def test_warmup_control_and_full_direct_dispatch(monkeypatch, trial, width, maximum, enabled):
    s = trial
    if not enabled:
        monkeypatch.delenv("IRONMULE_PROFILE_WAKE")
        s._arrival_log = queue_arrivals.recording()
    _insert(s, "first", maximum)
    group = s._group_for(s._pending.get_nowait())
    for i in range(width - 1):
        _insert(s, f"extra-{i}", maximum)
    writes, ticks, ids = _transport(monkeypatch, s, mode="empty")
    row, = _run(s, group)["arrivals"]["events"]
    assert writes == ["generate_batch"] and s._completed == len(ids) == width
    assert row["drained"] == width - 1 and not row["streamed"]
    assert ("wake" in row) is enabled
    assert (row.get("wake") is not None) == (enabled and width < 16)
    assert arrival_watch._event(row, s.plan, wake=enabled, drain=True) == width
    assert ticks == [(2 if row.get("wake") else 1, .002), (1, .002)]


@pytest.mark.parametrize("mode", ["empty", "simultaneous", "ordinary", "handback", "cancelled", "broken"])
def test_no_false_credit_or_lost_fifo_ownership(monkeypatch, trial, mode):
    s = trial
    _insert(s, "first")
    group = s._group_for(s._pending.get_nowait())
    writes, _, ids = _transport(monkeypatch, s, mode=mode)
    row, = _run(s, group)["arrivals"]["events"]
    assert row["wake"]["joins"] == ([[400, 1]] if mode == "handback" else [])
    if mode == "broken":
        assert "frame_us" not in row["wake"] and s._failed == 3 and not s._completed
    else:
        assert row["wake"]["frame_us"] >= row["wake"]["sent_us"]
        assert s._completed == 1 + row["streamed"] and not s._failed
    if mode == "handback":
        assert ids == ["first", "second", "third"] and row["streamed"] == 1
        assert [x.request.request_id for x in s._carry] == ["third"]
    elif mode == "cancelled":
        assert writes == ["generate_batch"] and row["streamed"] == 0
        assert [s._next_session().request.request_id for _ in range(2)] == ["second", "third"]
    else:
        assert not s._pending.unfinished_tasks and not s._carry
    assert not s._active


@pytest.mark.parametrize("fault", ["control", "old", "short", "gather", "device", "model", "layout", "strategy"])
def test_private_candidate_only(monkeypatch, trial, fault):
    client = trial.backend
    payload = client._ready_payload
    gpu = payload["engine"]["ggml"]
    keys = {"control": "IRONMULE_MOE_GATHER", "old": "IRONMULE_PROFILE_WAKE", "short": "IRONMULE_PROFILE_SHORT"}
    if fault in keys:
        monkeypatch.delenv(keys[fault])
        assert not queue_arrivals.recording().wake_enabled
    elif fault == "gather":
        trial.plan["gather"] = 2
    elif fault == "device":
        payload["device"] = "cpu"
    elif fault == "model":
        gpu["gguf_sha256"] = "1" * 64
    elif fault == "layout":
        trial.plan["layout"] = {}
    else:
        del gpu["strategy"]
    assert not client._wake_ready()


def test_single_reader_and_timeout_release_both_descriptors(trial):
    fifo = trial._pending
    with pytest.raises(backend.RequestTimeout), fifo.notifications() as fd:
        write = fifo._notify_fd
        with pytest.raises(RuntimeError, match="concurrent FIFO"), fifo.notifications():
            pytest.fail("allowed overlapping command")
        assert fifo._notify_fd == write and not os.get_blocking(write)
        trial.backend._read_progress(time.monotonic() - 1, on_tick=lambda: 0, fifo_wake=(fd, None))
    for closed in (fd, write):
        with pytest.raises(OSError):
            os.fstat(closed)
    _insert(trial, "next")
    assert trial._pending.get_nowait().request.request_id == "next"
