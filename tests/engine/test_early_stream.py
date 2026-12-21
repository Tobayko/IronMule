"""Use the real client and scheduler with synthetic, in-memory worker frames."""

import threading
from dataclasses import replace

import pytest
from test_dispatch_drain import _run
from test_partial_stream import _clean, _enqueue, _setup, _wave

from ironmule import wave_policy
from ironmule_product import queue_arrivals
from ironmule_product.backend import MLXWorkerClient
from ironmule_product.errors import BackendUnavailable
from ironmule_product.ggml_bridge import _PAIR_MODEL
from ironmule_product.types import ModelSpec
from lab.portable_gpu import arrival_watch


def _wire(monkeypatch, *, enabled=True, after_command=None, after_join=None, handback=(), fail=None):
    if enabled:
        monkeypatch.setenv("IRONMULE_MOE_EARLY", wave_policy.EARLY)
    else:
        monkeypatch.delenv("IRONMULE_MOE_EARLY", raising=False)
    monkeypatch.setenv("IRONMULE_TRIAL_GROUP_PREFILL", "1")
    monkeypatch.setenv("IRONMULE_MOE_PAIR", "first-long-v1")
    s = _setup(monkeypatch)
    spec = ModelSpec("local/test", "revision", "unused", 1)
    client = MLXWorkerClient(spec, execution_variant="current_engine", engine_configuration="ggml",
                             ggml_sequences=16, ggml_gguf="fixture.gguf", ggml_gate={"passes": True})
    s.backend = client
    client._ready_payload = {"device": "gpu", "engine": {"ggml": {
        "strategy": s.plan, "gguf_sha256": _PAIR_MODEL, "trial": {"argmax_on_device": True}}}}
    monkeypatch.setattr(MLXWorkerClient, "ready", property(lambda self: self._usable))
    assert client._parity_poll() and client.ready and client.reuses_slots
    s.writes = []
    frames = []
    readers = 0
    start = threading.Thread.start

    def observe(thread):
        nonlocal readers
        if thread.name == "ironmule-batch-stream":
            readers += 1
            s.clock += 50_000
        return start(thread)

    def send(command, deadline):
        kind = command["type"]
        if kind == "cancel":
            return
        s.clock += 10_000
        if fail == kind:
            raise BackendUnavailable("injected write failure")
        s.writes.append((kind, readers, [r["request_id"] for r in command["requests"]]))
        if kind == "generate_batch":
            s.batch_id = command["batch_id"]
            if after_command:
                after_command(s)
        else:
            assert kind == "join_batch" and command["batch_id"] == s.batch_id
            if after_join and len(s.writes) == 2:
                after_join(s)

    def read(*args, **kwargs):
        if fail == "read":
            raise BackendUnavailable("injected read failure")
        if not frames:
            ids = [name for _, _, group in s.writes for name in group if name not in handback]
            for name in ids:
                base = {"batch_id": s.batch_id, "request_id": name, "prompt_tokens": 1, "completion_tokens": 1}
                frames.append(dict(base, type="token", text="x", token_id=1))
                frames.append(dict(base, type="done", variant="current_engine", engine={}, finish_reason="length"))
            frames.append({"type": "batch_done", "batch_id": s.batch_id, "request_ids": ids})
        s.clock += 20_000
        return frames.pop(0)

    monkeypatch.setattr(threading.Thread, "start", observe)
    monkeypatch.setattr(client, "_send", send)
    monkeypatch.setattr(client, "_read_progress", read)
    return s


def _event(s, group):
    row = _run(s, group)["arrivals"]["events"][-1]
    assert not s.backend._stream_active and not s._arrival_log.early_members and not s._arrival_log.held
    return row


@pytest.mark.parametrize("depth,width", [(1, 1), (1, 3), (3, 3), (7, 7), (15, 15)])
def test_odd_long_initial_command_uses_one_post_write_poll(monkeypatch, depth, width):
    s = _wire(monkeypatch, after_command=lambda s: _enqueue(s, "partner", 65))
    group, _ = _wave(s, depth, width, maximum=128)
    row = _event(s, group)
    assert [w[:2] for w in s.writes] == [("generate_batch", 0), ("join_batch", 0)]
    assert s.writes[1][2] == ["partner"] and row["dispatch"]["consumers"] == width
    assert row["drained"] == width - depth and row["streamed"] == 1 and row["partial"] is None
    sent = row["dispatch"]["sent_us"]
    assert row["early"] == {"sent": 1, "matched": 1, "max_tokens": 128, "gaps_us": [sent], "at_us": sent + 10}
    assert row["drain_us"] <= sent < row["early"]["at_us"] < row["dispatch"]["ready_us"]
    assert arrival_watch._event(row, s.plan, drain=True, dispatch=True, dual=True, partial=6, early=True) == width + 1
    _clean(s, width + 1)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_short_held_suffix_and_newcomers_are_distinguished_from_ordinary_joins(monkeypatch, depth):
    s = _wire(monkeypatch, after_command=lambda s: _enqueue(s, "extra", 64),
              after_join=lambda s: _enqueue(s, "later"))
    group, held = _wave(s, depth, 7)
    row = _event(s, group)
    assert s.writes[1] == ("join_batch", 0, [x.request.request_id for x in held] + ["extra"])
    assert s.writes[2] == ("join_batch", depth, ["later"])
    assert row["streamed"] == len(held) + 2 and row["drained"] == 0
    assert row["early"]["max_tokens"] == 64 and row["partial"]["max_tokens"] == 32
    assert row["early"]["gaps_us"] == row["partial"]["gaps_us"] + [row["dispatch"]["sent_us"]]
    assert row["early"]["sent"] == row["early"]["matched"] == len(held) + 1
    assert row["partial"]["matched"] == len(held)
    assert arrival_watch._event(row, s.plan, drain=True, dispatch=True, dual=True, partial=6, early=True) == 9
    _clean(s, 9)


@pytest.mark.parametrize("enabled,width,maximum,extra", [
    (False, 1, 128, 128), (True, 2, 128, 128), (True, 3, 64, 64), (True, 1, 128, 32),
])
def test_other_streams_still_use_ordinary_join_after_readers(monkeypatch, enabled, width, maximum, extra):
    s = _wire(monkeypatch, enabled=enabled, after_command=lambda s: _enqueue(s, "late", extra))
    group, _ = _wave(s, 1, width, maximum=maximum)
    row = _event(s, group)
    assert ("early" in row) is enabled and row.get("early") is None
    assert s.writes[1] == ("join_batch", width, ["late"]) and row["streamed"] == 1
    _clean(s, width + 1)


def test_nonstream_member_blocks_extra_poll_without_reordering(monkeypatch):
    def unready(s):
        first = _enqueue(s, "first", 128)
        first.request = replace(first.request, stream=False)
        _enqueue(s, "second", 128)

    s = _wire(monkeypatch, after_command=unready)
    group, _ = _wave(s, 1, 1, maximum=128)
    row = _event(s, group)
    assert row["early"] is None and s.writes[1] == ("join_batch", 1, ["first", "second"])
    _clean(s, 3)


@pytest.mark.parametrize("missing", [("queued-0",), ("queued-2", "queued-4"), ("extra",)])
def test_handback_preserves_fifo_and_truncates_identity_match(monkeypatch, missing):
    s = _wire(monkeypatch, after_command=lambda s: _enqueue(s, "extra"), handback=missing)
    group, held = _wave(s, 1, 7)
    row = _event(s, group)
    assert [item.request.request_id for item in s._carry] == list(missing)
    assert s._pending.unfinished_tasks == len(missing) and not s._active
    assert all(not item.joined and item.dispatched_ns is None for item in s._carry)
    assert row["early"]["sent"] == 7 and row["streamed"] == 7 - len(missing)
    prefix = s.writes[1][2].index(missing[0])
    assert row["early"]["matched"] == prefix and row["partial"]["matched"] == min(len(held), prefix)
    assert row["early"]["matched"] < row["early"]["sent"]
    with pytest.raises(ValueError):
        arrival_watch._event(row, s.plan, drain=True, dispatch=True, dual=True, partial=6, early=True)


@pytest.mark.parametrize("fault", ["cancelled", "timeout"])
def test_held_member_invalidated_during_send_stays_in_fifo(monkeypatch, fault):
    def intervene(s):
        if fault == "cancelled":
            held[2].backend_cancel.set()
        else:
            held[2].deadline = s.clock / 1e9

    s = _wire(monkeypatch, after_command=intervene)
    group, held = _wave(s, 2, 7)
    row = _event(s, group)
    assert row["early"] is None and row["partial"]["matched"] == row["streamed"] == 0
    assert list(s._carry) == held and len(s.writes) == 1 and s._pending.unfinished_tasks == len(held)
    assert not s._active


@pytest.mark.parametrize("fault", ["generate_batch", "join_batch", "read"])
def test_only_completed_writes_leave_receipts_and_no_failure_qualifies(monkeypatch, fault):
    s = _wire(monkeypatch, fail=fault)
    group, held = _wave(s, 1, 7)
    row = _event(s, group)
    assert not s._active and not s._completed and not row["partial"]["matched"]
    if fault == "generate_batch":
        assert list(s._carry) == held and s._pending.unfinished_tasks == 6 and s._failed == 1
    else:
        assert not s._carry and not s._pending.unfinished_tasks and s._failed == 7 and not s.backend.ready
    assert (row["early"] is not None) is (fault == "read")
    if row["early"]:
        assert row["early"]["sent"] == 6 and row["early"]["matched"] == 0


@pytest.mark.parametrize("name,value", [("EARLY", ""), ("EARLY", "pre-reader-v2"), ("PARTIAL", None),
                                        ("PARITY", None), ("DUAL", None), ("GATHER", "2"), ("BURST", "0")])
def test_early_opt_in_requires_the_bound_zero_wait_trial(monkeypatch, name, value):
    _wire(monkeypatch)
    key = "IRONMULE_MOE_" + name
    if value is None:
        monkeypatch.delenv(key)
    else:
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        queue_arrivals.recording()


@pytest.mark.parametrize("stale", ["worker", "threshold", "parity"])
def test_unbound_worker_cannot_write_after_service_start(monkeypatch, stale):
    s = _wire(monkeypatch)
    group, _ = _wave(s, 1, 1, maximum=128)
    if stale == "worker":
        s.backend._ready_payload["engine"]["ggml"]["gguf_sha256"] = "0" * 64
    elif stale == "parity":
        monkeypatch.delenv("IRONMULE_MOE_PARITY")
    else:
        monkeypatch.delenv("IRONMULE_MOE_PARTIAL")
    row = _event(s, group)
    assert not s.writes and row["early"] is None and not s._completed and s._failed == 1
    assert not s._active and not s._pending.unfinished_tasks
