"""Partial FIFO trials using the service and a deterministic, model-free transport."""

from dataclasses import replace

import pytest
from test_dispatch_drain import _put, _run
from test_dual_dispatch import _dual
from test_native_first import _transport

from ironmule import arrival_policy
from ironmule_product import queue_arrivals
from ironmule_product.types import GenerationRequest
from lab.portable_gpu import arrival_watch


def _setup(monkeypatch, threshold=6, *, wait=0):
    monkeypatch.setenv("IRONMULE_MOE_PARITY", arrival_policy.PARITY)
    if threshold is None:
        monkeypatch.delenv("IRONMULE_MOE_PARTIAL", raising=False)
    else:
        monkeypatch.setenv("IRONMULE_MOE_PARTIAL", str(threshold))
    return _dual(monkeypatch, limit=wait)


def _enqueue(s, name, maximum=32):
    item = _put(s, name, 100)
    request = GenerationRequest.from_payload({"model": "local/test", "stream": True, "max_tokens": maximum,
                                              "messages": [{"role": "user", "content": name}]})
    item.request = replace(request, request_id=name)
    return item


def _wave(s, depth, width, maximum=32):
    first = [_enqueue(s, f"original-{i}", maximum) for i in range(depth)]
    group = s._group_for(s._pending.get_nowait())
    assert group == first
    suffix = [_enqueue(s, f"queued-{i}", maximum) for i in range(width - depth)]
    return group, suffix


def _record(monkeypatch, s, before_join=None):
    original = s.backend.complete_batch

    def send(requests, *, on_event, **kw):
        if before_join:
            before_join()

        def frames(rid, event):
            s.clock += 10_000
            on_event(rid, {"request_id": rid, "type": "token", "token_id": 1, "text": "x",
                           "prompt_tokens": 1, "completion_tokens": 1})
            on_event(rid, event)

        return original(requests, on_event=frames, **kw)

    monkeypatch.setattr(s.backend, "complete_batch", send)
    return _transport(monkeypatch, s)


def _clean(s, total):
    assert s._completed == total and not s._failed
    assert not s._pending.unfinished_tasks and not s._active and not s._carry and not s._arrival_log.held


@pytest.mark.parametrize("depth,width,threshold,active", [
    (1, 1, 6, False), (1, 2, 6, False), (1, 5, 6, False), (1, 6, 6, True), (1, 7, 6, True),
    (2, 15, 6, True), (3, 12, 6, True), (3, 16, 6, False), (4, 12, 6, False), (1, 4, 4, True),
    (1, 11, 12, False), (1, 12, 12, True), (3, 16, 12, False),
])
def test_one_snapshot_uses_only_present_depth_and_actual_join_identity(monkeypatch, depth, width, threshold, active):
    s = _setup(monkeypatch, threshold)
    group, suffix = _wave(s, depth, width)
    expected = [x.request.request_id for x in group + suffix]
    records = _record(monkeypatch, s)
    row, = _run(s, group)["arrivals"]["events"]
    count = depth if active else width
    assert s.backend.batch_calls == [expected[:count]]
    assert s.backend.streams == expected[count:]
    assert row["dispatch"]["consumers"] == len(group) == count
    assert records == ["send", *(["consumer"] * count), "read", *(["consumer"] * (width-count))]
    assert row["waited_us"] == row["limit_ms"] == row["joined"] == 0
    assert row["drained"] == count-depth and row["streamed"] == width-count
    assert arrival_watch._event(row, s.plan, drain=True, dispatch=True, dual=True, partial=threshold) == width
    gaps = list(range(100, 100 * (width-depth+1), 100))
    if active:
        assert row["partial"] == {"width": width, "gaps_us": gaps, "matched": len(suffix), "max_tokens": 32}
        assert row["drain_gaps_us"] == [] and row["first_us"] == 100
        assert gaps[-1] == row["scan_us"] == row["drain_us"]
        assert all(item.joined for item in suffix)
    else:
        assert row["partial"] is None and row["drain_gaps_us"] == gaps
    _clean(s, width)


@pytest.mark.parametrize("ready,active", [(5, False), (7, True), (16, False)])
def test_additional_arrivals_cannot_change_snapshot_or_overtake_a_held_request(monkeypatch, ready, active):
    s = _setup(monkeypatch)
    group, suffix = _wave(s, 1, ready)
    after = []

    def later():
        after.extend(_enqueue(s, f"later-{i}") for i in range(16 - ready))

    _record(monkeypatch, s, later)
    row, = _run(s, group)["arrivals"]["events"]
    assert s.backend.streams == [x.request.request_id for x in ((suffix if active else []) + after)]
    if active:
        assert row["partial"]["width"] == ready and row["partial"]["matched"] == len(suffix)
        assert row["streamed"] == 15
    else:
        assert row["partial"] is None and row["streamed"] == 16-ready
    _clean(s, 16)


@pytest.mark.parametrize("index,change,expected_max", [
    (0, {"max_tokens": 64}, 64), (-1, {"max_tokens": 65}, None), (0, {"max_tokens": 128}, None),
    (1, {"stream": False}, None), (-1, {"hardware_probe": True}, None),
])
def test_all_members_must_be_short_foreground_streams(monkeypatch, index, change, expected_max):
    s = _setup(monkeypatch)
    group, suffix = _wave(s, 2, 7)
    item = (group + suffix)[index]
    item.request = replace(item.request, **change)
    _record(monkeypatch, s)
    row, = _run(s, group)["arrivals"]["events"]
    if expected_max is None:
        assert row["partial"] is None and row["drained"] == len(suffix)
    else:
        assert row["partial"]["max_tokens"] == expected_max
    assert item.terminal_seen
    _clean(s, 7 - int(item.request.hardware_probe))  # only foreground completions count


@pytest.mark.parametrize("fault", ["cancelled", "timeout", "metadata", "pre_cancelled", "pre_metadata"])
def test_failed_validation_cannot_partially_admit_or_skip_the_neighbour(monkeypatch, fault):
    s = _setup(monkeypatch)
    group, suffix = _wave(s, 1, 7)
    blocked = suffix[2]
    calls = []

    def allowed(requests):
        calls.append(len(requests))
        if fault == "pre_metadata":
            return len(requests) != 7
        if fault == "metadata" and len(requests) == 2 and requests[1] is blocked.request:
            raise ValueError("unavailable metadata")
        return True

    if fault == "pre_cancelled":
        blocked.cancelled.set()
    monkeypatch.setattr(s.backend, "can_batch_requests", allowed)

    def intervene():
        if fault == "cancelled":
            blocked.cancelled.set()
        if fault == "timeout":
            blocked.deadline = s.clock / 1e9

    _record(monkeypatch, s, intervene)
    row, = _run(s, group)["arrivals"]["events"]
    assert row["drained"] == row["streamed"] == 0 and not s.backend.streams
    if fault.startswith("pre_"):
        assert row["partial"] is None and 2 not in calls
    else:
        assert row["partial"]["matched"] == 0
    assert list(s._carry) == suffix and len(group) == 1
    assert s._pending.unfinished_tasks == len(suffix)
    assert not s._active and not s._arrival_log.held
    assert all(not x.joined and x.dispatched_ns is None for x in suffix)


@pytest.mark.parametrize("fail", ["send", "read"])
def test_unsent_suffix_remains_owned_by_fifo_on_command_failure(monkeypatch, fail):
    s = _setup(monkeypatch)
    group, suffix = _wave(s, 1, 7)
    _transport(monkeypatch, s, fail=fail)
    row, = _run(s, group)["arrivals"]["events"]
    assert s._failed == 1 and not s._active
    assert list(s._carry) == suffix and s._pending.unfinished_tasks == len(suffix)
    assert row["partial"]["matched"] == 0 and not s._arrival_log.held


def test_unserved_member_breaks_proof_even_when_later_members_return(monkeypatch):
    s = _setup(monkeypatch)
    group, suffix = _wave(s, 1, 7)
    missing = suffix[2]

    def respond(requests, *, on_event, joins, **kwargs):
        extra = joins()
        assert not joins()
        rows = []
        for request in [*requests, *(r for r, _ in extra)]:
            if request is not missing.request:
                on_event(request.request_id, {"type": "done", "finish_reason": "length",
                                              "prompt_tokens": 1, "completion_tokens": 1})
            rows.append({"request_id": request.request_id, "unserved": request is missing.request})
        return rows

    monkeypatch.setattr(s.backend, "complete_batch", respond)
    _record(monkeypatch, s)
    row, = _run(s, group)["arrivals"]["events"]
    assert row["streamed"] == 5 and row["partial"]["matched"] == 2
    with pytest.raises(ValueError, match="partial"):
        arrival_watch._event(row, s.plan, drain=True, dispatch=True, dual=True, partial=6)
    assert list(s._carry) == [missing] and not missing.joined
    assert not s._active and not s._arrival_log.held and s._pending.unfinished_tasks == 1


def test_failure_after_handoff_retires_each_session_exactly_once(monkeypatch):
    s = _setup(monkeypatch)
    group, suffix = _wave(s, 1, 7)
    accepted = []

    def fail(requests, *, joins, **kwargs):
        accepted.extend(joins())
        raise RuntimeError("transport stopped")

    monkeypatch.setattr(s.backend, "complete_batch", fail)
    _transport(monkeypatch, s)
    row, = _run(s, group)["arrivals"]["events"]
    assert all(request is item.request and cancel is item.backend_cancel
               for (request, cancel), item in zip(accepted, suffix, strict=True))
    assert s._failed == 7 and not s._completed
    assert row["partial"]["matched"] == 0
    assert not s._active and not s._carry and not s._pending.unfinished_tasks and not s._arrival_log.held


def test_group_timeout_includes_suffix_and_diagnostic_cannot_leak_to_next_wave(monkeypatch):
    s = _setup(monkeypatch)
    group, suffix = _wave(s, 1, 7)
    suffix[-1].deadline = 4.
    expected_timeout = 4 - s.clock / 1e9
    _record(monkeypatch, s)
    first, = _run(s, group)["arrivals"]["events"]
    assert s.backend.timeout == expected_timeout
    assert first["partial"]["matched"] == 6
    group, _ = _wave(s, 1, 7, maximum=128)
    previous, current = _run(s, group)["arrivals"]["events"]
    assert first == previous and current["partial"] is None
    assert current["drained"] == 6 and current["streamed"] == 0
    _clean(s, 14)


@pytest.mark.parametrize("mode", ["original", "burst_off"])
def test_control_retains_original_telemetry_and_grouping(monkeypatch, mode):
    s = _setup(monkeypatch, None)
    if mode == "burst_off":
        monkeypatch.setenv("IRONMULE_MOE_BURST", "0")
        s.plan["burst"] = 0
    group, suffix = _wave(s, 1, 7)
    _record(monkeypatch, s)
    row, = _run(s, group)["arrivals"]["events"]
    assert "partial" not in row
    assert row["drained"] == (len(suffix) if mode == "original" else 0)
    assert (row["scan_us"] is None) is (mode == "burst_off")
    _clean(s, 7)


@pytest.mark.parametrize("name,value", [
    ("MOE_PARTIAL", "3"), ("MOE_PARTIAL", "13"), ("MOE_PARTIAL", "06"), ("MOE_PARTIAL", "+6"),
    ("MOE_BURST", "0"), ("MOE_GATHER", "2"), ("MOE_DISPATCH", ""), ("MOE_DUAL", ""),
    ("MOE_PARITY", ""), ("ARGMAX", "0"), ("GGML_REDUCTION_TRIAL", "0"), ("MOE_ARRIVALS", "fifo-arrivals-v1"),
])
def test_unbound_or_ambiguous_environment_is_rejected(monkeypatch, name, value):
    _setup(monkeypatch)
    monkeypatch.setenv("IRONMULE_" + name, value)
    with pytest.raises(ValueError, match="partial stream trial"):
        queue_arrivals.recording()
