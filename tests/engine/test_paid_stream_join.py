"""Model-free FIFO replay after a paid partner. No timing here qualifies a strategy."""
import pytest
from test_dispatch_drain import SCOPE, _group, _put, _run, _setup, _snapshot

from ironmule_product import service
from lab.portable_gpu import arrival_watch


def _paid(monkeypatch):
    s = _setup(monkeypatch, limit=2)
    s.plan.pop("gather_map")  # pooled J=8 trials use the scalar policy
    before = _snapshot(s)
    group = _group(s, monkeypatch)
    assert [item.request.request_id for item in group] == ["first", "paid"]
    return s, before, group


@pytest.mark.parametrize(("width", "scan_us"), [(4, 2000), (4, 4522), (8, 8363), (16, 15274)])
def test_paid_window_expired_before_scan_preserves_stream_join(monkeypatch, width, scan_us):
    s, before, group = _paid(monkeypatch)
    names = [f"next-{i}" for i in range(width - 2)]
    suffix = [_put(s, name, 25) for name in names]
    s.clock = 1_000_000_000 + 1000 * scan_us
    checks = []

    def eligible(requests):
        checks.append([r.request_id for r in requests])
        return True

    monkeypatch.setattr(s.backend, "can_batch_requests", eligible)
    after = _run(s, group)
    assert checks == [["first", "paid", *names], *[["first", name] for name in names]]
    assert s.backend.batch_calls == [["first", "paid"]]
    assert s.backend.streams == names
    assert len(group) == 2 and all(r.joined and r.end_ns is not None for r in suffix)
    assert not s._pending.unfinished_tasks and not s._active and not s._carry
    assert s._completed == width and s._joined == width - 2 and not s._failed
    assert after["arrivals"]["events"] == [{
        "capacity": 16, "depth": 1, "limit_ms": 2, "waited_us": 650, "joined": 1,
        "first_us": 600, "drained": 0, "drain_gaps_us": [], "scan_us": scan_us,
        "drain_us": scan_us, "streamed": len(names),
    }]
    arrival_watch.snapshot(after, SCOPE, s.plan, width)
    assert arrival_watch.wave(before, after, s.plan, width, 0, elapsed_s=.02) == [1, 2, 600, 1, 0]


@pytest.mark.parametrize("failure", [
    "group", "pair", "checker", "budget", "capacity", "strategy", "unready", "closed",
    "cancel_live", "cancel_late", "backend_cancel", "deadline_live", "deadline_late", "replay",
])
def test_refused_suffix_keeps_entire_fifo_even_after_poll_retry(monkeypatch, failure):
    s, _, group = _paid(monkeypatch)
    a, b = _put(s, "a", 100), _put(s, "b", 50)
    s.clock += 4_000_000
    if failure == "budget":
        monkeypatch.setattr(service, "MAX_OUTPUT_TOKENS", 0)

    def metadata(requests):
        if len(requests) == 4:
            return failure != "group"
        if requests[-1] is b.request:
            if failure == "pair":
                return False
            if failure == "checker":
                raise ValueError("metadata unavailable")
            if failure == "capacity":
                s.backend.batch_capacity = 2
            elif failure == "strategy":
                s.plan["burst"] = 0
            elif failure == "unready":
                s.backend.ready = False
            elif failure == "closed":
                s._closed.set()
            elif failure == "cancel_live":
                group[1].backend_cancel.set()
            elif failure == "cancel_late":
                a.cancelled.set()
            elif failure == "backend_cancel":
                a.backend_cancel.set()
            elif failure == "deadline_live":
                group[1].deadline = s.clock / 1e9
            elif failure == "deadline_late":
                a.deadline = s.clock / 1e9
            elif failure == "replay":
                a.replay = {"window": 2}
        return True

    complete = s.backend.complete_batch

    def retry(*args, joins, **kwargs):
        assert not joins()
        monkeypatch.setattr(s.backend, "can_batch_requests", lambda _: True)
        return complete(*args, joins=joins, **kwargs)

    monkeypatch.setattr(s.backend, "complete_batch", retry)
    monkeypatch.setattr(s.backend, "can_batch_requests", metadata)
    after = _run(s, group)
    assert s.backend.batch_calls == [["first", "paid"]] and s.backend.streams == []
    event, = after["arrivals"]["events"]
    assert event["scan_us"] == event["drain_us"] == 4800
    assert event["joined"] == 1 and not event["streamed"] and not event["drained"]
    assert [s._next_session(), s._next_session()] == [a, b]
    for _ in range(2):
        s._pending.task_done()
    assert not s._pending.unfinished_tasks and not s._carry and not s._active


@pytest.mark.parametrize("outcome", ["joined", "cancel", "rebound", "handback"])
def test_worker_command_and_handback_cover_only_owned_requests(monkeypatch, outcome):
    from test_early_stream import _event, _wire

    from ironmule_product import queue_arrivals

    def after_write(s):
        if outcome == "cancel":
            b.backend_cancel.set()
        if outcome == "rebound":
            s.backend._ready_payload["engine"]["ggml"]["gguf_sha256"] = "0" * 64

    s = _wire(monkeypatch, enabled=False, after_command=after_write,
              handback=("b",) if outcome == "handback" else ())
    for flag in ("PARTIAL", "PARITY", "PAIR", "DISPATCH", "DUAL"):
        monkeypatch.delenv("IRONMULE_MOE_" + flag)
    monkeypatch.setenv("IRONMULE_MOE_GATHER", "2")
    s.plan.clear()
    s.plan.update(gather=2, burst=1)
    s._arrival_log = queue_arrivals.recording()
    group = _group(s, monkeypatch)
    a, b = _put(s, "a", 50), _put(s, "b", 50)
    s.clock += 4_000_000
    row = _event(s, group)
    assert s.writes[0] == ("generate_batch", 2, ["first", "paid"])
    assert row["drained"] == 0 and row["joined"] == 1
    if outcome in ("cancel", "rebound"):
        assert len(s.writes) == 1 and not row["streamed"]
        waiting = [a, b]
    else:
        assert s.writes[1:] == [("join_batch", 2, ["a", "b"])]
        waiting = [b] if outcome == "handback" else []
        assert row["streamed"] == 2 - len(waiting)
    assert s._completed == 4 - len(waiting) and not s._active and not s._failed
    assert list(s._carry) == waiting and all(not item.joined for item in waiting)
    for item in waiting:
        assert s._next_session() is item
        s._pending.task_done()
    assert not s._pending.unfinished_tasks


def test_three_plus_paid_prefix_stays_open_after_an_empty_first_poll(monkeypatch):
    s = _setup(monkeypatch, limit=2)
    s.plan.pop("gather_map")
    before = _snapshot(s)
    for name in ("a", "b", "c"):
        _put(s, name)
    get = s._pending.get

    def paid(block=True, timeout=None):
        if timeout is not None:
            assert timeout == .002
            _put(s, "d", 600)
        return get(block=False)

    with monkeypatch.context() as patch:
        patch.setattr(s._pending, "get", paid)
        group = s._group_for(s._pending.get_nowait())
    s.clock += 11_169_000
    complete = s.backend.complete_batch
    suffix = [f"late-{i}" for i in range(12)]

    def poll(*args, joins, **kwargs):
        assert not joins()
        for name in suffix:
            _put(s, name, 5)
        return complete(*args, joins=joins, **kwargs)

    monkeypatch.setattr(s.backend, "complete_batch", poll)
    after = _run(s, group)
    assert s.backend.batch_calls == [["a", "b", "c", "d"]]
    assert s.backend.streams == suffix
    assert s._completed == 16 and not s._pending.unfinished_tasks and not s._carry and not s._active
    event, = after["arrivals"]["events"]
    assert event["scan_us"] == event["drain_us"] == 11769
    assert event["streamed"] == 12 and event["drained"] == 0
    arrival_watch.snapshot(after, SCOPE, s.plan, 16)
    assert arrival_watch.wave(before, after, s.plan, 16, 0, elapsed_s=.02) == [3, 2, 600, 1, 0]
