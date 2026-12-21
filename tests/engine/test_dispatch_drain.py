"""One model-free GGML trial dispatch. No timing here qualifies a model or worker."""
from __future__ import annotations

import copy
import queue
from types import SimpleNamespace

import pytest
from test_product_group_scheduler import _request, _service, _Session, _Transport

from ironmule import arrival_policy, wave_policy
from ironmule_product import queue_arrivals, service
from ironmule_product.serving_policy import ServingPolicy
from lab.portable_gpu import arrival_watch, wave_watch

SCOPE = {"runtime": {"wave_policy": wave_policy.VERSION, "arrival_policy": arrival_policy.DRAIN}}


class Transport(_Transport):
    streams_batches = reuses_slots = True
    engine_configuration = "ggml"
    batch_capacity = 16

    def complete_batch(self, requests, *, cancels, timeout, on_event, joins):
        self.batch_calls.append([r.request_id for r in requests])
        self.cancels = cancels
        self.timeout = timeout
        extra = joins()
        self.streams = [r.request_id for r, _ in extra]
        rows = [*requests, *(r for r, _ in extra)]
        for request in rows:
            rid = request.request_id
            on_event(rid, {"request_id": rid, "type": "done", "finish_reason": "length", "prompt_tokens": 1,
                               "completion_tokens": 1})
        return [{"request_id": r.request_id} for r in rows]


def _setup(monkeypatch, *, limit=0, version=arrival_policy.DRAIN):
    s = _service(Transport())
    s.plan = {"burst": 1, "gather": limit, "gather_map": [limit]+[0]*7}
    s.backend.ready_payload = {"engine": {"ggml": {"strategy": s.plan}}}
    for key in ("IRONMULE_GGML_REDUCTION_TRIAL", "IRONMULE_ARGMAX", "IRONMULE_MOE_BURST"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("IRONMULE_MOE_GATHER", str(limit))
    monkeypatch.setenv("IRONMULE_MOE_ARRIVALS", version)
    s._arrival_log = queue_arrivals.recording()
    s._pending = s._arrival_log.pending(32)
    s.clock = 1_000_000_000
    timer = SimpleNamespace(monotonic_ns=lambda: s.clock, monotonic=lambda: s.clock/1e9, time=lambda: s.clock/1e9)
    monkeypatch.setattr(service, "time", timer)
    monkeypatch.setattr(queue_arrivals, "time", timer)
    return s


def _put(s, name, us=0):
    s.clock += us * 1000
    item = _Session(_request(name), 2., submitted_ns=s.clock)
    s._pending.put_nowait(item)
    return item


def _group(s, monkeypatch, *, wait=True):
    first = _put(s, "first")
    s._pending.get_nowait()
    get = s._pending.get
    pauses = []

    def retrieve(block=False, timeout=None):
        if timeout is None:
            assert not block
            return get(block=False)
        pauses.append(timeout)
        if not wait:
            s.clock += 2_010_000
            raise queue.Empty
        _put(s, "paid", 600)
        s.clock += 50_000
        return get(block=False)

    with monkeypatch.context() as patch:
        patch.setattr(s._pending, "get", retrieve)
        group = s._group_for(first)
    assert pauses == ([.002] if s.plan["gather"] else [])
    return group


def _snapshot(s):
    return {"arrivals": s._arrival_log.snapshot(),
            "admission": {"waits": getattr(s, "_strategy_waits", 0), "joins": getattr(s, "_strategy_joins", 0)}}


def _run(s, group):
    s._perform_batch(group)
    s._arrival_log.finish(group, s._strategy_gather_last_ms, s._gather_waited_ns)
    for item in group:
        s._retire(item)
    return _snapshot(s)


@pytest.mark.parametrize("limit", [0, 2])
def test_one_snapshot_separates_paid_direct_and_live_requests(monkeypatch, limit):
    s = _setup(monkeypatch, limit=limit)
    before = _snapshot(s)
    group = _group(s, monkeypatch)
    first = _put(s, "a", 100)
    _put(s, "b", 50).deadline = 3.
    expected = ["first"] + (["paid"] if limit else []) + ["a", "b"]
    checks = []

    def metadata(requests):
        names = [r.request_id for r in requests]
        checks.append(names)
        if names == expected:
            # Even an arrival during the checker can only be a stream join.
            _put(s, "stream", 10)
        return True

    monkeypatch.setattr(s.backend, "can_batch_requests", metadata)
    after = _run(s, group)
    assert checks == [expected, ["first", "stream"]]
    assert s.backend.batch_calls == [expected] and s.backend.streams == ["stream"]
    assert s.backend.cancels[-2] is first.backend_cancel and not first.joined
    assert s.backend.timeout == 3 - s.clock/1e9
    assert [r.request.request_id for r in group] == expected
    assert all(r.width == len(expected) for r in group)
    assert not s._active and not s._pending.unfinished_tasks and not s._carry
    assert s._completed == len(group) + 1 and not s._failed and s._joined == 1
    trace = after["arrivals"]
    assert trace["drained"] == 2 and trace["drain_checks"] == 1
    paid = int(bool(limit))
    waited = 650*paid
    assert trace["events"] == [{"depth": 1, "capacity": 16, "limit_ms": limit, "waited_us": waited, "joined": paid,
                                    "streamed": 1, "first_us": 600 if paid else 100, "drained": 2, "scan_us": waited+150,
                                    "drain_us": waited+160, "drain_gaps_us": [waited+100, waited+150]}]
    arrival_watch.snapshot(after, SCOPE, s.plan, len(group)+1)
    sample = arrival_watch.wave(before, after, s.plan, len(group)+1, len(group)+1, elapsed_s=.001)
    assert sample is None  # free initial partner or odd wave, neither can justify a new wait


def test_failure_before_first_frame_retires_direct_arrivals_once(monkeypatch):
    s = _setup(monkeypatch)
    group = _group(s, monkeypatch)
    extra = _put(s, "direct", 120)

    def broken(*args, **kwargs):
        raise RuntimeError("model worker stopped")

    monkeypatch.setattr(s.backend, "complete_batch", broken)
    _run(s, group)
    assert len(group) == s._failed == 2 and group[1] is extra
    assert not s._pending.unfinished_tasks and not s._active and not s._carry and not s._completed


def test_only_measured_candidate_needs_a_dispatch_check_after_warmup(monkeypatch):
    s = _setup(monkeypatch)
    group = _group(s, monkeypatch)
    snapshot = _run(s, group)
    assert snapshot["arrivals"]["drain_checks"] == 1
    arrival_watch.snapshot(snapshot, SCOPE, s.plan, 1)
    arm = {"before": snapshot, "after": snapshot, "result": {"copy_waves": [], "quality_waves": []}}
    with pytest.raises(ValueError, match="inactive FIFO"):
        wave_watch.check(dict(arm, name="B"), SCOPE, s.plan)
    for name in ("A", "AA"):
        assert wave_watch.check(dict(arm, name=name), SCOPE, s.plan)["arrivals"] == []


@pytest.mark.parametrize("fault", ["cancel", "closed", "deadline", "expired", "replay", "refused",
                                   "checker", "budget", "partner", "clock", "capacity"])
def test_failed_dispatch_restores_entire_fifo_without_pairwise_bypass(monkeypatch, fault):
    s = _setup(monkeypatch, limit=2)
    group = _group(s, monkeypatch)
    a, b = _put(s, "a", 100), _put(s, "b", 50)
    if fault == "expired":
        b.deadline = 1.
    if fault == "replay":
        a.replay = {"window": 2}
    if fault == "budget":
        monkeypatch.setattr(service, "MAX_GROUP_MEMBERS", 0)
    if fault == "capacity":
        s.backend.batch_capacity = 2
    if fault == "clock":
        s.clock += 1_300_000

    def metadata(requests):
        assert len(requests) == 4
        if fault == "checker":
            raise ValueError("metadata failed")
        if fault == "cancel":
            a.cancelled.set()
        if fault == "closed":
            s._closed.set()
        if fault == "deadline":
            b.deadline = s.clock/1e9
        if fault == "partner":
            s.clock = 1_002_000_000  # exactly the paid partner's exclusive join deadline
        return fault != "refused"

    monkeypatch.setattr(s.backend, "can_batch_requests", metadata)
    after = _run(s, group)
    assert s.backend.batch_calls == [["first", "paid"]] and s.backend.streams == []
    assert after["arrivals"]["drained"] == 0 and after["admission"] == {"waits": 1, "joins": 1}
    assert [s._next_session(), s._next_session()] == [a, b]
    for _ in range(2):
        s._pending.task_done()
    assert not s._pending.unfinished_tasks and not s._carry


def test_capacity_and_failed_wait_do_not_trigger_another_wait(monkeypatch):
    s = _setup(monkeypatch, limit=2)
    group = _group(s, monkeypatch, wait=False)
    _put(s, "stream", 20)
    after = _run(s, group)
    assert after["arrivals"]["drain_checks"] == 0 and s.backend.streams == ["stream"]
    assert after["admission"] == {"waits": 1, "joins": 0}
    arrival_watch.snapshot(after, SCOPE, s.plan, 2)
    s = _setup(monkeypatch)
    group = _group(s, monkeypatch)
    extras = [_put(s, str(i), 10) for i in range(16)]
    after = _run(s, group)
    assert group[1:] == extras[:-1] and s.backend.streams == []
    assert after["arrivals"]["drained"] == 15
    arrival_watch.snapshot(after, SCOPE, s.plan, 16)
    assert s._pending.get_nowait() is extras[-1]
    s._pending.task_done()
    assert not s._pending.unfinished_tasks


@pytest.mark.parametrize("block", ["old", "queued", "agent", "replay", "strategy", "off", "sjf", "override",
                                   "engine", "unready", "argmax", "trial", "dispatch", "learning"])
def test_extra_drain_is_private_to_bound_fifo_trial(monkeypatch, block):
    version = {"old": arrival_policy.VERSION, "queued": arrival_policy.QUEUED}.get(block, arrival_policy.DRAIN)
    s = _setup(monkeypatch, version=version)
    first = _Session(_request("first"), None)
    if block in ("agent", "learning", "dispatch"):
        setattr(s, block, SimpleNamespace(active=False))
    elif block == "replay":
        first.replay = {"window": 1}
    elif block == "strategy":
        s.plan["burst"] = True
    elif block == "off":
        monkeypatch.setenv("IRONMULE_MOE_BURST", "0")
    elif block == "sjf":
        s.policy = ServingPolicy(order="sjf")
    elif block == "engine":
        s.backend.engine_configuration = "cpu"
    elif block == "unready":
        s.backend.ready = False
    elif block == "argmax":
        monkeypatch.setenv("IRONMULE_ARGMAX", "0")
    elif block == "trial":
        monkeypatch.delenv("IRONMULE_GGML_REDUCTION_TRIAL")
    assert s._group_for(first, width=8 if block == "override" else None) == [first]
    assert not s._arrival_log.armed


def test_watcher_rejects_relabelled_wait_and_direct_observations_across_ring_rollover(monkeypatch):
    s = _setup(monkeypatch, limit=2)
    for i in range(17):
        _put(s, str(i))
        _put(s, "pair")
        _run(s, s._group_for(s._pending.get_nowait()))
    before = _snapshot(s)
    group = _group(s, monkeypatch)
    _put(s, "a", 100)
    _put(s, "b", 50)
    after = _run(s, group)
    arrival_watch.snapshot(after, SCOPE, s.plan, 38)
    assert arrival_watch.wave(before, after, s.plan, 4, 0, elapsed_s=.001) == [1, 2, 600, 1, 0]
    for bad in ({"scan_us": 649}, {"scan_us": True}, {"drain_us": 2001}, {"drain_us": 799},
                {"drain_gaps_us": [500, 800]}, {"drain_gaps_us": [800, 750]}, {"drain_gaps_us": [750, 801]},
                {"drained": 2.0}, {"joined": 0, "drained": 3}, {"drained": 0, "streamed": 2, "drain_gaps_us": []},
                {"drain_gaps_us": [False, 800]}, {"drain_gaps_us": []}):
        changed = copy.deepcopy(after)
        changed["arrivals"]["events"][-1].update(bad)
        with pytest.raises(ValueError, match="FIFO"):
            arrival_watch.wave(before, changed, s.plan, 4, 0, elapsed_s=.01)
    for key in ("drain_checks", "drained"):
        changed = copy.deepcopy(after)
        changed["arrivals"][key] += 1
        with pytest.raises(ValueError, match="FIFO"):
            arrival_watch.wave(before, changed, s.plan, 4, 0, elapsed_s=.01)
    with pytest.raises(ValueError, match="FIFO"):
        arrival_watch.wave(before, after, s.plan, 4, 0, elapsed_s=.00079)
    with pytest.raises(ValueError, match="FIFO"):
        arrival_watch.snapshot(after, SCOPE, dict(s.plan, burst=0), 38)
