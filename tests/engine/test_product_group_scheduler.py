"""Queue and transport-contract coverage for opt-in product grouping.

These fixtures model only the JSON transport boundary.  They make no model,
MLX, hardware, latency, or throughput assertion.
"""

from __future__ import annotations

from collections import deque
import queue
import threading
from types import SimpleNamespace

from ironmule_product.service import ProductService, _Session
from ironmule_product.serving_policy import ServingPolicy
from ironmule_product.types import GenerationRequest


def _request(request_id: str) -> GenerationRequest:
    return GenerationRequest("local/test", (("user", request_id),), max_tokens=2,
                             request_id=request_id)


class _Transport:
    ready = True
    batch_capacity = 4

    def __init__(self, *, allowed: bool = True, invalid_rows: bool = False) -> None:
        self.allowed = allowed
        self.invalid_rows = invalid_rows
        self.batch_calls: list[list[str]] = []
        self.stream_calls = 0
        self.close_calls = 0

    def can_batch_requests(self, requests):
        return self.allowed

    def complete_batch(self, requests, *, cancels, timeout):
        self.batch_calls.append([request.request_id for request in requests])
        rows = [{
            "request_id": request.request_id,
            "events": [
                {"type": "token", "request_id": request.request_id, "text": request.request_id,
                 "token_id": 1, "prompt_tokens": 1, "completion_tokens": 1},
                {"type": "done", "request_id": request.request_id, "finish_reason": "length",
                 "prompt_tokens": 1, "completion_tokens": 1},
            ],
            "metadata": {},
        } for request in requests]
        return rows[:-1] if self.invalid_rows else rows

    def stream(self, request, *_args, **_kwargs):
        self.stream_calls += 1
        return iter([
            {"type": "token", "request_id": request.request_id, "text": request.request_id,
             "token_id": 1, "prompt_tokens": 1, "completion_tokens": 1},
            {"type": "done", "request_id": request.request_id, "finish_reason": "length",
             "prompt_tokens": 1, "completion_tokens": 1},
        ])

    def close(self):
        self.close_calls += 1


def _service(backend: _Transport) -> ProductService:
    """A scheduler shell for deterministic queue-planning/unit transport tests."""
    service = object.__new__(ProductService)
    service.backend = backend
    service._pending = queue.Queue()
    service._carry = deque()
    service._sessions = {}
    service._lock = threading.RLock()
    service._closed = threading.Event()
    service._active = set()
    service._live_samples = deque(maxlen=32)
    service._completed = service._failed = service._cancelled = 0
    service._last_batch_size = None
    service._batch_count = 0
    service._joined = 0
    return service


def test_metadata_rejection_runs_first_single_and_keeps_later_fifo_in_carry():
    service = _service(_Transport(allowed=False))
    first, second, third = (_Session(_request(value), None) for value in ("a", "b", "c"))
    service._pending.put(first)
    service._pending.put(second)
    service._pending.put(third)

    selected = service._group_for(service._pending.get_nowait())

    assert [item.request.request_id for item in selected] == ["a"]
    assert [item.request.request_id for item in service._carry] == ["b", "c"]
    assert service._next_session() is second
    assert service._next_session() is third
    # The three acquired queue tasks remain balanced by scheduler retirement.
    for _ in range(3):
        service._pending.task_done()


def test_grouping_drains_earlier_carry_before_newer_pending_work():
    service = _service(_Transport())
    first, carried, pending = (_Session(_request(value), None) for value in ("a", "b", "c"))
    service._carry.append(carried)
    service._pending.put(pending)

    selected = service._group_for(first)

    assert [item.request.request_id for item in selected] == ["a", "b", "c"]
    service._pending.task_done()


def test_buffered_batch_routes_each_row_through_normal_event_delivery_once():
    backend = _Transport()
    service = _service(backend)
    first, second = _Session(_request("a"), None), _Session(_request("b"), None)

    service._perform_batch([first, second])

    assert backend.batch_calls == [["a", "b"]]
    assert backend.stream_calls == 0
    assert [first.events.get_nowait()["type"], first.events.get_nowait()["type"]] == ["token", "done"]
    assert [second.events.get_nowait()["type"], second.events.get_nowait()["type"]] == ["token", "done"]
    assert service._completed == 2
    assert service._failed == service._cancelled == 0
    assert service._last_batch_size == 2
    assert service._batch_count == 1


def test_filtered_group_with_one_live_session_uses_single_path_before_dispatch():
    backend = _Transport()
    service = _service(backend)
    first, cancelled = _Session(_request("a"), None), _Session(_request("b"), None)
    cancelled.cancelled.set()

    service._perform_batch([first, cancelled])

    assert backend.batch_calls == []
    assert backend.stream_calls == 1
    assert service._completed == 1
    assert service._cancelled == 1


def test_invalid_batch_rows_do_not_publish_batch_health_metadata():
    backend = _Transport(invalid_rows=True)
    service = _service(backend)

    service._perform_batch([_Session(_request("a"), None), _Session(_request("b"), None)])

    assert backend.batch_calls == [["a", "b"]]
    assert service._last_batch_size is None
    assert service._batch_count == 0
    assert service._failed == 2


def test_queued_cancellation_does_not_retire_an_undispatched_backend():
    backend = _Transport()
    service = _service(backend)
    session = _Session(_request("a"), None)
    session.cancelled.set()

    service._perform(session)

    assert backend.close_calls == 0
    assert service._cancelled == 1


def test_done_queue_time_uses_dispatch_time_not_buffered_delivery_time():
    service = _service(_Transport())
    session = _Session(_request("a"), None, submitted_ns=100, dispatched_ns=250)

    service._consume_events(session, iter([
        {"type": "done", "request_id": "a", "finish_reason": "length",
         "prompt_tokens": 1, "completion_tokens": 0},
    ]))

    assert session.events.get_nowait()["queue_ns"] == 150


class _StreamingTransport(_Transport):
    """SERVE4: a grouped worker that streams; `fail_after_first` breaks the group mid-way."""

    streams_batches = True

    def __init__(self, *, fail_after_first: bool = False) -> None:
        super().__init__()
        self.fail_after_first = fail_after_first
        self.seen_live: list[bool] = []

    def complete_batch(self, requests, *, cancels, timeout, on_event=None, joins=None):
        from ironmule_product.errors import BackendUnavailable

        self.batch_calls.append([request.request_id for request in requests])
        self.joined = [request.request_id for request, _ in joins()] if joins is not None else []
        requests = list(requests) + [type("R", (), {"request_id": rid})() for rid in self.joined]
        first = requests[0].request_id
        on_event(first, {"type": "token", "request_id": first, "text": "x", "token_id": 1,
                         "prompt_tokens": 1, "completion_tokens": 1})
        delivered = self.delivered_to(first).wait(timeout=5)  # reaches its caller while the group runs
        self.seen_live.append(delivered)
        if self.fail_after_first:
            raise BackendUnavailable("grouped engine generation failed")
        for request in requests:
            if request.request_id != first:
                on_event(request.request_id, {"type": "token", "request_id": request.request_id, "text": "y",
                                              "token_id": 2, "prompt_tokens": 1, "completion_tokens": 1})
        for request in requests:
            on_event(request.request_id, {"type": "done", "request_id": request.request_id,
                                          "finish_reason": "length", "prompt_tokens": 1, "completion_tokens": 1})
        return [{"request_id": request.request_id, "events": [], "metadata": {}} for request in requests]


def test_a_request_waiting_while_a_streaming_group_runs_joins_it_and_is_retired_once():
    backend = _StreamingTransport()
    service = _service(backend)
    service.policy = ServingPolicy(join=True)  # SERVE8 is opt-in
    first, second, waiting = (_Session(_request(value), None) for value in ("a", "b", "c"))
    service._pending.put(waiting)
    backend.delivered_to = lambda _rid: _watch(service, first)
    service._perform_batch([first, second])
    assert backend.joined == ["c"]
    assert [waiting.events.get_nowait()["type"], waiting.events.get_nowait()["type"]] == ["token", "done"]
    assert service._completed == 3 and service._last_batch_size == 3
    assert service._pending.empty() and service._pending.unfinished_tasks == 0


def _watch(service, session):
    """An event that fires when `session` receives its first frame."""
    fired = threading.Event()
    original = service._emit

    def emit(item, event):
        if item is session:
            fired.set()
        return original(item, event)
    service._emit = emit
    return fired


def test_a_streaming_batch_delivers_each_token_while_the_group_still_runs():
    backend = _StreamingTransport()
    service = _service(backend)
    first, second = _Session(_request("a"), None), _Session(_request("b"), None)
    backend.delivered_to = lambda _rid: _watch(service, first)
    service._perform_batch([first, second])
    assert backend.seen_live == [True]
    assert [first.events.get_nowait()["type"], first.events.get_nowait()["type"]] == ["token", "done"]
    assert [second.events.get_nowait()["type"], second.events.get_nowait()["type"]] == ["token", "done"]
    assert service._completed == 2 and service._failed == 0 and service._batch_count == 1


def test_a_streaming_batch_that_fails_mid_way_reports_to_every_session_once():
    backend = _StreamingTransport(fail_after_first=True)
    service = _service(backend)
    first, second = _Session(_request("a"), None), _Session(_request("b"), None)
    backend.delivered_to = lambda _rid: _watch(service, first)
    service._perform_batch([first, second])
    assert backend.seen_live == [True]
    assert first.events.get_nowait()["type"] == "token"
    assert not isinstance(first.events.get_nowait(), dict)
    assert not isinstance(second.events.get_nowait(), dict)
    assert first.events.empty() and second.events.empty()
    assert service._failed == 2 and service._completed == 0


def test_a_lone_stream_runs_as_a_group_so_the_next_chat_can_join_it():
    backend = _StreamingTransport()
    service = _service(backend)
    service.policy = ServingPolicy(join=True)  # SERVE8 is opt-in
    alone, later = _Session(_request("a"), None), _Session(_request("b"), None)
    assert service._streams_alone(alone)
    assert not _service(_Transport())._streams_alone(alone)  # a buffered backend keeps the single path
    service._pending.put(later)
    backend.delivered_to = lambda _rid: _watch(service, alone)
    service._perform_batch([alone])
    assert backend.batch_calls == [["a"]] and backend.joined == ["b"]
    assert service._completed == 2 and service._pending.unfinished_tasks == 0


class _SlotTransport(_Transport):
    """KB1: a streaming worker whose first member ends before the others, then asks for joiners again."""

    streams_batches = True
    batch_capacity = 2

    def __init__(self, reuses_slots: bool) -> None:
        super().__init__()
        self.reuses_slots = reuses_slots
        self.joined_rounds: list[list[str]] = []

    def complete_batch(self, requests, *, cancels, timeout, on_event=None, joins=None):
        members = [request.request_id for request in requests]

        def done(rid):
            on_event(rid, {"type": "done", "request_id": rid, "finish_reason": "length", "prompt_tokens": 1,
                           "completion_tokens": 1})

        for _ in range(3):  # each round: who may join now, then the oldest member still running ends
            fresh = [request.request_id for request, _ in joins()]
            self.joined_rounds.append(fresh)
            members += fresh
            running = [rid for rid in members if rid not in self.ended]
            if running:
                self.ended.add(running[0])
                done(running[0])
        for rid in members:
            if rid not in self.ended:
                self.ended.add(rid)
                done(rid)
        return [{"request_id": rid, "events": [], "metadata": {}} for rid in members]


def test_a_dense_group_lets_a_newcomer_take_a_freed_slot_and_other_engines_count_members_over_its_life():
    for reuses, expected in ((True, [[], ["c"], ["d"]]), (False, [[], [], []])):
        backend = _SlotTransport(reuses)
        backend.ended = set()
        service = _service(backend)
        service.policy = ServingPolicy(join=True)
        sessions = [_Session(_request(value), None) for value in ("a", "b", "c", "d")]
        for waiting in sessions[2:]:
            service._pending.put(waiting)
        service._perform_batch(sessions[:2])
        assert backend.joined_rounds == expected, reuses
        assert service._completed == 2 + sum(map(len, expected))
        assert service._joined == sum(map(len, expected))  # what /health reports as joined_requests



def test_a_slot_reusing_backend_takes_newcomers_without_the_join_policy_and_others_do_not():
    for reuses, expected in ((True, [[], ["c"], ["d"]]), (False, [[], [], []])):
        backend = _SlotTransport(reuses)
        backend.ended = set()
        service = _service(backend)
        service.policy = ServingPolicy()  # join off, the default since SERVE8
        sessions = [_Session(_request(value), None) for value in ("a", "b", "c", "d")]
        for waiting in sessions[2:]:
            service._pending.put(waiting)
        service._perform_batch(sessions[:2])
        assert backend.joined_rounds == expected, reuses


class _LateJoinTransport(_SlotTransport):
    """The worker ended the run before the join reached it: the joiner comes back unserved."""

    def complete_batch(self, requests, *, cancels, timeout, on_event=None, joins=None):
        members = [request.request_id for request in requests]
        for rid in members:
            on_event(rid, {"type": "done", "request_id": rid, "finish_reason": "length", "prompt_tokens": 1,
                           "completion_tokens": 1})
        late = [request.request_id for request, _ in joins()]  # taken just as the run ended
        self.late = late
        return ([{"request_id": rid, "events": [], "metadata": {}} for rid in members]
                + [{"request_id": rid, "events": [], "metadata": None, "unserved": True} for rid in late])


def test_a_joiner_the_worker_never_served_goes_back_to_the_front_of_the_queue():
    backend = _LateJoinTransport(reuses_slots=True)
    service = _service(backend)
    service.policy = ServingPolicy()
    first, second, waiting, behind = (_Session(_request(value), None) for value in ("a", "b", "c", "d"))
    service._pending.put(waiting)
    service._pending.put(behind)
    service._perform_batch([first, second])
    assert backend.late == ["c", "d"]
    assert [item.request.request_id for item in service._carry] == ["c", "d"]  # in order, before anything new
    assert waiting.events.empty() and not waiting.joined and waiting.outcome is None  # no error, not retired
    assert service._completed == 2 and service._failed == 0 and service._last_batch_size == 2


class _RejectingTransport(_SlotTransport):
    """Protocol 2: the worker rejects member `b` as too long to run, before any token; the others run."""

    def complete_batch(self, requests, *, cancels, timeout, on_event=None, joins=None):
        members = [request.request_id for request in requests]
        on_event("b", {"type": "rejected", "request_id": "b", "code": "invalid_request", "reason": "engine_limit",
                       "limit": 2048})
        self.joined = [request.request_id for request, _ in joins()]  # b's place is free at once
        for rid in [rid for rid in members if rid != "b"] + self.joined:
            on_event(rid, {"type": "done", "request_id": rid, "finish_reason": "length", "prompt_tokens": 1,
                           "completion_tokens": 1})
        return [{"request_id": rid, "events": [], "metadata": {}} for rid in members + self.joined]


def test_a_member_the_worker_rejects_as_too_long_fails_alone_with_a_400_and_frees_its_place():
    from ironmule_product.errors import InvalidRequest

    backend = _RejectingTransport(reuses_slots=True)
    service = _service(backend)
    service.policy = ServingPolicy()
    first, too_long, waiting = (_Session(_request(value), None) for value in ("a", "b", "c"))
    service._pending.put(waiting)
    service._perform_batch([first, too_long])
    from ironmule_product.errors import EngineLimitExceeded

    error = too_long.events.get_nowait()
    assert isinstance(error, InvalidRequest) and error.status == 400 and "2048-token" in str(error)
    assert isinstance(error, EngineLimitExceeded) and error.code == "invalid_request", "another path may hold it"
    assert too_long.events.empty()
    assert backend.joined == ["c"]  # its place went to the next request
    assert [first.events.get_nowait()["type"], waiting.events.get_nowait()["type"]] == ["done", "done"]
    assert service._completed == 2 and service._failed == 1


def test_the_queue_bound_counts_the_work_a_shortest_first_order_moved_aside():
    """Review of 2026-11-08: admission bounded only the queue, and a shortest-first order moves waiting work to the
    carry, so a server set to hold two waiting requests held three. The bound is now on every waiting request."""
    from types import SimpleNamespace

    import pytest

    from ironmule_product.errors import Overloaded
    from ironmule_product.types import ModelSpec

    service = object.__new__(ProductService)
    service.settings = {"max_pending": 2, "request_timeout_s": 120}
    service.spec = ModelSpec("local/test", "r", "/tmp/snapshot", 1)
    service.store = SimpleNamespace(model=lambda _: service.spec)
    service.backend = SimpleNamespace(ready=True, batch_capacity=8)
    service.policy = ServingPolicy(max_width=1, order="sjf")
    service._pending, service._carry, service._sessions = queue.Queue(maxsize=2), deque(), {}
    service._lock, service._closed, service._active = threading.RLock(), threading.Event(), set()
    service._completed = service._failed = service._cancelled = 0
    service._last_batch_size, service._batch_count, service._joined = None, 0, 0
    service.serving_log = service.stability_log = None

    def ask(name):
        return service.stream(GenerationRequest("local/test", (("user", "hi"),), max_tokens=2, request_id=name))

    ask("one"), ask("two")
    running = service._group_for(service._next_session())  # one runs; shortest-first moved the other aside
    ask("three")
    with pytest.raises(Overloaded):
        ask("four")
    assert len(running) == 1 and service._queued()[0] == 2 == service.settings["max_pending"]


def test_gguf_refills_one_bounded_wave_while_an_earlier_request_is_still_running():
    from dataclasses import replace

    from ironmule_product.types import MAX_OUTPUT_TOKENS

    class Straggler(_Transport):
        streams_batches = reuses_slots = True
        batch_capacity = 5

        def complete_batch(self, requests, *, cancels, timeout, on_event, joins):
            def done(rid):
                on_event(rid, {"type": "done", "request_id": rid, "finish_reason": "length",
                               "prompt_tokens": 1, "completion_tokens": 1})

            anchor = requests[0].request_id
            members = [request.request_id for request in requests]
            active = members[1:]
            while active:
                assert len(active) <= self.batch_capacity - 1
                if len(members) == 32 and len(active) >= 2:
                    # The normal group is full over its lifetime. Even though this creates a free
                    # sequence, additional turnover must wait until only the straggler remains.
                    done(active.pop())
                    assert joins() == []
                for rid in active:
                    done(rid)
                active = [request.request_id for request, _ in joins()]
                members.extend(active)
            done(anchor)
            self.members = members
            return [{"request_id": rid, "events": [], "metadata": {}} for rid in members]

    for engine, limit, expected in (("ggml", 4, 37), ("ggml", MAX_OUTPUT_TOKENS, 32), ("dense_stacked", 4, 32)):
        backend = Straggler()
        backend.engine_configuration = engine
        service = _service(backend)
        sessions = [_Session(replace(_request(str(i)), max_tokens=limit), None) for i in range(40)]
        for item in sessions[4:]:
            service._pending.put(item)
        service._perform_batch(sessions[:4])
        assert backend.members == [str(i) for i in range(expected)]
        assert service._completed == expected and service._failed == 0
        assert all(1 < item.width <= backend.batch_capacity for item in sessions[4:expected])
        assert service._next_session().request.request_id == str(expected)


def test_gguf_leaves_a_new_arrival_after_the_straggler_started_for_the_next_batch():
    class Late(_Transport):
        streams_batches = reuses_slots = True
        batch_capacity = 32
        engine_configuration = "ggml"

        def complete_batch(self, requests, *, cancels, timeout, on_event, joins):
            def done(request):
                on_event(request.request_id, {"type": "done", "request_id": request.request_id,
                                              "finish_reason": "length", "prompt_tokens": 1, "completion_tokens": 1})

            for request in requests[1:]:
                done(request)
            service._pending.put(_Session(_request("late"), None))
            assert joins() == []
            done(requests[0])
            return [{"request_id": r.request_id, "events": [], "metadata": {}} for r in requests]

    service = _service(Late())
    service._perform_batch([_Session(_request(str(i)), None) for i in range(32)])
    assert service._completed == 32 and service._failed == 0
    assert service._next_session().request.request_id == "late"


def test_attested_trial_gather_only_waits_to_complete_an_odd_pair(monkeypatch):
    service = _service(_Transport())
    backend = service.backend
    backend.engine_configuration = "ggml"
    backend.ready = True
    backend.ready_payload = {"engine": {"ggml": {"strategy": {"gather": 4}}}}
    for key, value in (("IRONMULE_GGML_REDUCTION_TRIAL", "1"), ("IRONMULE_ARGMAX", "1"), ("IRONMULE_MOE_GATHER", "4")):
        monkeypatch.setenv(key, value)
    first, second = (_Session(_request(value), None) for value in ("a", "b"))
    get = service._pending.get
    waited = []

    def next_item(block=True, timeout=None):
        if timeout is None:
            return get(block=block)
        waited.append(timeout)
        return second

    monkeypatch.setattr(service._pending, "get", next_item)
    assert service._group_for(first) == [first, second]
    assert len(waited) == 1 and 0 < waited[0] <= .004
    assert service._strategy_joins == service._strategy_waits == 1
    service._pending.put(second)
    assert service._group_for(first) == [first, second]
    assert len(waited) == 1
    monkeypatch.setenv("IRONMULE_MOE_GATHER", "2")
    assert service._group_for(first) == [first]
    assert len(waited) == 1
    monkeypatch.setenv("IRONMULE_MOE_GATHER", "4")
    first.deadline = 0.
    assert service._group_for(first) == [first]
    assert len(waited) == 1


def test_private_schedule_requires_explicit_idle_replay_state(monkeypatch):
    service = _service(_Transport())
    seen = []

    def choice(depth, capacity):
        seen.append((depth, capacity))
        return None, False

    monkeypatch.setattr(service, "_strategy_choice", choice)
    first = SimpleNamespace(request=_request("unknown"))
    assert service._group_for(first) == [first]
    first.replay = {"phase": "control"}
    assert service._group_for(first) == [first]
    assert not seen
    first.replay = None
    assert service._group_for(first) == [first]
    assert len(seen) == 1
