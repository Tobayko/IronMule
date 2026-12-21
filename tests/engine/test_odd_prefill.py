"""CPU protocol tests for the first odd long prefix, without a model or CUDA."""
import json
import os
from types import SimpleNamespace

import pytest
from test_mixed_probe import worker  # noqa: F401
from test_prefill_rendezvous import Clock, FixtureEngine
from test_product_batch_protocol import _request, _spec

from ironmule import arrival_policy, ggml_engine
from ironmule_product import backend
from ironmule_product import ggml_bridge as bridge


@pytest.fixture
def profile(monkeypatch):
    flags = {"IRONMULE_TRIAL_GROUP_PREFILL": "1", "IRONMULE_ARGMAX": "1",
             "IRONMULE_GGML_REDUCTION_TRIAL": "1", "IRONMULE_MOE_PAIR": "first-long-v1",
             "IRONMULE_MOE_DISPATCH": arrival_policy.NATIVE_FIRST, "IRONMULE_MOE_DUAL": arrival_policy.DUAL,
             "IRONMULE_MOE_ARRIVALS": arrival_policy.DRAIN, "IRONMULE_MOE_PARITY": arrival_policy.PARITY}
    for key, value in flags.items():
        monkeypatch.setenv(key, value)
    return {"layout": {"dual": True, "short_bits": [0, 1, 2]}, "gather": 0, "gather_map": [0]*8}


class Engine(FixtureEngine):
    seqs = free = 16
    closed = False

    def run(self, jobs, *, admit):
        # GGML calls admit before claiming slots for the starting jobs.
        served = list(jobs) + admit(self.free)
        served += admit(1)
        for job in served:
            job.reason = "length"
        return served

    def tokenize(self, text):
        return [1]

    def eog(self, token):
        return token == 0

    def close(self):
        self.closed = True


def _worker(monkeypatch, profile, engine):
    monkeypatch.setattr(ggml_engine, "GgmlEngine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(ggml_engine, "file_sha256", lambda _: bridge._PAIR_MODEL)
    monkeypatch.setattr(bridge, "_native_strategy", lambda _: profile)
    for name in ("_layout_counter", "_short_counter"):
        monkeypatch.setattr(bridge, name, lambda *_: lambda: 0)
    monkeypatch.setattr(bridge, "time", Clock())
    tokenizer = SimpleNamespace(encode=lambda *a, **k: [1], eos_token_ids=[0], decode=lambda *_: "")
    state = bridge.GgmlBridge("fixture", tokenizer, speculate=False)
    state.metadata = dict
    return state


@pytest.mark.parametrize("enabled", [False, True])
def test_three_plus_one_reaches_the_real_ggml_admission_loop(worker, profile, monkeypatch, enabled):  # noqa: F811
    # The GGML decode and clock are stand-ins. The engine assigns real
    # stream IDs, groups the prefills and reclaims the sequences itself.
    if not enabled:
        monkeypatch.delenv("IRONMULE_MOE_PARITY")
    worker.tokenize = lambda text: [1]
    worker.eog = lambda token: token == 0
    worker.summary = lambda: {"steps": worker.steps, "speculation": None, "prefill_batch": {}}
    worker._moe_burst = True
    state = _worker(monkeypatch, profile, worker)
    receipts = []

    def admit(free):
        receipts.append((free, worker.prefill_batch_calls))
        return [([2]*149, 3, None)] if len(receipts) == 2 else []

    results = state.generate_streamed_batch([[1]*149]*3, 3, admit=admit)
    assert receipts[:2] == [(16, 0), (16, 0) if enabled else (13, 1)]
    assert worker.prefill_batch_calls == (2 if enabled else 1)
    assert worker.prefill_batch_rows == (596 if enabled else 298)
    assert len(results) == 4 and all(r.tokens == [7]*3 and r.finish_reason == "length" for r in results)
    assert worker.free_slots() == worker.seqs and not worker._kept


@pytest.mark.parametrize("width", range(3, 16, 2))
def test_one_odd_window_then_no_retry_even_when_a_join_is_immediate(monkeypatch, profile, width):
    state = _worker(monkeypatch, profile, Engine())
    seen = []

    def admit(free):
        seen.append((free, bridge.time.ns))
        return [([2]*149, 4, None)] if len(seen) in (3, 5) else []

    before = state.counters()["prefill_batch"]
    for _ in range(2):
        results = state.generate_streamed_batch([[1]*149]*width, 8, admit=admit)
        assert len(results) == width + 1
    assert seen == [(16, 0), (16, 250000), (16, 500000), (1, 500000), (16, 500000), (1, 500000)]
    assert state._odd_counts == {"odd_checks": 2, "odd_waits": 1, "odd_caught": 1, "odd_max_us": 500}
    assert not any(state._pair_counts.values())
    assert before["odd_checks"] == 0 and state.counters()["prefill_batch"]["odd_checks"] == 2
    state.generate_streamed_batch([[1]*149], 8, admit=lambda _: [])
    assert state._pair_counts["pair_waits"] == 1 and state._odd_counts["odd_waits"] == 1
    state.close()
    assert state._engine.closed


@pytest.mark.parametrize("reason", ["v8", "even", "short", "mixed", "probe", "cancelled", "full", "direct"])
def test_ineligible_prefix_never_waits(monkeypatch, profile, reason):
    if reason == "v8":
        monkeypatch.delenv("IRONMULE_MOE_PARITY")
    engine = Engine()
    state = _worker(monkeypatch, profile, engine)
    if reason == "full":
        engine.free = 3
    prompts = [[1]*n for n in {"even": [149]*4, "short": [64]*3, "mixed": [149, 149, 148]}.get(reason, [149]*3)]
    generate = state.generate_many if reason == "direct" else state.generate_streamed_batch
    generate(prompts, 8, admit=lambda _: [],
             hardware_probes=[False, False, True] if reason == "probe" else None,
             cancelled=[None, None, lambda: True] if reason == "cancelled" else None)
    assert not bridge.time.ns and not any(state._pair_counts.values())
    receipt = state.counters()["prefill_batch"]
    if reason == "v8":
        assert not set(receipt).intersection(bridge._ODD_FIELDS)
    else:
        assert all(receipt[key] == 0 for key in bridge._ODD_FIELDS)


@pytest.mark.parametrize("fault", ["cancel", "shutdown", "oversleep", "timeout"])
def test_no_retry_after_cancellation_or_expiry(monkeypatch, profile, fault):
    state = _worker(monkeypatch, profile, Engine())
    clock = bridge.time
    seen = []

    def admit(free):
        seen.append((free, clock.ns))
        return []

    if fault == "oversleep":
        clock.sleep = lambda _: setattr(clock, "ns", 2_500_000)
    elif fault == "shutdown":
        clock.sleep = lambda _: state._stop.set()
    state.generate_streamed_batch([[1]*65]*3, 8, admit=admit,
                                  cancelled=[None, lambda: fault == "cancel" and clock.ns > 0, None])
    assert [t for free, t in seen if free == 16] == ([250000*i for i in range(8)] if fault == "timeout" else [0])
    assert state._odd_counts == {"odd_checks": 1, "odd_waits": 1, "odd_caught": 0,
                                 "odd_max_us": 1750 if fault == "timeout" else 0}


@pytest.mark.parametrize("fault", ["paid", "layout", "version", "native", "pair", "capacity"])
def test_unbound_worker_is_closed_before_service(monkeypatch, profile, fault):
    engine = Engine()
    if fault == "paid":
        profile.update(gather=2, gather_map=[0]*7 + [2])
    elif fault == "layout":
        profile["layout"]["dual"] = 1
    elif fault == "capacity":
        engine.seqs = 8
    else:
        field = {"version": "PARITY", "native": "DISPATCH", "pair": "PAIR"}[fault]
        monkeypatch.setenv("IRONMULE_MOE_" + field, "other")
    with pytest.raises(ValueError, match="odd prefill"):
        _worker(monkeypatch, profile, engine)
    assert engine.closed


@pytest.mark.parametrize("width,enabled", [(1, True), (3, True), (4, True), (3, False)])
def test_pipe_uses_submillisecond_tick_only_until_first_frame(monkeypatch, profile, width, enabled):
    if not enabled:
        monkeypatch.delenv("IRONMULE_MOE_PARITY")
    client = backend.MLXWorkerClient(_spec(), execution_variant="current_engine", engine_configuration="ggml",
                                     ggml_gguf="fixture", ggml_gate={"passes": True}, ggml_sequences=16)
    client._ready_payload = {"device": "gpu", "engine": {"ggml": {
        "strategy": profile, "gguf_sha256": bridge._PAIR_MODEL, "trial": {"argmax_on_device": True}}}}
    sent, ticks = [], []
    ids = [str(i) for i in range(width)]
    read, write = os.pipe()
    client._process = SimpleNamespace(stdout=SimpleNamespace(fileno=lambda: read), poll=lambda: None)

    def emit(frames):
        batch = sent[0]["batch_id"]
        os.write(write, b"".join((json.dumps(dict(frame, batch_id=batch)) + "\n").encode() for frame in frames))

    def send(command, deadline):
        sent.append(command)
        if command["type"] == "join_batch":
            assert len(ticks) == 1 and command["requests"][0]["request_id"] == "later"
            ids.append("later")
            emit([{"type": "token", "request_id": "0", "prompt_tokens": 149,
                   "completion_tokens": 1, "text": "x", "token_id": 1}])

    def joins():
        return [(_request("later", stream=True), None)] if ticks and len(sent) == 1 else []

    def observe(original):
        def select(self, timeout):
            ticks.append((type(self), timeout))
            assert len(ticks) <= 2
            if len(ticks) == 2:
                emit([{"type": "done", "request_id": rid, "finish_reason": "length", "prompt_tokens": 149,
                       "completion_tokens": 1, "variant": "current_engine", "engine": {}} for rid in ids]
                     + [{"type": "batch_done", "request_ids": ids}])
            return original(self, timeout)
        return select

    monkeypatch.setattr(client, "_send", send)
    for selector in (backend.selectors.SelectSelector, backend.selectors.DefaultSelector):
        monkeypatch.setattr(selector, "select", observe(selector.select))
    try:
        rows = client.complete_batch([_request(rid, stream=True) for rid in ids], joins=joins,
                                     on_dispatched=lambda: None)
        assert [row["request_id"] for row in rows] == ids and len(rows) == width + 1
        assert [command["type"] for command in sent] == ["generate_batch", "join_batch"]
        assert not client._stream_active
        normal = (backend.selectors.DefaultSelector, .002)
        early = (backend.selectors.SelectSelector, .00025)
        assert ticks == [early if enabled and width % 2 else normal, normal]
    finally:
        os.close(read)
        os.close(write)


def test_high_descriptor_is_not_passed_to_select_and_keeps_deadline(monkeypatch):
    clock = Clock()
    client = backend.MLXWorkerClient(_spec())
    client._process = SimpleNamespace(stdout=SimpleNamespace(fileno=lambda: 2048))

    def empty(fd, size):
        assert fd == 2048
        raise BlockingIOError

    monkeypatch.setattr(backend, "os", SimpleNamespace(read=empty, set_blocking=lambda *_: None))
    monkeypatch.setattr(backend, "time", clock)
    with pytest.raises(backend.RequestTimeout):
        client._read_event(.0004, on_tick=lambda: None, early_join=True)
    assert clock.ns == 400_000
