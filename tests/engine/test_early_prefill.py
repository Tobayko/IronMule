"""Early notification is optional, ordered per stream and never authorizes speculative KV changes."""
import os
from types import SimpleNamespace

import pytest

from ironmule import ggml_argmax, ggml_engine as ge
from tests.engine.test_ggml_engine import _streams_engine, _stub_engine


class Function:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args):
        return self.fn(*args)


def library(version=2):
    state = SimpleNamespace(enabled=0, notify=None, outputs={})
    state.ironmule_argmax_only_version = Function(lambda: version)
    state.ironmule_set_argmax_only = Function(lambda value: setattr(state, "enabled", value))
    state.ironmule_set_argmax_callback = Function(lambda fn: setattr(state, "notify", fn))
    state.ironmule_get_argmax_token = Function(lambda ctx, row: state.outputs.get(row, -1))
    return state


def packed(monkeypatch, during=None):
    engine, calls, _ = _stub_engine()
    engine.settings = {"kv_unified": False}
    engine.L.llama_vocab_bos = lambda vocab: 1
    engine.batch_cap, engine.pack = 256, True
    engine._early_prefill = True
    lib = library()
    engine.L._lib = lib
    monkeypatch.setenv("IRONMULE_ARGMAX", "1")
    engine._argmax_only = ggml_argmax.load(engine.L)
    log = []
    original = engine.L.llama_decode

    def decode(ctx, batch):
        log.append("start")
        status = original(ctx, batch)
        lib.outputs = {}
        if lib.enabled:
            for i in reversed(range(batch.n_tokens)):
                if batch.logits[i]:
                    lib.outputs[i] = 7
                    if lib.notify:
                        lib.notify(i, 7)
            if lib.notify and during:
                status = during(lib, batch)
        log.append("return")
        return status

    engine.L.llama_decode = decode
    return engine, lib, log, calls


def test_legacy_float_and_missing_abi_use_full_logits(monkeypatch):
    monkeypatch.setenv("IRONMULE_ARGMAX", "1")
    assert ggml_argmax.load(SimpleNamespace(_lib=library(1))) is None
    assert ggml_argmax.load(SimpleNamespace()) is None
    old = library()
    del old.ironmule_get_argmax_token
    assert ggml_argmax.load(SimpleNamespace(_lib=old)) is None
    monkeypatch.setenv("IRONMULE_ARGMAX", "0")
    assert ggml_argmax.load(SimpleNamespace(_lib=library())) is None


def test_native_output_options_bind_measurements_without_generated_kernels(monkeypatch):
    from ironmule import ggml_binary

    monkeypatch.setattr(ge, "ggml_devices", lambda: [])
    monkeypatch.setattr(ggml_binary, "identity", lambda: {})
    for key in ("IRONMULE_KG_LIB", "IRONMULE_EARLY_PREFILL", "IRONMULE_ARGMAX"):
        monkeypatch.delenv(key, raising=False)
    normal = ge.machine_key()
    monkeypatch.setenv("IRONMULE_ARGMAX", "0")
    assert ge.machine_key() != normal
    monkeypatch.setenv("IRONMULE_ARGMAX", "1")
    assert ge.machine_key() == normal
    monkeypatch.setenv("IRONMULE_EARLY_PREFILL", "1")
    assert ge.machine_key() != normal


def test_full_logits_starting_with_zero_are_distinct_from_token_zero(monkeypatch):
    engine, lib, _, _ = packed(monkeypatch)
    engine.L.llama_decode = lambda *_: 0
    lib.outputs = {0: 0}  # first output compact token zero, second full row [0, ..., 1, ...]
    assert engine._decode([(1, 0, 0, True), (2, 0, 1, True)]) == [0, 7]
    assert engine.compact_rows == engine.full_fallback_rows == 1
    lib.outputs[1] = engine.n_vocab
    with pytest.raises(RuntimeError, match="invalid native"):
        engine._decode([(1, 0, 0, True), (2, 0, 1, True)])
    assert not lib.enabled and engine._argmax_only is None and not engine._early_prefill


def test_sparse_reordered_callbacks_validated_at_startup(monkeypatch):
    engine, lib, _, _ = packed(monkeypatch)
    monkeypatch.setenv("IRONMULE_EARLY_PREFILL", "1")
    assert engine._check_argmax() and engine._early_prefill
    monkeypatch.delenv("IRONMULE_EARLY_PREFILL")
    assert engine._check_argmax() and not engine._early_prefill
    monkeypatch.setenv("IRONMULE_EARLY_PREFILL", "1")
    lib.ironmule_get_argmax_token = Function(lambda *_: 3)
    assert engine._check_argmax() is None and not engine._early_prefill


def test_packed_emits_while_native_runs_exactly_once_and_defers_terminal(monkeypatch):
    engine, lib, log, _ = packed(monkeypatch)
    seen = [[], [], []]
    def emit(i, token):
        seen[i].append(token)
        log.append(i)
    jobs = [ge.Job([i + 1] * n, 1 if i == 2 else 3, lambda token, i=i: emit(i, token))
            for i, n in enumerate((6, 2, 9))]
    engine.run(jobs)
    assert log[:5] == ["start", 0, 1, "return", 2]
    assert seen == [job.tokens for job in jobs] == [[7] * 3, [7] * 3, [7]]
    assert engine.early_tokens == 2 and not lib.notify and not lib.enabled
    assert engine.free_slots() == engine.seqs


@pytest.mark.parametrize("error", ["foreign", "duplicate", "mismatch", "native", "callback"])
def test_failed_notification_never_replays_or_keeps_partial_kv(monkeypatch, error):
    def fail(lib, batch):
        if error == "foreign":
            lib.notify(0, 4)
        if error == "duplicate":
            lib.notify(batch.n_tokens - 1, 7)
        if error == "mismatch":
            lib.outputs[batch.n_tokens - 1] = 3
        return -2 if error == "native" else 0
    engine, lib, _, calls = packed(monkeypatch, fail)
    seen = []

    def emit(value):
        seen.append(value)
        if error == "callback":
            raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError):
        engine.run([ge.Job([5, 6], 4), ge.Job([8, 9, 10], 4, emit=emit)])
    assert seen == [7] and len(calls) == 1
    assert not lib.enabled and not lib.notify
    assert not engine._kept and engine.free_slots() == engine.seqs
    if error in ("foreign", "duplicate", "mismatch"):
        assert not engine._early_prefill
    assert engine.run([ge.Job([4, 5], 1)])[0].tokens == [7]


def test_cancel_after_first_notification_suppresses_later_output(monkeypatch):
    engine, _, _, _ = packed(monkeypatch)
    seen = []
    first = ge.Job([1, 2, 3], 3, emit=seen.append, cancelled=lambda: bool(seen))
    second = ge.Job([4, 5], 3)
    engine.run([first, second])
    assert first.reason == "cancelled" and seen == [7]
    assert second.tokens == [7] * 3 and engine.free_slots() == engine.seqs


def test_independent_streams_start_shortest_first_and_release_all_after_failure():
    engine, calls, _ = _streams_engine()
    delivered = []
    engine.run([ge.Job([8] * n, 2, lambda _, n=n: delivered.append(n)) for n in (6, 2, 4)])
    assert delivered[:3] == [2, 4, 6] and [len(c) for c in calls[:3]] == [2, 4, 6]
    engine.L.llama_decode = lambda *_: -1
    with pytest.raises(RuntimeError, match="llama_decode"):
        engine.run([ge.Job([12] * n, 2) for n in (2, 3, 5)])
    assert engine.free_slots() == engine.seqs and not engine._kept


def test_single_row_streams_still_coalesce():
    engine, calls, _ = _streams_engine()
    engine.run([ge.Job([n], 1) for n in (3, 5, 7)])
    assert len(calls) == 1 and len(calls[0]) == 3


@pytest.mark.integration
def test_native_packed_early_emission_matches_full_logits(monkeypatch):
    path = os.environ.get("IRONMULE_AM1_TEST_GGUF")
    if not path:
        pytest.skip("set IRONMULE_AM1_TEST_GGUF with an AM1 v2 CPU build")
    from ironmule.ggml_batch import PromptBatch

    monkeypatch.setattr(ge, "PILOT", False)
    monkeypatch.setattr(ge, "GPU_LAYERS", "0")
    monkeypatch.setenv("IRONMULE_EARLY_PREFILL", "1")
    e = ge.GgmlEngine(path, threads=1, seqs=4, seq_ctx=1024, speculate=False, kv_unified=False)
    try:
        # Force the otherwise GPU-only packed branch for this CPU integration test.
        e.pack = True
        native = e._check_argmax()
        assert native and e._early_prefill
        e._prompt_batch = PromptBatch.create(type(e.batch), e.batch_cap)
        ids = e.tokenize(ge.CHECK_TEXT) * 32
        def wave(am):
            e._clear()
            e._argmax_only = am
            seen = [[] for _ in range(4)]
            jobs = [ge.Job(ids[i:i + n], 4, seen[i].append) for i, n in enumerate((320, 32, 320, 32))]
            e.run(jobs)
            assert seen == [j.tokens for j in jobs]
            return [(j.tokens, j.reason) for j in jobs]
        assert wave(None) == wave(native)
        assert e.early_tokens and e.free_slots() == 4
    finally:
        e.close()


def test_recurrent_trial_refuses_partial_compact_dispatch_even_with_correct_answers(monkeypatch):
    engine, lib, _, calls = packed(monkeypatch)
    engine.recurrent = True
    engine.pack = False
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    assert engine._check_argmax()
    assert [seq for _, _, seq in calls[-1]] == [2] * 35 + [0] * 13
    # Row 8 goes through the full logits path. Token 7 remains correct but this
    # cannot qualify an experiment measuring exclusively compact outputs.
    lib.ironmule_get_argmax_token = Function(lambda ctx, row: -1 if row == 8 else lib.outputs[row])
    assert engine._check_argmax() is None
    assert engine.full_fallback_rows == 1
