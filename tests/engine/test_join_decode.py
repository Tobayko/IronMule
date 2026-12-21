"""Exercise the recurrent scheduler with a checked native-stream stub. No GPU timings."""

import pytest

from ironmule import ggml_engine as ge
from ironmule.ggml_batch import PromptBatch, _Layout
from lab.portable_gpu.strategy_probe import _stagger
from tests.engine.test_load_bins import _check_jobs, _clean, _jobs, _serve
from tests.engine.test_load_bins import trial as streams  # noqa: F401
from tests.engine.test_stagger_cohort import _mixed

COUNTS = ("moe_join_steps", "moe_join_early", "moe_join_late")


@pytest.fixture
def joined(streams, monkeypatch):  # noqa: F811
    engine, calls = streams
    monkeypatch.delenv("IRONMULE_MOE_BINS")
    monkeypatch.delenv("IRONMULE_MOE_COHORT", raising=False)
    monkeypatch.setenv("IRONMULE_MOE_JOIN", "1")
    engine._moe_bins = ge._bin_trial()
    engine._moe_join = ge._join_trial()
    return engine, calls


def _counts(engine):
    prefill = engine.summary()["prefill_batch"]
    return tuple(prefill.get(k) for k in COUNTS)


@pytest.mark.parametrize("limit,columns,ordered", [(12, True, False), (32, False, True)])
def test_staggered_waves_preserve_prefill_calls_slots_emissions_and_token_positions(
        joined, monkeypatch, limit, columns, ordered):
    engine, calls = joined
    engine._moe_ordered = ordered
    if columns:
        engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.batch_cap)
    monkeypatch.setattr(ge.time, "sleep", lambda _: pytest.fail("unexpected admission wait"))
    engine.run(_mixed())
    assert _counts(engine) == (0, 0, 0)
    for split, pairs, counters in [(2, 5, (0, 0, 0)), (7, 5, (1, 7, 9)), (10, 4, (2, 17, 15))]:
        for enabled in (False, True):
            engine._moe_join = enabled
            calls.clear()
            observations = []
            engine.observer = lambda rows, prompts, *_, seen=observations: seen.append((rows, prompts))
            emissions = []
            jobs = _mixed()
            for job in jobs:
                job.limit = limit
                job.emit = emissions.append
            before = engine.prefill_batch_calls, engine.compact_rows
            _stagger(engine, jobs, split)
            _check_jobs(engine, jobs)
            assert engine.prefill_batch_calls - before[0] == pairs
            assert engine.compact_rows - before[1] == len(emissions) == 16 * limit
            assert not engine.full_fallback_rows
            assert observations == [(0, len(call)) if call[0][1] == 0 else (len(call), 0) for call in calls]
            assert all(call[0][1] == 0 for call in calls[:16 - pairs])
            if not enabled:
                assert _counts(engine) == (None, None, None)
                control = list(calls), list(emissions)
                continue
            assert _counts(engine) == counters
            if split == 2:
                assert (calls, emissions) == control
                continue
            assert calls[:16 - pairs] == control[0][:16 - pairs]
            assert emissions[:16] == control[1][:16]
            assert len(control[0][16 - pairs]) == split
            decode = calls[16 - pairs:]
            assert len(decode) == limit - 1 and len(calls) == len(control[0]) - 1
            owners = {seq: token for call in calls[:16 - pairs] for token, pos, seq in call if pos == 0}
            for index, call in enumerate(decode, 1):
                assert call == [(base + index, len(jobs[base // 100 - 1].ids) + index - 1, seq)
                                for seq, base in sorted(owners.items())]


def test_only_first_opportunity_counts_even_after_more_arrivals_and_different_limits(joined):
    engine, calls = joined
    jobs = _jobs([2, 2, 64, 64, 3, 5, 6, 12])
    jobs[0].limit, jobs[3].limit = 2, 64
    waves = iter((jobs[1:3], jobs[3:5], jobs[5:]))
    served = engine.run(jobs[:1], admit=lambda _: next(waves, []))
    assert all(a is b for a, b in zip(served, jobs, strict=True))
    assert _counts(engine) == (1, 3, 2)
    assert len(next(c for c in calls if c[0][1])) == 5
    _check_jobs(engine, jobs)


@pytest.mark.parametrize("case", ["one_late", "second_token", "cancel_late", "cancel_early", "probe",
                                  "long", "single", "short_limit", "long_limit", "fallback", "early_eos"])
def test_rejected_join_preserves_every_native_call(joined, case):
    engine, calls = joined
    traces = []
    for enabled in (False, True):
        engine._moe_join = enabled
        jobs = _jobs([26, 26, 31, 31, 35, 55])
        if case == "cancel_late":
            jobs[-1].cancelled = lambda: True
        if case == "cancel_early":
            jobs[0].cancelled = lambda saved=jobs: bool(saved[-1].first_ns)
        if case == "probe":
            jobs[-1].hardware_probe = True
        if case in ("long", "single"):
            jobs[0].ids = [100] * (65 if case == "long" else 1)
        if case in ("short_limit", "long_limit"):
            jobs[-1].limit = 1 if case == "short_limit" else 65
        if case == "fallback":
            engine.full_fallback_rows = 1
        if case == "early_eos":
            engine.L.llama_vocab_is_eog = lambda _, token: token == 201
        calls.clear()
        _serve(engine, jobs, 5 if case == "one_late" else 3, 2 if case == "second_token" else 1)
        traces.append((list(calls), [(j.tokens, j.reason) for j in jobs]))
    assert traces[0] == traces[1]
    assert _counts(engine) == (0, 0, 0)


def test_failed_join_discards_every_stream_before_clean_retry(joined, monkeypatch):
    engine, _ = joined
    decode = engine.L.llama_decode

    def fail(ctx, batch):
        status = decode(ctx, batch)
        return 2 if batch.n_tokens == 16 else status

    with monkeypatch.context() as patch:
        patch.setattr(engine.L, "llama_decode", fail)
        with pytest.raises(RuntimeError, match="llama_decode failed"):
            _stagger(engine, _mixed(), 7)
    assert _counts(engine) == (0, 0, 0)
    _clean(engine)
    jobs = _mixed()
    _stagger(engine, jobs, 7)
    _check_jobs(engine, jobs)
    assert _counts(engine) == (1, 7, 9)


def test_fallback_during_late_prefill_preserves_tokens_and_excludes_join(joined, monkeypatch):
    engine, calls = joined
    logits = engine.np.zeros(engine.n_vocab, dtype=engine.np.float32)
    logits[401] = 1
    monkeypatch.setattr(engine.L, "llama_get_logits_ith", lambda *_: engine.np.ctypeslib.as_ctypes(logits))
    compact = engine._argmax_only.token

    def fallback(ctx, index):
        token = compact(ctx, index)
        return -1 if token == 401 else token

    monkeypatch.setattr(engine._argmax_only, "token", fallback)
    jobs = _jobs([26, 26, 31, 31, 35, 55])
    _serve(engine, jobs, 3)
    _check_jobs(engine, jobs)
    assert engine.full_fallback_rows == 1
    assert len(next(c for c in calls if c[0][1])) == 3
    assert _counts(engine) == (0, 0, 0)


def test_requires_unmodified_slots_and_greedy_cold_streams(joined, monkeypatch):
    engine, _ = joined
    active = dict(enumerate(_jobs([26, 26, 31, 31, 35, 55])))
    for job in active.values():
        job.tokens = [job.ids[-1] + 1]
        job.first_ns = 100
    engine._free = list(range(6, engine.seqs))
    fresh = [(i, active[i], 0) for i in range(3, 6)]
    order = [0, 1, 2]
    assert engine._join_ready(order, fresh, active)
    assert not engine._join_ready(order, fresh[::-1], active)
    assert not engine._join_ready(order, [(3, active[3], 1), *fresh[1:]], active)
    assert not engine._join_ready([0, 1, 3], fresh, active)
    for name, value in (("_moe_bins", True), ("_moe_cohort", 7), ("_moe_short", 3), ("_moe_lead", 1),
                        ("_moe_triple", True), ("prefill_batch", False), ("pack", True), ("prefix_reuse", True),
                        ("pool", True), ("recurrent", False), ("gpu_layers", 0), ("settings", {"kv_unified": True}),
                        ("_kept", {0: [1]}), ("_argmax_only", None), ("policy", True), ("pilot", True),
                        ("drafter", True), ("collective", True), ("pad_to", {3: 6}), ("admission_ubatch", 5),
                        ("admission_budgets", {"small": 512}), ("_free", [2] + engine._free)):
        with monkeypatch.context() as patch:
            patch.setattr(engine, name, value, raising=False)
            assert not engine._join_ready(order, fresh, active), name
    active[1].reused = 1
    assert not engine._join_ready(order, fresh, active)


def test_gate_and_conflicting_modes(joined, monkeypatch, tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture")
    monkeypatch.setattr(ge, "machine_key", lambda: "fixture")
    key = ge.gate_key(str(model), str(model))
    with monkeypatch.context() as patch:
        patch.delenv("IRONMULE_MOE_JOIN")
        assert ge._join_trial() is False and key != ge.gate_key(str(model), str(model))
    for field, mode in (("JOIN", "0"), ("JOIN", "01"), ("JOIN", "2"), ("JOIN", "True"), ("COHORT", "7"),
                        ("BINS", "late-bins-v1"), ("LEAD", "1"), ("SHORT", "3"), ("TRIPLE", "1")):
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="join"):
            patch.setenv(f"IRONMULE_MOE_{field}", mode)
            ge.gate_key(str(model), str(model))


def test_actual_three_way_probe_records_only_executed_join_steps(joined):
    from lab.portable_gpu.strategy_probe import _mixed_panel

    engine, calls = joined

    class Encoder:
        def encode(self, text, **_):
            return [100 * (1 + int(text.split()[2].split("-")[1]))] * 128

    def panel(active):
        engine._moe_join = active
        return _mixed_panel(engine, ge.Job, Encoder(), True, (0, 0), split_hashes=True,
                            short_counter=lambda: 39 * sum(len(call) > 16 for call in calls), stagger=7)

    control = panel(False)
    assert "join_steps" not in control and "joined" not in control["stagger"]
    candidate = panel(True)
    assert candidate["join_steps"] == [0, 1] and candidate["stagger"]["joined"] == 1
    assert candidate["stagger"]["digest"] == control["stagger"]["digest"]
    assert candidate["stagger"]["short_calls"] == control["stagger"]["short_calls"] == 429
    for field in ("split_digests", "digest", "short_calls"):
        assert candidate[field] == control[field]
    assert _counts(engine) == (2, 17, 15)
    _clean(engine)
