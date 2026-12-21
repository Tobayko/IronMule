"""Late slot assignments on the checked split-KV stub. These tests do not measure throughput."""

from types import SimpleNamespace

import pytest

from ironmule import ggml_engine as ge
from ironmule.ggml_batch import PromptBatch, _Layout
from lab.portable_gpu.strategy_probe import _INTERLEAVE, _prompts, _stagger
from tests.engine.test_moe_prefill import _wide_engine


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    monkeypatch.setenv("IRONMULE_GGML_PREFILL_BATCH", "1")
    monkeypatch.setenv("IRONMULE_MOE_BINS", "late-bins-v1")
    for mode in ("LEAD", "SHORT", "TRIPLE"):
        monkeypatch.setenv(f"IRONMULE_MOE_{mode}", "0")
    monkeypatch.setattr(ge, "PROMPT_BUDGET", 0)
    engine, calls = _wide_engine()
    engine._moe_bins = ge._bin_trial()
    engine.gpu_layers = 999
    engine._threadpool = None
    engine.pad_prices = {}
    engine.seq_ctx = engine.batch_cap = 1024
    engine.batch = type(engine.batch)(1024)
    engine.seqs = 16
    engine._free = list(range(engine.seqs))
    # Each prompt produces a different continuation. Crossed output rows must fail.
    engine.n_vocab = 2048
    engine._argmax_only = SimpleNamespace(
        decode=lambda fn, ctx, batch, notify: fn(ctx, batch),
        token=lambda ctx, index: calls[-1][index][0] + 1,
    )
    return engine, calls


def _jobs(lengths):
    return [ge.Job([100 * (i + 1)] * length, 6 if length == 55 else 3) for i, length in enumerate(lengths)]


def _clean(engine):
    assert engine._free == list(range(16)) and not engine._kept
    assert all(engine.L.llama_memory_seq_pos_max(engine.memory, seq) == -1 for seq in range(16))
    assert not engine.reused_tokens


def _check_jobs(engine, jobs):
    _clean(engine)
    for job in jobs:
        assert job.reason == "length" and not job.reused
        assert job.tokens == [job.ids[0] + i + 1 for i in range(job.limit)]


@pytest.mark.parametrize("ordered,columns", [(False, False), (True, True)])
def test_staggered_probe_preserves_pairs_and_compacts_longest_live_streams(trial, ordered, columns):
    engine, calls = trial
    engine._moe_ordered = ordered
    if columns:
        engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.batch_cap)
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: list(range(128)))
    for count, (split, pairs, rows) in enumerate(((2, 5, 394), (10, 4, 342)), 1):
        prompts = _prompts(tokenizer, 16, True, count + 1, modern=True)
        for enabled in (False, True):
            calls.clear()
            engine._moe_bins = enabled
            before = engine.prefill_batch_calls, engine.prefill_batch_rows, engine.moe_column_calls
            jobs = _jobs([len(prompts[i]) for i in _INTERLEAVE])
            _stagger(engine, jobs, split)
            _check_jobs(engine, jobs)
            assert engine.prefill_batch_calls - before[0] == pairs
            assert engine.prefill_batch_rows - before[1] == rows
            assert engine.moe_column_calls - before[2] == (pairs if columns else 0)
            positions = [[(tok, seq) for tok, pos, seq in call if pos == 0] for call in calls]
            slots = dict(item for call in positions for item in call)
            assert sorted(slots.values()) == list(range(16))
            assert all(len(call) < 2 or call[1][1] == call[0][1] + 1 for call in positions)
            prefill = [[token for token, _ in call] for call in positions]
            summary = engine.summary()["prefill_batch"]
            if not enabled:
                assert "moe_bin_moves" not in summary
                original = prefill
                continue
            assert summary["moe_bin_moves"] == count
            assert prefill == original
            first = sorted(jobs[:split], key=lambda j: len(j.ids))
            late = sorted(jobs[split:], key=lambda j: -len(j.ids))
            assert [slots[j.ids[0]] for j in first + late] == list(range(16))
            # The five longest prompts remain active after all shorter ones finish.
            longest = [slots[j.ids[0]] for j in first + late if len(j.ids) == 55]
            assert longest == list(range(longest[0], longest[0] + 5))
            assert any([seq for _, _, seq in call] == longest for call in calls)


def _serve(engine, jobs, split, delay=1):
    pending = jobs[split:]

    def admit(room):
        if len(jobs[0].tokens) < delay:
            return []
        rows = pending[:room]
        del pending[:room]
        return rows

    served = engine.run(jobs[:split], admit=admit)
    assert not pending and all(a is b for a, b in zip(served, jobs, strict=True))
    _clean(engine)


@pytest.mark.parametrize("lengths,split,delay", [
    ([26, 55, 26, 55], 4, 1), ([55, 26, 55], 1, 1), ([26, 55, 55], 2, 1),
    ([26, 55, 26, 55], 2, 2), ([26, 55, 55, 55], 2, 1), ([26, 55, 26, 54], 2, 1),
    ([1, 55, 26, 55], 2, 1), ([26, 65, 26, 65], 2, 1), ([149] * 16, 2, 1),
])
def test_noop_preserves_every_native_row(trial, lengths, split, delay):
    engine, calls = trial
    traces = []
    for enabled in (False, True):
        engine._moe_bins = enabled
        calls.clear()
        jobs = _jobs(lengths)
        _serve(engine, jobs, split, delay)
        _check_jobs(engine, jobs)
        assert not engine.moe_bin_moves
        traces.append(list(calls))
    assert traces[0] == traces[1]


def test_exact_boundaries_require_cold_contiguous_independent_slots(trial, monkeypatch):
    engine, _ = trial
    jobs = _jobs([2, 64, 2, 64])
    active = dict(enumerate(jobs[:2]))
    for job in active.values():
        job.first_ns = 1
        job.tokens = [7]
    fresh = [(2, jobs[2], 0), (3, jobs[3], 0)]
    engine._free = list(range(4, 16))
    for field, mode in (("_moe_bins", False), ("_moe_lead", 1), ("_moe_short", 3), ("_moe_triple", True),
                        ("gpu_layers", 0), ("settings", {"kv_unified": True}), ("recurrent", False),
                        ("_argmax_only", None), ("pack", True), ("prefill_batch_long", True), ("prefill_batch", False),
                        ("prefix_reuse", True), ("_kept", {2: [1]}), ("pool", True), ("pilot", True), ("policy", True),
                        ("drafter", True), ("admission_budgets", {"other": 1}), ("_free", [2, 4])):
        with monkeypatch.context() as patch:
            patch.setattr(engine, field, mode)
            assert engine._late_bins(active, fresh) is fresh
    with monkeypatch.context() as patch:
        patch.setattr(ge, "PROMPT_BUDGET", 512)
        assert engine._late_bins(active, fresh) is fresh
    for invalid in ([(2, jobs[2], 1), fresh[1]], [(1, jobs[2], 0), fresh[1]], [fresh[0], fresh[0]]):
        assert engine._late_bins(active, invalid) is invalid
    assert engine._late_bins({0: jobs[0], 2: jobs[1]}, fresh) is fresh
    assert engine.moe_bin_moves == 0
    assert engine._late_bins(active, fresh) == [(3, jobs[2], 0), (2, jobs[3], 0)]
    assert engine.moe_bin_moves == 1


def test_one_move_only_even_with_subsequent_arrivals_and_client_cancellation(trial):
    engine, calls = trial
    jobs = _jobs([31, 55, 26, 55, 26, 55])
    jobs[2].cancelled = lambda: bool(jobs[2].tokens)
    arrivals = iter([[], jobs[2:4], jobs[4:]])

    def admit(room):
        return next(arrivals, [])

    served = engine.run(jobs[:2], admit=admit)
    assert all(a is b for a, b in zip(served, jobs, strict=True))
    assert jobs[2].reason == "cancelled" and jobs[2].tokens == [301]
    _check_jobs(engine, jobs[:2] + jobs[3:])
    assert engine.moe_bin_moves == 1
    assert {t: s for call in calls for t, p, s in call if p == 0} == {
        100: 0, 200: 1, 300: 3, 400: 2, 500: 4, 600: 5,
    }


def test_cancelled_unclaimed_arrival_and_probes_cannot_justify_a_move(trial):
    engine, calls = trial
    for index in (0, 2):
        jobs = _jobs([26, 55, 26, 55, 55])
        jobs[index].hardware_probe = True
        _serve(engine, jobs, 2)
        assert engine.moe_bin_moves == 0
    calls.clear()
    jobs = _jobs([26, 55, 26, 55, 55])
    jobs[2].cancelled = lambda: True
    _serve(engine, jobs, 2)
    assert not engine.moe_bin_moves and jobs[2].reason == "cancelled"
    assert not any(token == 300 for call in calls for token, _, _ in call)


@pytest.mark.parametrize("stale", [False, True])
def test_failed_late_admission_cleans_every_claim_then_permits_a_cold_retry(trial, monkeypatch, stale):
    engine, _ = trial
    lengths = [26, 55, 26, 26, 55, 55, 31]
    with monkeypatch.context() as patch:
        if stale:
            position = engine.L.llama_memory_seq_pos_max
            patch.setattr(engine.L, "llama_memory_seq_pos_max", lambda m, s: 7 if s == 3 else position(m, s))
        else:
            decode = engine.L.llama_decode

            def fail(ctx, batch):
                result = decode(ctx, batch)
                return 2 if batch.token[0] == 300 else result

            patch.setattr(engine.L, "llama_decode", fail)
        jobs = _jobs(lengths)
        with pytest.raises(RuntimeError, match="still holds state" if stale else "llama_decode failed"):
            _serve(engine, jobs, 2)
    _clean(engine)
    assert all(job.reason == "cancelled" for job in jobs)
    assert engine.moe_bin_moves == int(not stale)
    jobs = _jobs(lengths)
    _serve(engine, jobs, 2)
    _check_jobs(engine, jobs)
    assert engine.moe_bin_moves == 1 + int(not stale)


def test_trial_key_and_incompatible_settings(trial, tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture")
    monkeypatch.setattr(ge, "machine_key", lambda: "fixture")

    def key():
        return ge.gate_key(str(model), str(model))

    enabled = key()
    monkeypatch.delenv("IRONMULE_MOE_BINS")
    assert not ge._bin_trial() and key() != enabled
    monkeypatch.setenv("IRONMULE_MOE_BINS", "late-bins-v1")
    for field, mode in (("BINS", "1"), ("BINS", "late-bins-v2"), ("LEAD", "2"), ("SHORT", "3"), ("TRIPLE", "1")):
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="late-bin"):
            patch.setenv(f"IRONMULE_MOE_{field}", mode)
            key()
    monkeypatch.delenv("IRONMULE_GGML_REDUCTION_TRIAL")
    no_trial = key()
    monkeypatch.delenv("IRONMULE_MOE_BINS")
    assert key() == no_trial
