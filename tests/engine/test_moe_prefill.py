"""The optional recurrent prefill paths retain prompt rows and results."""
from ironmule import ggml_engine as ge
from ironmule.ggml_batch import PromptBatch, _Layout
from tests.engine.test_ggml_engine import _streams_engine


def _run(*, packed=False, ordered=False):
    engine, calls, _ = _streams_engine()
    engine.recurrent = engine.prefill_batch = True
    engine.prefix_reuse = False
    engine._moe_ordered = ordered
    if packed:
        engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.seq_ctx)
    observed = []
    engine.observer = lambda rows, prompts, kept, seconds: observed.append((rows, prompts, kept))
    received = []
    jobs = [ge.Job(prompt, 3, emit=lambda token, i=i: received.append((i, token)))
            for i, prompt in enumerate(([11, 12], [13, 14, 15], [16, 17, 18]))]
    cancelled = ge.Job([21, 22], 3, cancelled=lambda: True)
    engine.run([*jobs, cancelled])
    return engine, calls, observed, received, [(job.tokens, job.reason) for job in (*jobs, cancelled)]


def test_column_writer_preserves_native_rows_and_results(monkeypatch):
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    baseline, *control = _run()
    engine, *candidate = _run(packed=True)
    assert candidate == control
    assert engine.moe_column_calls == 1
    assert (engine.prefill_batch_calls, engine.prefill_batch_prompts, engine.prefill_batch_rows) == (1, 2, 6)
    assert engine.prefill_batch_rows == baseline.prefill_batch_rows


def test_ordered_prefill_delivers_unmatched_short_prompt_before_pair(monkeypatch):
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    _, baseline, _, original_delivery, control = _run()
    engine, calls, _, ordered_delivery, candidate = _run(ordered=True)
    assert candidate == control
    assert calls[:2] == baseline[:2][::-1]
    assert [index for index, _ in original_delivery[:3]] == [1, 2, 0]
    assert [index for index, _ in ordered_delivery[:3]] == [0, 1, 2]
    assert engine.moe_ordered_steps == 1
    assert candidate[-1] == ([], "cancelled")


def _wide_engine():
    engine, calls, _ = _streams_engine()
    engine.recurrent = engine.prefill_batch = True
    engine.prefix_reuse = False
    engine.seq_ctx = 512
    engine.admission_ubatch = 512
    engine.seqs = len(engine._free)
    engine.admission_budgets = None
    engine.batch = type(engine.batch)(512)
    fake_logits = engine.L.llama_get_logits_ith
    engine.L.llama_get_logits_ith = lambda ctx, _: fake_logits(ctx, 0)
    engine.seqs = 4
    engine._free = list(range(engine.seqs))
    return engine, calls


def test_triple_is_cold_and_bounded_and_runs_qualification(monkeypatch):
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    engine, calls = _wide_engine()
    engine._moe_triple = True
    engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.seq_ctx)

    def partition(length, keeps=(0, 0, 0)):
        jobs = [(seq, ge.Job([11] * (length + keep), 3), keep) for seq, keep in enumerate(keeps)]
        return [len(group) for group in engine._prefill_groups(jobs)]

    assert partition(149) == [3]
    assert partition(33) == partition(171) == partition(149, (0, 1, 0)) == [2, 1]
    result = engine.check_prefill_batch([20] * 296)
    assert result["matches"]
    assert engine.moe_triples == 1
    assert engine.moe_column_calls == result["calls"]
    assert any(len(call) == 447 for call in calls)
    engine.admission_ubatch = 446
    assert partition(149) == [2, 1]
    assert not engine.check_prefill_batch([20] * 296)["matches"]


def test_burst_prefills_before_decode_and_honors_explicit_budget(monkeypatch):
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    monkeypatch.setattr(ge, "PROMPT_BUDGET", 0)

    def measure(burst):
        engine, calls = _wide_engine()
        engine._moe_burst = burst
        jobs = [ge.Job([11 + i] * 149, 3) for i in range(4)]
        engine.run(jobs)
        return engine, [len(call) for call in calls], [job.tokens for job in jobs]

    baseline, ordinary, expected = measure(False)
    engine, packed, actual = measure(True)
    assert engine.moe_bursts == 1
    assert baseline.moe_bursts == 0
    assert ordinary[:2] == [298, 149]
    assert packed[:2] == [298, 298]
    assert expected == actual
    monkeypatch.setattr(ge, "PROMPT_BUDGET", 512)
    engine, explicit, _ = measure(True)
    assert engine.moe_bursts == 0
    assert explicit == ordinary
