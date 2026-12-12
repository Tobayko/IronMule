"""AM1 v2 differential stress with the lab.sv.tiny_gguf fixture on one CPU thread."""
import os
import random

import pytest

from ironmule import ggml_engine as ge
from ironmule.ggml_batch import PromptBatch

pytestmark = pytest.mark.integration


@pytest.fixture
def model(monkeypatch):
    path = os.environ.get("IRONMULE_STRESS_GGUF")
    if not path:
        pytest.skip("set IRONMULE_STRESS_GGUF to the tiny random GGUF fixture with an AM1 v2 build")
    monkeypatch.setattr(ge, "PILOT", False)
    monkeypatch.setattr(ge, "GPU_LAYERS", "0")
    monkeypatch.setattr(ge, "GATHER_S", 0)
    monkeypatch.setattr(ge, "PROMPT_BUDGET", 0)
    monkeypatch.setattr(ge, "PREFIX_REUSE", True)
    monkeypatch.setenv("IRONMULE_ARGMAX", "1")
    monkeypatch.setenv("IRONMULE_EARLY_PREFILL", "1")
    return path


def test_layout_and_width_search_reopen_real_contexts_without_reloading_weights(model, monkeypatch):
    # Exercise the W4 lifecycle with real CPU contexts. No CUDA plugin is loaded.
    opens = []
    original = ge.GgmlEngine.__init__

    def counted(self, *args, **kwargs):
        opens.append(kwargs.get("model"))
        original(self, *args, **kwargs)

    monkeypatch.setattr(ge.GgmlEngine, "__init__", counted)
    monkeypatch.setattr(ge, "KG_LIB", "lifecycle-only")
    monkeypatch.setenv("IRONMULE_W4_TABLE", "lifecycle-only")
    layouts = ge.autotune(model, steps=2, repeats=1)
    assert len(layouts["order"]) == 8 and opens == [None]
    widths = ge.measure_widths(model, layouts["order"][0], 256, [1, 2, 4, 8], steps=2, repeats=1, long_ctx=128)
    assert opens == [None, None]
    for metric in ("rates", "step_one_s", "step_long_s", "context_build_s", "context_release_s"):
        assert set(widths[metric]) == {"1", "2", "4", "8"}
        assert min(widths[metric].values()) > 0


def test_reordered_warm_packed_waves_match_isolated_full_logits(model):
    """Grow past the native micro-batch, drain out of order, then reuse the same 64 streams."""
    rng = random.Random(20261121)
    engine = ge.GgmlEngine(model, threads=1, seqs=64, seq_ctx=1024, speculate=False, kv_unified=False)
    try:
        # Distinct histories straddle prefix and micro-batch boundaries. The last job fills its context.
        lengths = (1, 2, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513)
        limits = (1, 7, 3, 13, 2, 9, 5, 11)
        prompts = [[3 + rng.randrange(320) for _ in range(lengths[i % len(lengths)])] for i in range(63)]
        prompts.append([3 + rng.randrange(320) for _ in range(1024 - limits[-1])])
        reference = []
        for i, ids in enumerate(prompts):
            engine._clear()
            job = ge.Job(ids, limits[i % len(limits)])
            engine.run([job])
            assert job.tokens and job.reason == "length"
            reference.append((job.tokens, job.reason))
        assert len({tuple(t) for t, _ in reference}) > 48

        engine.pack = True  # exercise the production split-KV code on CPU
        engine._argmax_only = engine._check_argmax()
        engine._prompt_batch = PromptBatch.create(type(engine.batch), engine.batch_cap)
        assert engine._early_prefill and engine._prompt_batch is not None
        before = engine.compact_rows
        for width in (1, 8, 32, 64, 64, 8, 1):
            order = list(range(width))
            rng.shuffle(order)
            seen = [[] for _ in order]
            jobs = [ge.Job(prompts[i], limits[i % len(limits)], emit=seen[k].append) for k, i in enumerate(order)]
            served = engine.run(jobs)
            assert all(a is b for a, b in zip(served, jobs, strict=True))
            for i, job, stream in zip(order, jobs, seen, strict=True):
                assert (job.tokens, job.reason) == reference[i], (width, i)
                assert stream == job.tokens and job.early_token is None
                assert 0 < job.first_ns <= job.finished_ns
            assert engine._free == list(range(64))
            for seq in engine._free:
                top = engine.L.llama_memory_seq_pos_max(engine.memory, seq)
                assert top + 1 == len(engine._kept.get(seq, []))
        assert engine.compact_rows > before and engine.early_tokens > 0
        assert engine.reused_tokens > 512 and engine.pack_calls > 7
    finally:
        engine.close()


def test_single_sequence_pool_replaces_a_large_cached_suffix_at_capacity(model):
    engine = ge.GgmlEngine(model, threads=1, seqs=1, seq_ctx=512, speculate=False, shared=True, cap=1)
    try:
        common = list(range(3, 67))
        first = common + [33] * 440
        other = common + [77] * 440
        jobs = [ge.Job(ids, 8) for ids in (first, other, first)]
        engine.run(jobs)
        assert [j.reused for j in jobs] == [0, len(common), len(common)]
        assert engine.pool.used == 511 and engine.free_slots() == 1
        for job in jobs:
            engine._clear()
            cold = ge.Job(job.ids, job.limit)
            engine.run([cold])
            assert cold.tokens == job.tokens and job.reason == cold.reason == "length"
    finally:
        engine.close()


@pytest.mark.parametrize("tail", [False, True])
def test_group_verification_recovers_from_cancel_and_diverging_guesses(model, monkeypatch, tail):
    """Use CPU logits with synthetic row prices. Run real KV edits through llama.cpp."""
    monkeypatch.setattr(ge, "DRAFT_GROUP", True)
    monkeypatch.setattr(ge, "DRAFT_TAIL", tail)
    engine = ge.GgmlEngine(model, threads=1, seqs=4, seq_ctx=256, speculate=True, kv_unified=False)
    try:
        # Only the scheduler sees GPU prices. The loaded weights and native context stay on the CPU.
        engine.gpu_layers = 1
        engine.pad_prices = {n: .01 for n in range(1, 17)}
        engine.policy.choose = lambda offers: [0] * len(offers)
        prompts = [[3 + (i * 13 + j) % 320 for j in range(30 + i)] for i in range(4)]
        cold = []
        for ids in prompts:
            engine._clear()
            job = ge.Job(ids, 17)
            engine.run([job])
            cold.append(job.tokens)

        class Guesses:
            def add(self, tokens):
                pass

            def draft(self, context, room):
                i = (context[0] - 3) // 13
                index = len(context) - len(prompts[i])
                if i == 3:
                    return [], 0
                proposed = list(cold[i][index:index + room])
                if proposed and i == 1:
                    proposed[0] = (proposed[0] + 1) % 320
                return proposed, 41

        engine.collective = Guesses()
        engine._clear()
        for cancel in (True, False, False):
            engine.policy.continuations = None  # force diverging proposals, including after the cold references
            observed = [[] for _ in prompts]
            jobs = [ge.Job(ids, 17, emit=observed[i].append) for i, ids in enumerate(prompts)]
            if cancel:
                jobs[2].cancelled = lambda output=observed[2]: len(output) >= 4
            engine.run(jobs)
            for i, job in enumerate(jobs):
                stopped = cancel and i == 2
                assert job.reason == ("cancelled" if stopped else "length")
                assert job.tokens == observed[i] == cold[i][:(4 if stopped else 17)]
            assert engine.free_slots() == 4
            for seq in engine._free:
                top = engine.L.llama_memory_seq_pos_max(engine.memory, seq)
                assert top + 1 == len(engine._kept.get(seq, []))
        assert engine.padded and engine.policy.accepted > 0
        assert engine.policy.tried[41] > engine.policy.taken[41] > 0
    finally:
        engine.close()


def test_tail_native_eight_streams_verify_every_row_against_cold_logits(model, monkeypatch):
    """Drive the full 32-row shape with a real llama.cpp context, then vary limits while reusing its slots."""
    monkeypatch.setattr(ge, "DRAFT_GROUP", True)
    monkeypatch.setattr(ge, "DRAFT_TAIL", True)
    monkeypatch.setattr(ge, "COLLECTIVE", True)
    engine = ge.GgmlEngine(model, threads=1, seqs=8, seq_ctx=256, speculate=True, kv_unified=False, max_rows=32)
    try:
        # Keep the CPU bindings. Only the scheduler sees a synthetic flat GPU price.
        engine.gpu_layers = 1
        engine.pad_prices = {n: .01 for n in range(1, 33)}
        rng = random.Random(42)
        prompts = [[rng.randrange(3, 320) for _ in range(64 + i)] for i in range(8)]
        expected = []
        engine.policy.choose = lambda offers: [0] * len(offers)
        for ids in prompts:
            engine._clear()
            cold = engine.run([ge.Job(ids, 32)])[0]
            expected.append(cold.tokens)
        engine._clear()
        for limits in ([32] * 8, [32, 2, 1, 20, 13, 30, 2, 31], [13, 31, 26, 3, 20, 9, 8, 32]):
            outputs = [[] for _ in prompts]
            jobs = engine.run([ge.Job(ids, limits[i], emit=outputs[i].append) for i, ids in enumerate(prompts)])
            for i, job in enumerate(jobs):
                assert outputs[i] == job.tokens == expected[i][:limits[i]]
            assert engine.free_slots() == 8
            for seq in engine._free:
                top = engine.L.llama_memory_seq_pos_max(engine.memory, seq)
                assert top + 1 == len(engine._kept.get(seq, []))
        assert engine.policy.times[32]
        assert sum(n for bucket, n in engine.policy.taken.items() if bucket > 300) > 0
    finally:
        engine.close()
