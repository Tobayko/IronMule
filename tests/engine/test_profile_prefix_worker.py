"""A short-first control and a prefilled suffix must own separate recurrent state."""
import ctypes
import hashlib
import json
import os
from contextlib import closing

import pytest

from ironmule.ggml_batch import PromptBatch, _Layout
from tests.engine.test_load_bins import _check_jobs, _clean, _jobs
from tests.engine.test_short_wave_engine import streams, trial  # noqa: F401


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("burst,packed", [(False, False), (True, False), (False, True), (True, True)])
def test_shared_call_has_one_logit_and_resumes_only_the_unfinished_prompt(trial, reverse, burst, packed):  # noqa: F811
    engine, calls = trial
    engine.enable_profile_short()
    engine._moe_burst = burst
    if burst:
        engine.enable_profile_regroup()
    if packed:
        engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.batch_cap)
    sizes = [26, 55] if reverse else [55, 26]
    emitted, observed, outputs = [], [], []
    engine.observer = lambda n, rows, kept, _: observed.append((n, rows, kept))
    native = engine.L.llama_decode

    def decode(ctx, batch):
        outputs.append([i for i in range(batch.n_tokens) if batch.logits[i]])
        return native(ctx, batch)

    engine.L.llama_decode = decode
    for attempt in range(3):
        if attempt == 1:
            engine.enable_profile_prefix()
        for items in (calls, emitted, observed, outputs):
            items.clear()
        jobs = _jobs(sizes)
        short, long = sorted(jobs, key=lambda j: len(j.ids))
        for job in jobs:
            job.ids[:] = range(job.ids[0], job.ids[0] + len(job.ids))
            job.emit = lambda token, j=job: emitted.append((len(j.ids), token, len(calls)))
        served = engine.run(jobs)
        assert all(got is want for got, want in zip(served, jobs, strict=True))
        _clean(engine)
        for job in jobs:
            assert job.tokens == list(range(job.ids[-1]+1, job.ids[-1]+1+job.limit))
        assert emitted[:2] == [(26, short.tokens[0], 1), (55, long.tokens[0], 2)]
        assert engine.profile_prefix_steps == attempt and engine.profile_short_steps == attempt + 1
        assert not engine.full_fallback_rows and engine.compact_rows == (attempt + 1) * 9
        assert engine.prefill_batch_calls == engine.moe_column_calls == engine.profile_regroups == 0
        assert engine.prompt_tokens == (attempt + 1) * 81
        if not attempt:
            assert outputs[:2] == [[25], [54]]
            baseline = list(calls)
        else:
            assert outputs[:2] == [[25], [28]]
            assert calls[:2] == [baseline[0] + baseline[1][:26], baseline[1][26:]]
            assert calls[2:] == baseline[2:]
            assert observed[:2] == [(0, 52, 0), (0, 29, 26)]


@pytest.mark.parametrize("stop", ["first", "suffix", "emit", "cancel", "short_cancel"])
def test_failed_prefix_cannot_survive_or_claim_success(trial, stop, monkeypatch):  # noqa: F811
    engine, calls = trial
    engine.enable_profile_short()
    engine.enable_profile_prefix()
    long, short = _jobs([55, 26])
    native = engine.L.llama_decode

    def decode(ctx, batch):
        rc = native(ctx, batch)
        if (len(calls), stop) in ((1, "first"), (2, "suffix")):
            return 2
        return rc

    def reject(token):
        raise RuntimeError("emit failed")

    with monkeypatch.context() as patch:
        patch.setattr(engine.L, "llama_decode", decode)
        if stop == "cancel":
            long.cancelled = lambda: bool(short.tokens)
            engine.run([long, short])
            _check_jobs(engine, [short])
            assert long.reason == "cancelled" and not long.tokens
            assert len(calls[0]) == 52 and all(seq == 0 for call in calls[1:] for _, _, seq in call)
        elif stop == "short_cancel":
            short.cancelled = lambda: bool(calls)
            engine.run([long, short])
            _check_jobs(engine, [long])
            assert short.reason == "cancelled" and not short.tokens and len(calls[1]) == 29
        else:
            if stop == "emit":
                short.emit = reject
            with pytest.raises(RuntimeError, match="failed"):
                engine.run([long, short])
    _clean(engine)
    assert engine.profile_short_steps == engine.profile_prefix_steps == 0
    calls.clear()
    _check_jobs(engine, engine.run(_jobs([26, 55])))
    assert len(calls[0]) == 52 and engine.profile_prefix_steps == 1


@pytest.mark.parametrize("lengths", [(26, 54), (25, 55), (26, 26), (149, 149), (26, 55, 26), (55,)])
def test_unqualified_lengths_and_larger_waves_keep_the_same_native_calls(trial, lengths):  # noqa: F811
    engine, calls = trial
    engine.enable_profile_short()
    _check_jobs(engine, engine.run(_jobs(lengths)))
    control = list(calls)
    calls.clear()
    engine.enable_profile_prefix()
    _check_jobs(engine, engine.run(_jobs(lengths)))
    assert not engine.profile_prefix_steps and control == calls


def test_recheck_ubatch_and_short_eligibility_at_dispatch(trial, monkeypatch):  # noqa: F811
    engine, calls = trial
    with pytest.raises(ValueError, match="prefix"):
        engine.enable_profile_prefix()
    engine.enable_profile_short()
    engine.enable_profile_prefix()
    for field, value in (("admission_ubatch", 51), ("_profile_short", False), ("gpu_layers", 0)):
        with monkeypatch.context() as patch:
            patch.setattr(engine, field, value)
            calls.clear()
            _check_jobs(engine, engine.run(_jobs([55, 26])))
            assert sorted(map(len, calls[:2])) == [26, 55] and not engine.profile_prefix_steps


@pytest.mark.parametrize("fallback_at", [1, 2])
def test_full_logits_cannot_earn_prefix_credit_or_reenter(trial, fallback_at):  # noqa: F811
    engine, calls = trial
    engine.enable_profile_short()
    engine.enable_profile_prefix()
    token = engine._argmax_only.token

    def logits(ctx, index):
        assert len(calls) == fallback_at and index == (25 if fallback_at == 1 else 28)
        vector = (ctypes.c_float * engine.n_vocab)()
        vector[token(ctx, index)] = 1.0
        return vector

    engine.L.llama_get_logits_ith = logits
    engine._argmax_only.token = lambda ctx, i: -1 if len(calls) == fallback_at else token(ctx, i)
    _check_jobs(engine, engine.run(_jobs([55, 26])))
    assert list(map(len, calls[:2])) == [52, 29]
    start = len(calls)
    _check_jobs(engine, engine.run(_jobs([26, 55])))
    assert sorted(map(len, calls[start:start+2])) == [26, 55]
    assert engine.full_fallback_rows == 1 and engine.profile_short_steps == engine.profile_prefix_steps == 0


def _interrupt_native(engine, tokenizer, tasks, jobs, reverse, fault):
    observed = []
    short, long = jobs

    def disconnect(*args):
        raise RuntimeError("test disconnect")

    def observe(n, rows, kept, elapsed):
        observed.append((n, rows, kept))
        if fault == "suffix" and len(observed) == 2:
            disconnect()

    engine.observer = observe
    order = jobs if reverse else jobs[::-1]
    if fault in ("long", "short"):
        short.cancelled = lambda: fault == "short" and bool(observed)
        long.cancelled = lambda: fault == "long" and bool(short.tokens)
        engine.run(order)
        failed, ok = (short, long) if fault == "short" else (long, short)
        assert failed.reason == "cancelled" and not failed.tokens
        task = tasks[1] if fault == "short" else tasks[0]
        assert ok.reason == "eos" and task.grade(tokenizer.decode(ok.tokens[:-1]))
    else:
        if fault == "send":
            short.emit = disconnect
        with pytest.raises(RuntimeError, match="test disconnect"):
            engine.run(order)
        assert long.reason == short.reason == "cancelled"
    assert observed[0] == (0, 52, 0)
    assert ((0, 29, 26) in observed) == (fault in ("suffix", "short"))
    assert engine.profile_prefix_steps == engine.profile_short_steps == engine.compact_rows == 0
    _clean(engine)


def test_native_cpu_worker_reuses_recurrent_slots_without_device_credit(monkeypatch):
    """Only override trial admission in this isolated test. Decode and the KV cache are real."""
    from ironmule import ggml_engine as ge
    from ironmule.gguf_tokenizer import GgufTokenizer
    from lab.portable_gpu import kernel_profile, paired_35b
    from lab.portable_gpu import profile_overlap as probe

    model = os.environ.get("IRONMULE_TEST_PREFIX_GGUF")
    if not model:
        pytest.skip("set IRONMULE_TEST_PREFIX_GGUF to the pinned Qwen3.5-0.8B CPU reference")
    assert ge.GPU_LAYERS == "0" and os.environ.get("IRONMULE_GGML_GPU_LAYERS") == "0"
    digest = hashlib.sha256()
    with open(model, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    assert digest.hexdigest() == probe.CPU_REFERENCE
    reference = json.loads((probe.RESULTS / "overlap-cpu-20261222.json").read_bytes())
    with (
        closing(GgufTokenizer(model)) as tokenizer,
        closing(ge.GgmlEngine(model, seqs=16, seq_ctx=256, threads=2, speculate=False,
                              kv_unified=False, flash_attn=True)) as engine,
    ):
        assert engine.recurrent and not engine.gpu_layers and engine._argmax_only is None
        assert not engine._profile_idle_ready()
        with pytest.raises(ValueError):
            engine.enable_profile_short()
        # Opt into the same grouping as the GPU. Keep full CPU logits and the real cache.
        monkeypatch.setattr(engine, "prefill_batch", True)
        monkeypatch.setattr(engine, "_profile_idle_ready", lambda: engine._free == list(range(16)))
        engine.enable_profile_short()
        engine.enable_profile_prefix()
        calls = []
        for seed in paired_35b.SEEDS:
            tasks = kernel_profile.panel(seed)["tail2"][0][::-1]
            prompts = [tokenizer.apply_chat_template(
                [{"role": "user", "content": task.prompt}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False,
            ) for task in tasks]
            expected = [r for r in reference["records"] if r["seed"] == seed]
            assert len(expected) == 2 and list(map(len, prompts)) == [26, 55]
            for record, reverse in zip(expected, (False, True), strict=True):
                assert probe.sha(probe.encode(prompts)) == record["prompts_sha256"]
                for fault in (None, "long", "short", "send", "suffix"):
                    if fault:
                        aborted = [ge.Job(list(ids), 16) for ids in prompts]
                        _interrupt_native(engine, tokenizer, tasks, aborted, reverse, fault)
                    jobs = [ge.Job(list(ids), 16) for ids in prompts]
                    calls.clear()
                    engine.observer = lambda n, rows, kept, _: calls.append((n, rows, kept))
                    engine.run(jobs[::-1] if reverse else jobs)
                    assert calls[:2] == [(0, 52, 0), (0, 29, 26)]
                    assert all(j.reason == "eos" for j in jobs)
                    assert probe.sha(probe.encode([j.tokens for j in jobs])) == record["output_sha256"]
                    assert all(t.grade(tokenizer.decode(j.tokens[:-1])) for t, j in zip(tasks, jobs, strict=True))
                    assert engine.profile_prefix_steps == engine.profile_short_steps == engine.compact_rows == 0
                    _clean(engine)


@pytest.mark.parametrize("pair", [(55, 26), (26, 55)])
@pytest.mark.parametrize("admission", ["initial", "late", "two_then_fourteen", "sixteen"])
def test_profiled_admission_depends_only_on_the_cold_poll(trial, pair, admission):  # noqa: F811
    engine, calls = trial
    engine._moe_burst = True
    engine.enable_profile_short()
    engine.enable_profile_regroup()
    engine.enable_profile_prefix()
    # Do not assume the runtime knows whether two requests will grow to
    # sixteen. The HTTP watcher rejects a prefix outside its target wave.
    lengths = list(pair)
    if admission in ("two_then_fourteen", "sixteen"):
        lengths.extend([31, 55, 27, 31, 55, 26, 31, 35, 30, 55, 31, 55, 30, 30])
    jobs = _jobs(lengths)
    waiting = jobs[1:]

    def admit(room):
        if not jobs[0].tokens:
            count = {"late": 0, "sixteen": 15}.get(admission, 1)
        else:
            count = len(waiting)
        count = min(count, room)
        now = waiting[:count]
        del waiting[:count]
        return now

    served = engine.run(jobs[:1], admit)
    assert not waiting and all(a is b for a, b in zip(served, jobs, strict=True))
    _check_jobs(engine, jobs)
    activated = admission in ("initial", "two_then_fourteen")
    assert engine.profile_prefix_steps == engine.profile_short_steps == int(activated)
    assert (list(map(len, calls[:2])) == [52, 29]) is activated
    assert not engine.full_fallback_rows
