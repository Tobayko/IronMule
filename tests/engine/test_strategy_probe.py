import pytest

from lab.portable_gpu import strategy_probe as probe


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


class Job:
    def __init__(self, ids, limit):
        self.ids, self.limit = ids, limit
        self.tokens, self.reason, self.reused = [], None, 0
        self.first_ns = self.finished_ns = 0


class Engine:
    compact_rows = 0
    full_fallback_rows = 0

    def _clear(self):
        pass

    def _group_prefill(self, group):
        self._decode([0] * 64)

    def _decode(self, rows):
        self.compact_rows += len(rows)

    def run(self, jobs):
        for i in range(0, len(jobs), 2):
            self._group_prefill(jobs[i:i+2])
        self._decode([0] * len(jobs))
        for job in jobs:
            job.tokens, job.reason = [1, 2], 'length'
            job.first_ns, job.finished_ns = 20, 40


def test_heldout_prompts_are_distinct_and_match_admission():
    # The 1,024-token prompt budget must admit an even number of 149-token requests.
    for width in (2, 4, 8, 16):
        batch = probe._prompts(Tokenizer(), width, False, 0)
        assert {len(row) for row in batch} == {149} and (1024 // len(batch[0])) % 2 == 0
    rows = probe._prompts(Tokenizer(), 8, True, 0)
    assert list(map(len, rows)) == [47, 91, 32, 32, 142, 142, 32, 32]
    assert len({tuple(row) for row in rows}) == 8
    assert rows != probe._prompts(Tokenizer(), 8, True, 1)


def test_timing_dispatch_and_failure():
    engine = Engine()
    tick = iter([10, 21, 31])
    p, d, out, pairs = probe._run(engine, Job, [[1] * 149] * 2, clock=lambda: next(tick))
    assert p == 10 / 1e6 and d == 10 / 1e6 and pairs == 1 and len(out) == 2
    old = engine.run
    def failed(jobs):
        old(jobs)
        engine.full_fallback_rows += 1
    engine.run = failed
    tick = iter([10, 21, 31])
    with pytest.raises(RuntimeError):
        probe._run(engine, Job, [[1] * 149] * 2, clock=lambda: next(tick))


def test_modern_prompt_lengths_and_wall_timing():
    rows = probe._prompts(Tokenizer(), 16, True, 0, modern=True)
    assert list(map(len, rows)) == [26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55]
    ticks = iter([10, 21, 31, 50])
    arrivals = []
    p, d, out, pairs, p95, elapsed = probe._run(Engine(), Job, [[1] * 149] * 2, clock=lambda: next(ticks),
                                                modern=True, arrivals=arrivals)
    assert arrivals == [[10 / 1e6, 10 / 1e6]]
    assert p95 == p and elapsed == 40 / 1e6 and pairs == 1 and d == 10 / 1e6 and len(out) == 2


def test_device_counts_exclude_warmup_and_follow_each_completed_wave(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from ironmule import ggml_binary, ggml_engine, gguf_tokenizer
    from ironmule_product import ggml_bridge

    expected = [39, 39, 78, 78, 156, 156, 312, 312, 0, 39]
    counts = iter([999, *expected])
    engine = SimpleNamespace(recurrent=True, gpu_layers=40, prefix_reuse=False, _argmax_only=object(),
                             prefill_batch=True, settings={"flash_attn": True}, close=lambda: None,
                             compact_rows=0, full_fallback_rows=0, moe_triples=0, moe_bursts=0)
    state = {"total": 12}
    reads = []

    def counter():
        reads.append(state["total"])
        return state["total"]

    def run(engine, job, prompts, *, modern, arrivals=None):
        engine.compact_rows += len(prompts)
        state["total"] += next(counts)
        if arrivals is not None:
            arrivals.append([1]*len(prompts))
        return 1, 1, [], len(prompts)//2, 1, 2

    tokenizer = Tokenizer()
    tokenizer.close = lambda: None
    monkeypatch.setattr(ggml_engine, "GgmlEngine", lambda *a, **k: engine)
    monkeypatch.setattr(gguf_tokenizer, "GgufTokenizer", lambda *a: tokenizer)
    monkeypatch.setattr(ggml_bridge, "_layout_counter", lambda *a: counter)
    monkeypatch.setattr(ggml_binary, "identity", lambda: {"sha256": {"backend/CUDA": "c"*64}})
    monkeypatch.setattr(probe, "_run", run)
    for key in ("GGML_REDUCTION_TRIAL", "GGML_PREFILL_BATCH", "ARGMAX", "GGML_PACK"):
        monkeypatch.setenv("IRONMULE_" + key, "0")
    monkeypatch.setenv("IRONMULE_MOE_TRIPLE", "0")
    monkeypatch.setenv("IRONMULE_MOE_TRACE", "1")
    monkeypatch.setenv("IRONMULE_MOE_HEADER", "d"*64)
    sample = probe.probe(tmp_path)
    assert sample["execution"]["calls"] == expected
    assert len(reads) == 11 and reads[0] == 1011 and reads[-1] == 1011 + sum(expected)
