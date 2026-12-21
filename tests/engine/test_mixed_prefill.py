"""Cold, short, recurrent trial rectangles must preserve stream and token identity."""
import pytest

from ironmule import ggml_engine as ge
from ironmule.ggml_batch import PromptBatch, _Layout
from tests.engine.test_moe_prefill import _wide_engine


@pytest.fixture
def mixed(monkeypatch):
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    engine, calls = _wide_engine()
    engine._moe_short = 4
    engine._threadpool = None
    engine.pad_prices = {}
    return engine, calls


def _widths(engine, lengths, *, retained=None, streams=None):
    entries = [(seq, ge.Job([11] * (length + keep), 3), keep)
               for seq, length, keep in zip(streams or range(len(lengths)), lengths, retained or [0] * len(lengths),
                                            strict=True)]
    groups = list(engine._prefill_groups(entries))
    assert [item for group in groups for item in group] == entries
    return [len(group) for group in groups]


@pytest.mark.parametrize("cap,expected", [(3, [2, 1, 3, 2, 2, 1, 3, 2]), (4, [2, 1, 3, 4, 1, 3, 2])])
def test_short_groups_avoid_single_remainders_without_changing_long_pairs(mixed, cap, expected):
    engine, _ = mixed
    engine._moe_short = cap
    assert _widths(engine, [26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55]) == expected
    for length in (2, 64):
        assert _widths(engine, [length] * 6) == [cap, 6 - cap]
        for count in range(2, 17):
            groups = _widths(engine, [length] * count)
            assert min(groups) >= 2 and max(groups) <= cap
    for length in (65, 149):
        assert _widths(engine, [length] * 4) == [2, 2]
    assert _widths(engine, [1] * 4) == [1, 1, 1, 1]


def test_short_groups_require_cold_contiguous_streams_and_fit_both_limits(mixed):
    engine, _ = mixed
    assert _widths(engine, [31] * 4, streams=[0, 1, 3, 4]) == [2, 2]
    for i in range(3):
        assert max(_widths(engine, [31] * 3, retained=[int(j == i) for j in range(3)])) <= 2
    assert _widths(engine, [31, 31, 30, 30]) == [2, 2]
    engine.admission_ubatch = 3 * 31 - 1
    assert _widths(engine, [31] * 3) == [2, 1]
    engine.admission_ubatch = 512
    engine.seq_ctx = 4 * 31 - 1
    assert _widths(engine, [31] * 4) == [2, 2]
    assert _widths(engine, [31] * 3) == [3]
    engine._moe_short = 0
    assert _widths(engine, [31] * 3) == [2, 1]
    assert "moe_short_triples" not in engine.summary()["prefill_batch"]


@pytest.mark.parametrize("packed", [False, True])
def test_short_rectangles_preserve_every_row_and_emit_per_stream(mixed, packed):
    engine, calls = mixed
    if packed:
        engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.seq_ctx)
    for width, length in ((3, 26), (4, 55), (2, 149)):
        delivered = [[] for _ in range(width)]
        jobs = [ge.Job([11 + i] * length, 3, emit=delivered[i].append) for i in range(width)]
        calls.clear()
        engine.run(jobs)
        assert calls[0] == [(11 + i, j, i) for i in range(width) for j in range(length)]
        assert all(job.tokens == out == [7, 7, 7] and job.reason == "length"
                   for job, out in zip(jobs, delivered, strict=True))
        assert engine.free_slots() == engine.seqs and not engine._kept
    stats = engine.summary()["prefill_batch"]
    assert (stats["moe_short_triples"], stats["moe_short_quads"], stats["calls"]) == (1, 1, 3)
    assert stats["rows"] == 3 * 26 + 4 * 55 + 2 * 149 and stats["prompts"] == 9
    assert stats.get("moe_column_calls", 0) == 3 * int(packed)
    assert "moe_triples" not in stats


@pytest.mark.parametrize("cap", [3, 4])
def test_short_gate_does_not_accept_missing_dispatch_or_different_token(mixed, cap):
    engine, _ = mixed
    engine._moe_short = cap
    ids = [12] * 300
    assert engine.check_prefill_batch(ids)["matches"]
    assert engine.moe_short_triples == 1 and engine.moe_short_quads == int(cap == 4)
    engine.admission_ubatch = cap * 33 - 1
    assert not engine.check_prefill_batch(ids)["matches"]
    engine.admission_ubatch = 512
    original = engine._group_prefill

    def disagree(group):
        tokens = original(group)
        if len(group) == 3:
            tokens[-1] += 1
        return tokens

    engine._group_prefill = disagree
    assert not engine.check_prefill_batch(ids)["matches"]
    assert engine.prefill_batch and engine.free_slots() == engine.seqs


def test_checkpoint_cannot_cross_short_widths_or_the_trial_boundary(monkeypatch, tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture")
    monkeypatch.setattr(ge, "machine_key", lambda: "fixture")
    monkeypatch.setenv("IRONMULE_GGML_PREFILL_BATCH", "1")
    monkeypatch.delenv("IRONMULE_MOE_TRIPLE", raising=False)

    def key(width):
        monkeypatch.setenv("IRONMULE_MOE_SHORT", width)
        return ge.gate_key(str(model), str(model))

    monkeypatch.delenv("IRONMULE_GGML_REDUCTION_TRIAL", raising=False)
    assert key("0") == key("4")
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    assert len({key("0"), key("3"), key("4")}) == 3
    with pytest.raises(ValueError):
        key("5")
    monkeypatch.setenv("IRONMULE_MOE_TRIPLE", "1")
    with pytest.raises(ValueError):
        key("3")
