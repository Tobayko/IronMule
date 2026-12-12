"""Packed GGML prompts keep native row semantics without assuming a contiguous native allocation."""

import ctypes as C
import gc
import os

import pytest

from ironmule.ggml_batch import PromptBatch
from ironmule.ggml_engine import Job


class Batch(C.Structure):
    _fields_ = [
        ("n_tokens", C.c_int32),
        ("token", C.POINTER(C.c_int32)),
        ("embd", C.POINTER(C.c_float)),
        ("pos", C.POINTER(C.c_int32)),
        ("n_seq_id", C.POINTER(C.c_int32)),
        ("seq_id", C.POINTER(C.POINTER(C.c_int32))),
        ("logits", C.POINTER(C.c_int8)),
    ]


def rows(batch):
    assert not batch.embd
    return [(batch.token[i], batch.pos[i], batch.n_seq_id[i], batch.seq_id[i][0], batch.logits[i])
            for i in range(batch.n_tokens)]


def test_reused_storage_resets_logit_flags_and_preserves_partial_prefix_positions():
    writer = PromptBatch.create(Batch, 5)
    batch, outputs = writer.fill([(0, Job([9, 8], 1), 0), (3, Job([7, 6, 5, 4], 1), 1)])
    assert outputs == [1, 4] and batch.n_tokens == 5
    assert rows(batch) == [(9, 0, 1, 0, 0), (8, 1, 1, 0, 1), (6, 1, 1, 3, 0), (5, 2, 1, 3, 0), (4, 3, 1, 3, 1)]
    again, outputs = writer.fill([(2, Job(list(range(10)), 1), 7)])
    assert again is batch and outputs == [2]
    assert rows(again) == [(7, 7, 1, 2, 0), (8, 8, 1, 2, 0), (9, 9, 1, 2, 1)]


def test_struct_keeps_its_arrays_alive_without_the_writer():
    batch, _ = PromptBatch.create(Batch, 4).fill([(1, Job([300, 103000], 1), 0)])
    gc.collect()
    assert rows(batch) == [(300, 0, 1, 1, 0), (103000, 1, 1, 1, 1)]


def test_unsupported_abi_and_capacity_leave_the_existing_writer_available():
    class Packed(C.Structure):
        _pack_ = 1
        _fields_ = Batch._fields_

    class WrongLogits(C.Structure):
        _fields_ = [*Batch._fields_[:-1], ("logits", C.POINTER(C.c_int32))]

    for kind in (object, C.Structure, None, Packed, WrongLogits):
        assert PromptBatch.create(kind, 12) is None
    for capacity in (0, -1, 1.5, True, 2**31):
        assert PromptBatch.create(Batch, capacity) is None


@pytest.mark.parametrize("invalid", [
    [], [(0, Job([], 1), 0)], [(1, Job([1], 1), -1)], [(1, Job([1], 1), 1)],
    [(0, Job([1], 1), 0), (1, Job([2, 3], 1), 0)], [(-1, Job([1], 1), 0)],
    [(1, Job([-1], 1), 0)], [(1, Job([2**31], 1), 0)], [(1, Job([1.5], 1), 0)],
])
def test_failure_never_publishes_partial_batch_and_writer_can_be_reused(invalid):
    writer = PromptBatch.create(Batch, 2)
    batch, _ = writer.fill([(3, Job([1], 1), 0)])
    with pytest.raises(ValueError):
        writer.fill(invalid)
    assert batch.n_tokens == 0
    assert rows(writer.fill([(2, Job([6], 1), 0)])[0]) == [(6, 0, 1, 2, 1)]


@pytest.mark.skipif(not os.environ.get("IRONMULE_TEST_GGUF"), reason="requires local GGUF weights and llama.cpp")
def test_native_packed_batch_matches_reference_after_split_kv_prefill(monkeypatch):
    from ironmule import ggml_engine as ge

    monkeypatch.setattr(ge, "PILOT", False)
    monkeypatch.setattr(ge, "GPU_LAYERS", "0")
    engine = ge.GgmlEngine(os.environ["IRONMULE_TEST_GGUF"], threads=1, seqs=8, seq_ctx=1024, speculate=False)
    try:
        native = engine.batch
        writer = PromptBatch.create(type(native), engine.batch_cap)
        tokens = (engine.tokenize(ge.CHECK_TEXT) * 164)[:164]
        group = [(s, Job(tokens[s:s + n], 1), 8) for s, n in enumerate((16, 20, 32, 96, 99, 120, 144, 156))]

        def prime():
            engine._clear()
            engine._decode([(j.ids[i], i, s, i == keep - 1) for s, j, keep in group for i in range(keep)])

        prime()
        reference = engine._decode([(j.ids[i], i, s, i == len(j.ids) - 1)
                                    for s, j, keep in group for i in range(keep, len(j.ids))])
        prime()
        batch, outputs = writer.fill(group)
        assert C.addressof(batch.token.contents) != C.addressof(native.token.contents)
        assert outputs[-1] == batch.n_tokens - 1 and batch.n_tokens > 512
        engine._prompt_batch = writer
        assert engine._pack_prefill(group) == reference
        assert engine.batch is native
    finally:
        engine.close()
    assert engine._prompt_batch is None
