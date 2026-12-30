"""Dense CPU selection from a borrowed logits buffer. No GGML library or model."""

import ctypes as C
from types import SimpleNamespace

import numpy as np
import pytest

from ironmule import ggml_selection as selection


class _Logits:
    """Expose the same C floats through a full buffer and per-row pointers."""

    def __init__(self):
        # Rows 0 and 1 have the same winning index, even if swapped.
        self.data = (C.c_float * 15)(-8, -2, -2, -9, -4, 1, 8, 3, 5, 6, -3, -5, -1, 0, 7)
        self.ctx = object()
        self.calls = []
        self.rows = [0, 1, 2]
        self.matrix = 0

    def pointer(self, i):
        if i is None:
            return C.POINTER(C.c_float)()
        return C.cast(C.byref(self.data, 5 * i * C.sizeof(C.c_float)), C.POINTER(C.c_float))

    def llama_get_logits(self, ctx):
        assert ctx is self.ctx
        self.calls.append("matrix")
        return self.pointer(self.matrix)

    def llama_get_logits_ith(self, ctx, i):
        assert ctx is self.ctx
        self.calls.append(i)
        return self.pointer(self.rows[i])


def _engine(*, corrupt=None):
    lib = _Logits()
    reductions = []

    class View(np.ndarray):
        def argmax(self, axis=None, *args, **kwargs):
            reductions.append((self.shape, axis))
            result = super().argmax(axis, *args, **kwargs)
            if corrupt == "M" and axis is None and lib.calls[-1] == "matrix":
                return 3
            if corrupt == "V" and axis == 1:
                result[1] = 3
            return result

    def as_array(ptr, shape):
        return np.ctypeslib.as_array(ptr, shape=shape).view(View)

    return SimpleNamespace(
        L=lib,
        ctx=lib.ctx,
        np=SimpleNamespace(ctypeslib=SimpleNamespace(as_array=as_array), argmax=np.argmax),
        n_vocab=5,
        gpu_layers=0,
        pool=None,
        _argmax_only=None,
        reductions=reductions,
    )


def _batch():
    return SimpleNamespace(
        n_tokens=3,
        pos=[55, 26, 29],
        logits=[1, 1, 1],
        n_seq_id=[1, 1, 1],
        seq_id=[[6], [3], [9]],
    )


def test_dense_decode_keeps_batch_order_and_never_touches_logits_during_selection():
    engine = _engine()
    assert selection.eligible(engine, _batch(), [0, 1, 2])
    assert not selection.eligible(engine, _batch(), [0, 1, 2], notify=lambda *_: None)
    engine.L.llama_get_logits = None
    assert not selection.eligible(engine, _batch(), [0, 1, 2])
    assert engine.L.calls == []


@pytest.mark.parametrize(
    "field,value",
    [("gpu_layers", 1), ("gpu_layers", False), ("pool", object()), ("_argmax_only", object())],
)
def test_foreign_execution_path_is_ineligible(field, value):
    engine = _engine()
    setattr(engine, field, value)
    assert not selection.eligible(engine, _batch(), [0, 1, 2])


@pytest.mark.parametrize(
    "field,value",
    [
        ("pos", [55, 0, 29]),
        ("pos", [55, 26, -1]),
        ("logits", [1, 0, 1]),
        ("logits", [1, 1, 2]),
        ("n_seq_id", [2, 1, 1]),
        ("n_seq_id", [1, 0, 1]),
        ("seq_id", [[6], [3], [6]]),
        ("seq_id", [[6], [-1], [9]]),
    ],
)
def test_only_independent_fully_requested_decode_rows_are_eligible(field, value):
    batch = _batch()
    setattr(batch, field, value)
    assert not selection.eligible(_engine(), batch, [0, 1, 2])


@pytest.mark.parametrize("outputs", [[0, 2], [0, 2, 1], [0, 0, 2], (0, 1, 2), [0, True, 2]])
def test_sparse_reordered_or_untyped_outputs_are_rejected(outputs):
    assert not selection.eligible(_engine(), _batch(), outputs)


def test_singleton_and_invalid_length_do_not_enter_the_matrix_path():
    batch = _batch()
    batch.n_tokens = 1
    assert not selection.eligible(_engine(), batch, [0])
    batch.n_tokens = 3.0
    assert not selection.eligible(_engine(), batch, [0, 1, 2])
    batch.n_tokens = 17
    assert not selection.eligible(_engine(), batch, list(range(17)))


@pytest.mark.parametrize("n,method", [(1, "M"), (17, "V"), (3, "?")])
def test_invalid_read_stops_before_borrowing_memory(n, method):
    engine = _engine()
    engine.L.matrix = None
    with pytest.raises(ValueError):
        selection.read(engine, n, method)
    assert not engine.L.calls


@pytest.mark.parametrize(
    "method,reads,reductions",
    [
        ("S", [0, 1, 2], [((5,), None)] * 3),
        ("M", ["matrix"], [((5,), None)] * 3),
        ("V", ["matrix"], [((3, 5), 1)]),
    ],
)
def test_first_tie_wins_with_the_declared_read_and_reduction_count(method, reads, reductions):
    engine = _engine()
    before = bytes(engine.L.data)
    picks = selection.read(engine, 3, method)
    assert type(picks) is list and all(type(i) is int for i in picks)
    assert picks == [1, 1, 4]
    assert engine.L.calls == reads
    assert engine.reductions == reductions
    assert bytes(engine.L.data) == before


def test_preflight_returns_the_standard_picks():
    picks = selection.validate(_engine(), 3)
    assert picks == [1, 1, 4] and all(type(i) is int for i in picks)


@pytest.mark.parametrize("method", ["M", "V"])
def test_preflight_rejects_disagreement_in_either_bulk_path(method):
    with pytest.raises(ValueError):
        selection.validate(_engine(corrupt=method), 3)


@pytest.mark.parametrize("fault", ["null_matrix", "null_row", "swapped_equal_picks"])
def test_preflight_requires_non_null_and_exact_row_addresses(fault):
    engine = _engine()
    if fault == "null_matrix":
        engine.L.matrix = None
    elif fault == "null_row":
        engine.L.rows[1] = None
    else:
        engine.L.rows[:2] = [1, 0]
    with pytest.raises(ValueError):
        selection.validate(engine, 3)
