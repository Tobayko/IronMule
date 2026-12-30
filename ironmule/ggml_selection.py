"""Experimental CPU readers for a completed GGML decode. No service activation.

The owner must hold the context exclusively and consume the borrowed logits
before another decode. A bulk getter still pays for the native output copy.
"""

from __future__ import annotations

import ctypes


def eligible(engine, batch, outputs, *, notify=None):
    """Only dense, in-order, one-token continuation rows with distinct slots."""
    n = batch.n_tokens
    if (
        type(engine.gpu_layers) is not int
        or engine.gpu_layers != 0
        or engine.pool is not None
        or engine._argmax_only is not None
        or notify is not None
        or not callable(getattr(engine.L, "llama_get_logits", None))
        or type(n) is not int
        or not 2 <= n <= 16
        or type(outputs) is not list
        or len(outputs) != n
        or any(type(v) is not int or i != v for i, v in enumerate(outputs))
    ):
        return False
    seen = set()
    for i in range(n):
        if batch.pos[i] <= 0 or batch.logits[i] != 1 or batch.n_seq_id[i] != 1:
            return False
        slot = batch.seq_id[i][0]
        if slot < 0 or slot in seen:
            return False
        seen.add(slot)
    return True


def _check(engine, n):
    if (
        type(n) is not int
        or not 2 <= n <= 16
        or type(engine.n_vocab) is not int
        or engine.n_vocab < 1
        or type(engine.gpu_layers) is not int
        or engine.gpu_layers != 0
        or engine.pool is not None
        or engine._argmax_only is not None
    ):
        raise ValueError("unqualified CPU output rows")


def _view(engine, ptr, shape):
    if not ptr:
        raise ValueError("missing logit storage")
    return engine.np.ctypeslib.as_array(ptr, shape=shape)


def read(engine, n, method):
    """Read exactly n selected dense outputs after one successful decode."""
    _check(engine, n)
    width = engine.n_vocab
    if method == "S":
        return [
            int(
                _view(
                    engine, engine.L.llama_get_logits_ith(engine.ctx, i), (width,)
                ).argmax()
            )
            for i in range(n)
        ]
    if method not in ("M", "V"):
        raise ValueError("unknown CPU selector")
    matrix = _view(engine, engine.L.llama_get_logits(engine.ctx), (n, width))
    if method == "M":
        return [int(row.argmax()) for row in matrix]
    return matrix.argmax(axis=1).tolist()


def validate(engine, n):
    """Before calibration, verify addresses without assuming the row mapping."""
    _check(engine, n)
    base = engine.L.llama_get_logits(engine.ctx)
    if not base:
        raise ValueError("missing logits")
    first = ctypes.addressof(base.contents)
    for i in range(n):
        row = engine.L.llama_get_logits_ith(engine.ctx, i)
        if not row or ctypes.addressof(row.contents) != first + 4 * engine.n_vocab * i:
            raise ValueError("non-contiguous output or changed row order")
    reference = read(engine, n, "S")
    if any(read(engine, n, k) != reference for k in ("M", "V")):
        raise ValueError("changed argmax")
    return reference
