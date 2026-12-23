"""Reusable, Python-owned llama_batch for prompt rows with one sequence each."""

from __future__ import annotations

import ctypes as C
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .ggml_engine import Job


def paired_prefix_batches(prompts, capacity):
    """Two cold streams, one output per call. Continue stream 1 without a rewind."""
    short, long = prompts
    k = len(short)
    if type(capacity) is not int or not 2 <= k < len(long) <= 64 or max(2 * k, len(long) - k) > capacity:
        raise ValueError("unsupported prefix shape")
    first = [(token, pos, seq, seq == 0 and pos == k - 1)
             for seq, ids in enumerate((short, long)) for pos, token in enumerate(ids[:k])]
    last = [(long[pos], pos, 1, pos == len(long) - 1) for pos in range(k, len(long))]
    return first, last


class _Layout(C.Structure):
    """The token-input ABI in the pinned llama.h, including native alignment."""

    _fields_ = [
        ("n_tokens", C.c_int32),
        ("token", C.POINTER(C.c_int32)),
        ("embd", C.POINTER(C.c_float)),
        ("pos", C.POINTER(C.c_int32)),
        ("n_seq_id", C.POINTER(C.c_int32)),
        ("seq_id", C.POINTER(C.POINTER(C.c_int32))),
        ("logits", C.POINTER(C.c_int8)),
    ]


class PromptBatch:
    """One writer per context. The next fill overwrites the previous batch.

    This object never touches the storage allocated by llama_batch_init. Its
    returned batch must only be borrowed by llama_decode, never llama_batch_free.
    """

    @classmethod
    def create(cls, batch_type: type, capacity: int) -> PromptBatch | None:
        """Leave unusual bindings and very large contexts on the ordinary row writer."""
        # Five int32 columns, one int8 and one pointer per row. Limit the optional
        # allocation to 29 MiB on a 64-bit host, independent of the model context.
        if (type(capacity) is not int or not 0 < capacity <= 1 << 20
                or not isinstance(batch_type, type) or not issubclass(batch_type, C.Structure)
                or getattr(batch_type, "_fields_", None) != _Layout._fields_
                or C.sizeof(batch_type) != C.sizeof(_Layout) or C.alignment(batch_type) != C.alignment(_Layout)
                or any(getattr(batch_type, key).offset != getattr(_Layout, key).offset for key, _ in _Layout._fields_)
                or hasattr(batch_type, "__del__")):
            return None
        try:
            return cls(batch_type, capacity)
        except (MemoryError, TypeError, AttributeError, ValueError):
            return None

    def __init__(self, batch_type: type, capacity: int):
        self.capacity = capacity
        self._tokens = np.empty(capacity, dtype=np.int32)
        self._positions = np.empty(capacity, dtype=np.int32)
        self._offsets = np.arange(capacity, dtype=np.int32)
        self._sequences = np.empty(capacity, dtype=np.int32)
        self._logits = np.empty(capacity, dtype=np.int8)
        counts = np.ones(capacity, dtype=np.int32)
        # Each pointer names just one int32 in our allocation. Native llama_batch_init
        # can scatter its per-row sequence arrays and cannot be treated this way.
        pointers = np.arange(capacity, dtype=np.uintp)
        pointers *= self._sequences.itemsize
        pointers += self._sequences.ctypes.data
        batch = self._batch = batch_type()
        batch.token = self._tokens.ctypes.data_as(C.POINTER(C.c_int32))
        batch.pos = self._positions.ctypes.data_as(C.POINTER(C.c_int32))
        batch.n_seq_id = counts.ctypes.data_as(C.POINTER(C.c_int32))
        batch.seq_id = pointers.ctypes.data_as(C.POINTER(C.POINTER(C.c_int32)))
        batch.logits = self._logits.ctypes.data_as(C.POINTER(C.c_int8))
        # ctypes pointer fields alone do not retain the NumPy owners. Keep them
        # directly on the struct so it also survives the writer going out of scope.
        batch._owners = (self._tokens, self._positions, counts, pointers, self._sequences, self._logits)

    def fill(self, group: list[tuple[int, Job, int]]) -> tuple[C.Structure, list[int]]:
        """Write uncached prompt suffixes in caller order and request each final row."""
        self._batch.n_tokens = 0
        start = 0
        outputs = []
        for seq, job, keep in group:
            ids = job.ids
            if (type(seq) is not int or not 0 <= seq < 2**31 or type(keep) is not int
                    or not 0 <= keep < len(ids) <= 2**31):
                raise ValueError("invalid prompt sequence or prefix length")
            count = len(ids) - keep
            stop = start + count
            if stop > self.capacity:
                raise ValueError("packed prompts exceed the batch capacity")
            tokens = np.asarray(ids[keep:] if keep else ids)
            if tokens.ndim != 1 or tokens.dtype.kind not in "iu" or tokens.min() < 0 or int(tokens.max()) >= 2**31:
                raise ValueError("invalid prompt token IDs")
            self._tokens[start:stop] = tokens
            self._sequences[start:stop] = seq
            if keep:
                np.add(self._offsets[:count], keep, out=self._positions[start:stop])
            else:
                self._positions[start:stop] = self._offsets[:count]
            outputs.append(stop - 1)
            start = stop
        if not outputs:
            raise ValueError("empty prompt batch")
        self._logits[:start] = 0
        self._logits[outputs] = 1
        self._batch.n_tokens = start
        return self._batch, outputs
