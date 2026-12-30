"""Private lab-only CPU reader for both sides of each per-sequence intervention."""

import ctypes as C
import sys
from pathlib import Path

import numpy as np

from ironmule._experience_store import sha

from . import dream_prefill_trace as old
from .dream_match import need

t = old.trace
PRIVATE = {
    **t.LIBS,
    "libggml-cpu": "0c9d61c02cc1f31f11ed19614bd66b98e3f866a065b4d3d8bbebb30c5e9d61d7",
}


def loaded(binding):
    images = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        bits = line.split(maxsplit=5)
        if (
            len(bits) == 6
            and bits[5].startswith("/")
            and Path(bits[5]).name.startswith(("libggml", "libllama"))
        ):
            images.add(Path(bits[5]))
    need(
        sys.byteorder == "little"
        and C.sizeof(C.c_void_p) == 8
        and t.data.digest(Path(binding.llama_cpp.__file__)) == t.BINDING
        and len(images) == 4
        and {v.name.partition(".so")[0]: t.data.digest(v) for v in images} == PRIVATE,
        "sequence reader ABI",
    )


def dispatch(ids, length, streams, policy):
    need(
        streams in (1, 2)
        and policy in range(4)
        and (streams == 2 or policy == 0)
        and length in (26, 29, 55, 149)
        and ids.shape == (streams * length, 8),
        "batch geometry",
    )
    counts = np.zeros((2, 256), dtype="<i4")
    for s, seq in enumerate(ids.reshape(streams, -1)):
        counts[s] = np.bincount(seq, minlength=256)
    high = counts >= 8
    if policy == 0:
        tiled = counts.sum(axis=0) >= 8
    elif policy == 1:
        tiled = np.all(high | (counts == 0), axis=0)
    else:
        tiled = high
    split = (
        np.all(counts > 0, axis=0)
        & np.any(high, axis=0)
        & ((policy == 3) | ((policy == 2) & ~np.all(high, axis=0)))
    )
    return np.where(tiled, counts, -counts), split


def bits(arr):
    need(arr.shape == (256,), "action field")
    return np.packbits(arr, bitorder="little").tobytes().hex()


def checked_actions(ids, length, streams, policy, counts, split):
    expected, torn = dispatch(ids, length, streams, policy)
    need(
        counts.shape == (2, 2, 256)
        and split.shape == (2, 256)
        and np.all(counts == expected)
        and np.all(split == torn),
        "mismatched per-thread dispatch",
    )
    return [(bits(x > 0), bits(torn)) for x in expected[:streams]]


class Reader(old.Reader):
    def __init__(self, binding):
        loaded(binding)
        self.binding = binding
        self.lib = binding.llama_cpp._lib
        for key, dtype, args in (
            ("ggml_get_name", C.c_char_p, [C.c_void_p]),
            ("ggml_get_data", C.c_void_p, [C.c_void_p]),
            ("ggml_op_name", C.c_char_p, [C.c_int]),
            ("sequence_begin", None, [C.c_int] * 3),
            ("sequence_end", None, [C.c_void_p] * 2),
        ):
            f = getattr(self.lib, key)
            f.argtypes = args
            f.restype = dtype
        self.names = {t.label(key, b): (b, key) for b in range(3) for key in old.CHECKS}
        self.active = False
        self.callback = binding.llama_cpp.ggml_backend_sched_eval_callback(self.capture)

    def start(self, group, policy):
        loaded(self.binding)
        self.size = group[0][3]
        self.streams = len(group)
        self.policy = policy
        need(
            not self.active
            and self.size in (26, 29, 55, 149)
            and self.streams in (1, 2)
            and policy in range(4)
            and (not policy or self.streams == 2)
            and all(
                n == self.size and s in (0, 1) and 0 <= start <= 512 - n
                for _, s, start, n in group
            )
            and (self.streams == 1 or [s for _, s, _, _ in group] == [0, 1]),
            "bad sequence request",
        )
        self.n = self.m = self.size * self.streams
        self.locations = np.array(
            [512 * s + i for _, s, start, n in group for i in range(start, start + n)]
        )
        self.rows = [{} for _ in range(3)]
        self.boundary = {}
        self.pointers = {}
        self.error = None
        self.lib.sequence_begin(self.size, self.streams, policy)
        self.active = True

    def edge(self, tensor, name, op):
        if name not in old.CACHE:
            super().edge(tensor, name, op)
            return
        need(
            name not in self.boundary
            and tensor.kind == 1
            and op == "SET_ROWS"
            and tuple(tensor.ne) == (512, 1024, 1, 1)
            and tuple(tensor.nb) == (2, 1024, 1048576, 1048576),
            "cache tensor",
        )
        ix = tensor.src[1].contents
        need(
            ix.kind in (26, 27)
            and tuple(ix.ne) == (self.n, 1, 1, 1)
            and ix.data
            and ix.nb[0] == (4 if ix.kind == 26 else 8),
            "cache locations",
        )
        indices = np.frombuffer(
            C.string_at(ix.data, self.n * ix.nb[0]), dtype="<i" + str(ix.nb[0])
        )
        need(np.array_equal(indices, self.locations), "wrong cache ownership")
        raw = b"".join(C.string_at(tensor.data + 1024 * int(i), 1024) for i in indices)
        value = np.frombuffer(raw, dtype="<f2").reshape(self.n, -1)
        need(np.isfinite(value).all(), "cache boundary")
        self.boundary[name] = value

    def finish(self):
        self.active = False
        counts = np.empty((3, 2, 2, 256), dtype="<i4")
        split = np.empty((3, 2, 256), dtype="<i4")
        self.lib.sequence_end(counts.ctypes.data, split.ctypes.data)
        if self.error is not None:
            raise self.error
        need(set(self.boundary) == set(old.CACHE + old.BOUNDARY), "boundary coverage")
        slices = [
            slice(s * self.size, (s + 1) * self.size) for s in range(self.streams)
        ]
        result = [
            {
                "layers": [],
                "edge": {k: sha(v[sl].tobytes()) for k, v in self.boundary.items()},
            }
            for sl in slices
        ]
        for b, row in enumerate(self.rows):
            need(set(row) == set(old.CHECKS), "incomplete layer")
            ids = row["topk"]
            actions = checked_actions(
                ids, self.size, self.streams, self.policy, counts[b], split[b]
            )
            for s, sl in enumerate(slices):
                tiled, torn = actions[s]
                result[s]["layers"].append(
                    {
                        "ids": ids[sl].astype("u1").tobytes().hex(),
                        "tiled": tiled,
                        "split": torn,
                        "stage": {k: sha(v[sl].tobytes()) for k, v in row.items()},
                    }
                )
        self.boundary = {}
        self.rows = []
        return result
