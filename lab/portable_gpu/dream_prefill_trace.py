"""Private first-stream observations at the boundary of each CPU MoE operation."""

import ctypes as C
import sys
from pathlib import Path

import numpy as np

from ironmule._experience_store import sha

from . import dream_route_trace as trace
from .dream_match import need

READER = "f604fe2d3200741e631f8fc6098a07de5dd2f4f06d3db16932af6ee637177124"
CHECKS = (
    "attn_post_norm",
    "topk",
    "weights_norm",
    "gate",
    "up",
    "swiglu",
    "down",
    "out",
)
BOUNDARY = ("l_out-0", "l_out-1", "l_out-2", "attn_norm-3")
CACHE = ("cache_k_l3 (reshaped) (view)", "cache_v_l3 (reshaped) (view)")


def verify_reader(binding):
    files = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        bits = line.split(maxsplit=5)
        if (
            len(bits) == 6
            and bits[5].startswith("/")
            and Path(bits[5]).name.startswith(("libggml", "libllama"))
        ):
            files.add(Path(bits[5]))
    need(
        sys.byteorder == "little"
        and C.sizeof(C.c_void_p) == 8
        and trace.data.digest(Path(binding.llama_cpp.__file__)) == trace.BINDING
        and len(files) == 4
        and {v.name.partition(".so")[0]: trace.data.digest(v) for v in files}
        == {**trace.LIBS, "libggml-cpu": READER},
        "private CPU reader ABI",
    )


def read_ids(t, n):
    need(
        t.kind == 26
        and tuple(t.ne) == (8, n, 1, 1)
        and tuple(t.nb) == (4, 1024, 1024 * n, 1024 * n)
        and t.data,
        "routed rows",
    )
    raw = b"".join(C.string_at(t.data + 1024 * i, 32) for i in range(n))
    ids = np.frombuffer(raw, dtype="<i4").reshape(n, 8)
    need(
        ids.min() >= 0
        and ids.max() < 256
        and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0),
        "expert ID range",
    )
    return ids


def check_calls(ids, mask, layer, pair):
    counts = np.bincount(ids.ravel(), minlength=256)
    targets = np.where((counts >= 8) & bool(mask & (1 << layer)), counts, -counts)
    need(
        pair.shape == (2, 256) and np.all(pair == targets),
        "wrong or incomplete dispatch",
    )
    return pair[0].tolist()


class Reader:
    def __init__(self, binding):
        verify_reader(binding)
        self.lib = binding.llama_cpp._lib
        for key, dtype, arg in (
            ("ggml_get_name", C.c_char_p, C.c_void_p),
            ("ggml_get_data", C.c_void_p, C.c_void_p),
            ("ggml_op_name", C.c_char_p, C.c_int),
            ("prefill_begin", None, C.c_int),
            ("prefill_end", None, C.c_void_p),
        ):
            f = getattr(self.lib, key)
            f.argtypes = [arg]
            f.restype = dtype
        self.names = {trace.label(key, b): (b, key) for b in range(3) for key in CHECKS}
        self.active = False
        self.callback = binding.llama_cpp.ggml_backend_sched_eval_callback(self.capture)

    def start(self, length, width, mask):
        need(
            not self.active
            and length in (26, 55, 149)
            and width in (1, 2)
            and mask in range(8),
            "study geometry",
        )
        self.m = length
        self.n = length * width
        self.rows = [{} for _ in range(3)]
        self.pointers = {}
        self.boundary = {}
        self.error = None
        self.mask = mask
        self.lib.prefill_begin(mask)
        self.active = True

    def capture(self, ptr, ask, _):
        if not self.active or self.error is not None:
            return False
        try:
            name = self.lib.ggml_get_name(ptr)
            if name not in self.names and name.decode() not in BOUNDARY + CACHE:
                return False
            if ask:
                return True
            t = C.cast(ptr, trace.Pointer).contents
            op = self.lib.ggml_op_name(t.op).decode()
            need(
                t.name == name and t.data and self.lib.ggml_get_data(ptr) == t.data,
                "unbound node",
            )
            if name in self.names:
                b, key = self.names[name]
                self.record(t, b, key, op)
            else:
                self.edge(t, name.decode(), op)
            return True
        except BaseException as exc:  # noqa: BLE001 - rethrow beyond C callback
            self.error = exc
            return False

    def record(self, t, b, key, op):
        row = self.rows[b]
        stage, shape = trace.SHAPES[key]
        need(op == stage and key not in row, "wrong or split stage")
        if key == "topk":
            self.pointers[b] = (C.addressof(t), t.data)
            row[key] = read_ids(t, self.n)
            return
        d, r = shape[0], 8 if shape[2] == 2 else 1
        need(
            t.kind == 0
            and tuple(t.ne) == ((d, r, self.n, 1) if r > 1 else (d, self.n, 1, 1))
            and tuple(t.nb)
            == (
                (4, 4 * d, 4 * d * r, 4 * d * r * self.n)
                if r > 1
                else (4, 4 * d, 4 * d * self.n, 4 * d * self.n)
            ),
            "geometry " + key,
        )
        if key in trace.PROJECT:
            w = t.src[0].contents
            source = t.src[2].contents
            need(
                w.kind == (13 if key == "down" else 12)
                and w.name == f"blk.{b}.ffn_{key}_exps.weight".encode()
                and self.pointers[b] == (C.addressof(source), source.data)
                and np.array_equal(read_ids(source, self.n), row["topk"]),
                "binding " + key,
            )
        if key == "down":
            need(
                t.src[1].contents.data == self.pointers[b, "input"]
                and t.src[1].contents.name == trace.label("swiglu", b),
                "wrong Q5 input",
            )
        if key == "swiglu":
            self.pointers[b, "input"] = t.data
        a = np.frombuffer(C.string_at(t.data, 4 * d * r * self.m), dtype="<f4")
        need(np.isfinite(a).all(), "invalid " + key)
        row[key] = a.reshape(self.m, r, d)

    def edge(self, t, name, op):
        need(name not in self.boundary, "multiple boundaries")
        if name in CACHE:
            need(
                t.kind == 1
                and op == "SET_ROWS"
                and tuple(t.ne) == (512, 1024, 1, 1)
                and tuple(t.nb) == (2, 1024, 1048576, 1048576),
                "cache tensor",
            )
            ix = t.src[1].contents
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
            need(
                np.array_equal(
                    indices,
                    np.arange(self.n) % self.m + 512 * (np.arange(self.n) // self.m),
                ),
                "cache ownership",
            )
            value = np.frombuffer(C.string_at(t.data, self.m * 1024), dtype="<f2")
        else:
            need(
                t.kind == 0
                and op == ("MUL" if name == "attn_norm-3" else "ADD")
                and tuple(t.ne) == (2048, self.n, 1, 1)
                and tuple(t.nb) == (4, 8192, 8192 * self.n, 8192 * self.n),
                "block boundary",
            )
            value = np.frombuffer(C.string_at(t.data, self.m * 8192), dtype="<f4")
        need(np.isfinite(value).all(), "invalid boundary")
        self.boundary[name] = value.reshape(self.m, -1)

    def finish(self):
        self.active = False
        calls = np.empty((3, 2, 256), dtype=np.int32)
        self.lib.prefill_end(calls.ctypes.data)
        if self.error is not None:
            raise self.error
        need(set(self.boundary) == set(BOUNDARY + CACHE), "missing boundaries")
        result = []
        for b, row in enumerate(self.rows):
            need(set(row) == set(CHECKS), "incomplete layer")
            ids = row["topk"]
            result.append(
                {
                    "ids": ids.astype("u1").tobytes().hex(),
                    "dispatch": check_calls(ids, self.mask, b, calls[b]),
                    "first": {k: sha(v[: self.m].tobytes()) for k, v in row.items()},
                }
            )
        return {
            "layers": result,
            "edge": {k: sha(v.tobytes()) for k, v in self.boundary.items()},
        }


def mismatch(a, b):
    need(
        a.shape == b.shape and a.ndim == 3 and a.dtype == b.dtype == np.dtype("<f4"),
        "unaligned intervention",
    )
    positions = np.any(a.view("<u4") != b.view("<u4"), axis=2)
    return np.packbits(positions, bitorder="little").tobytes().hex()
