"""Pinned CPU reader for a factorial expert grouping and final router diagnosis."""

import ctypes as C
import sys
from pathlib import Path

import numpy as np

from ironmule._experience_store import sha

from . import dream_output_trace as output
from . import dream_prefill_trace as old
from .dream_match import need

t = old.trace
PRIVATE = {
    **t.LIBS,
    "libggml-cpu": "1610d3c59d719bec2f94dcbd96cb17c6e11994e088d23c30e49d2c1a9c817571",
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


class Reader(output.Reader):
    def __init__(self, binding):
        loaded(binding)
        self.binding = binding
        self.lib = binding.llama_cpp._lib
        for key, dtype, args in (
            ("ggml_get_name", C.c_char_p, [C.c_void_p]),
            ("ggml_get_data", C.c_void_p, [C.c_void_p]),
            ("ggml_op_name", C.c_char_p, [C.c_int]),
            ("router_begin", None, [C.c_void_p, C.c_int, C.c_int]),
            ("router_end", None, [C.c_void_p, C.c_void_p]),
            ("sequence_begin", None, [C.c_int] * 3),
            ("sequence_end", None, [C.c_void_p] * 2),
        ):
            f = getattr(self.lib, key)
            f.argtypes = args
            f.restype = dtype
        self.names = {t.label(key, b): (b, key) for b in range(3) for key in old.CHECKS}
        self.names.update(
            {k.encode(): (3, k) for k in (*output.FULL, *output.HEAD, "ffn_moe_topk-3")}
        )
        self.active = False
        self.callback = binding.llama_cpp.ggml_backend_sched_eval_callback(self.capture)

    def start(self, group, actions, selected):
        need(
            type(actions) is int
            and actions in range(4)
            and (len(group) == 2 or not actions)
            and selected == [(i + 1) * group[0][3] - 1 for i in range(len(group))],
            "unsafe output schedule",
        )
        self.fallback = actions >> 1
        policy = 2 * (actions & 1)
        self.selected = selected
        self.nodes = {}
        self.ids = None
        self.calls = None
        self.before = None
        self.armed = None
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

    def capture(self, ptr, ask, ctx):
        if not self.active or self.error is not None:
            return False
        try:
            if self.lib.ggml_get_name(ptr) == b"ffn_moe_logits-3":
                dst = C.cast(ptr, t.Pointer).contents
                source = dst.src[1].contents
                addr = (C.addressof(source), source.data)
                need(
                    addr == self.before
                    and dst.data
                    and tuple(source.ne) == (2048, self.streams, 1, 1),
                    "unbound router input",
                )
                if ask:
                    need(
                        self.armed is None
                        and self.calls is None
                        and C.string_at(source.data, 8192 * self.streams)
                        == self.nodes["attn_post_norm-3"].tobytes(),
                        "changed router input",
                    )
                    self.lib.router_begin(ptr, self.streams, self.fallback)
                    self.armed = ptr
                else:
                    need(self.armed == ptr and self.calls is None, "router not armed")
                    calls = (C.c_int * 2)()
                    self.lib.router_end(ptr, calls)
                    self.armed = None
                    self.calls = list(calls)
                    need(
                        self.calls == [self.streams - 1 + self.fallback] * 2,
                        "unexpected dispatch",
                    )
            return super().capture(ptr, ask, ctx)
        except BaseException as exc:  # noqa: BLE001 - never propagate through ctypes
            self.error = exc
            return False

    def record(self, tensor, b, key, op):
        if b == 3 and key == "ffn_moe_topk-3":
            need(self.ids is None and op == "VIEW", "top eight selection")
            self.ids = old.read_ids(tensor, self.streams)
            return
        if b == 3 and key == "attn_post_norm-3":
            self.before = C.addressof(tensor), tensor.data
        if b == 3 and self.n == 110 and key in output.FULL:
            # The frozen V87 reader has no two-by-55 shape. Keep every other
            # geometry bound there and extend just the new whole-prompt case.
            if key == "Kcur-3" and op == "MUL_MAT":
                key = "Kcur_raw"
            if key == "Vcur-3" and op == "RESHAPE":
                key = "Vcur_view"
            need(key not in self.nodes, "duplicate 55+55 node")
            self.nodes[key] = equal_view(tensor, op, output.FULL[key])
            return
        super().record(tensor, b, key, op)

    def finish(self):
        probs = self.nodes.get("ffn_moe_probs-3")
        old_rows, out = super().finish()
        need(
            self.armed is None
            and self.calls is not None
            and self.ids is not None
            and probs is not None,
            "missing router",
        )
        for i, row in enumerate(old_rows):
            ids = self.ids[i]
            p = probs[i]
            top = p[ids]
            need(
                np.all(top[:-1] >= top[1:])
                and p.min() >= 0
                and top[-1] >= np.delete(p, ids).max(),
                "top eight do not match observed probabilities",
            )
            row["router"] = {
                "ids": ids.tolist(),
                "ids_digest": sha(ids.tobytes()),
                "workers": self.calls,
            }
        return old_rows, out


def equal_view(tensor, op, spec):
    expected, prefix = spec
    shape = (*prefix, 110, *((1,) * (3 - len(prefix))))
    need(
        tensor.kind == 0
        and tensor.data
        and op == expected
        and tuple(tensor.ne) == shape
        and tuple(tensor.nb) == (4, *(4 * np.cumprod(shape[:-1]))),
        "55+55 boundary",
    )
    x = np.frombuffer(C.string_at(tensor.data, int(np.prod(shape)) * 4), dtype="<f4")
    need(np.isfinite(x).all(), "invalid 55+55 values")
    return x.reshape(110, -1)
