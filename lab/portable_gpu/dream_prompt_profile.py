"""Trace only the target prefill calls on the isolated V70 operator build."""

import ctypes as C
import os
import time
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_prompt as plan

need = plan.need
Node = plan.trace.Node


class Trace:
    def __init__(self, joined, keys, start):
        self.joined = joined
        self.keys = keys
        self.start = start
        self.calls = []
        self.profile = []
        lib = C.CDLL(str(Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml-cpu.so.1"))
        lib.im_begin.argtypes = []
        lib.im_begin.restype = None
        lib.im_end.argtypes = [C.POINTER(C.POINTER(Node))]
        lib.im_end.restype = C.c_int
        self.lib = lib

    def wrap(self, decode):
        def observe(b, outputs, **options):
            target = len(self.calls) == 3 or (len(self.calls) == 4 and not self.joined)
            buf = C.POINTER(Node)()
            if target:
                self.lib.im_begin()
            start = time.monotonic_ns()
            try:
                picks = decode(b, outputs, **options)
                end = time.monotonic_ns()
            finally:
                if target:
                    count = self.lib.im_end(C.byref(buf))
            if target:
                need(0 < count <= 8192, "truncated graph")
                stats = {}
                for i in range(count):
                    node = buf[i]
                    key = (
                        node.op.decode(),
                        node.dtype.decode(),
                        node.k,
                        node.m,
                        node.n,
                        node.fused,
                    )
                    item = stats.setdefault(key, [0, 0])
                    item[0] += 1
                    item[1] += node.ns
                self.profile.append([[*k, *v] for k, v in sorted(stats.items())])
            rows = [
                [int(b.token[i]), int(b.pos[i]), int(b.seq_id[i][0]), bool(b.logits[i])]
                for i in range(b.n_tokens)
            ]
            need(
                all(b.n_seq_id[i] == 1 for i in range(len(rows)))
                and list(outputs) == [i for i, r in enumerate(rows) if r[3]],
                "native layout",
            )
            self.calls.append(
                [
                    0,
                    start - self.start,
                    end - self.start,
                    sha(encode(rows)),
                    [self.keys[rows[i][2]] for i in outputs],
                    list(picks),
                ]
            )
            return picks

        return observe
