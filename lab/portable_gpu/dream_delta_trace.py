"""One private CPU process, one synchronous decode with worker timestamps."""

import ctypes as C
import os
import time
from pathlib import Path

from ironmule._experience_store import encode, sha

from .dream_prompt import need

BINARY = "fec02967ced4ea8c9064aeac6dc594370572e37cd2cab0cfd22188acb5a2448f"


class Trace:
    def __init__(self, joined, keys, start):
        self.joined, self.keys, self.start = joined, keys, start
        self.calls, self.profile = [], []
        lib = Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml-cpu.so.1"
        need(sha(lib.read_bytes()) == BINARY, "wrong profiler")
        self.lib = C.CDLL(str(lib))
        self.lib.im_delta_begin.argtypes = []
        self.lib.im_delta_begin.restype = None
        self.lib.im_delta_end.argtypes = [C.POINTER(C.c_int64)]
        self.lib.im_delta_end.restype = C.c_int64

    def stop(self):
        buffer = (C.c_int64 * (2 * 18 * 14))()
        need(self.lib.im_delta_end(buffer) == 18, "layer count")
        layers = [[] for _ in range(18)]
        for t in (0, 1):
            for i, layer in enumerate(layers):
                offset = 14 * (t * 18 + i)
                r = buffer[offset : offset + 14]
                for pos in (8, 9, 10):
                    r[pos] -= self.start
                layer.append(r)
        self.profile.append(layers)

    def wrap(self, decode):
        def observe(b, outputs, **options):
            target = len(self.calls) == 3 or (len(self.calls) == 4 and not self.joined)
            if target:
                self.lib.im_delta_begin()
            start = time.monotonic_ns()
            try:
                picks = decode(b, outputs, **options)
                end = time.monotonic_ns()
            finally:
                if target:
                    self.stop()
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
