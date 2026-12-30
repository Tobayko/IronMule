"""Private laboratory control packets and exact state comparisons outside timing."""

import ctypes as C
import os
from pathlib import Path

from ironmule._experience_store import sha

from .dream_cold_build import need

BINARY = "fabb46f18200fbab238f8df8023402ee452c50f14c24961b825c4e1d0180facb"
SOURCE = "5ae7e22ce2fbef705587b4b80394427dde2d2e2cc6dd0b581dc0e6b92be21870"


def snapshot(e, slot):
    length = e.L.llama_state_seq_get_size(e.ctx, slot)
    need(16 * 1024**2 <= length <= 64 * 1024**2, "state length")
    data = (C.c_uint8 * length)()
    need(
        e.L.llama_state_seq_get_data(e.ctx, data, length, slot) == length,
        "state capture failed",
    )
    return [slot, length, sha(bytes(data))]


class Witness:
    def __init__(self):
        path = Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml-cpu.so.1"
        need(sha(path.read_bytes()) == BINARY, "unverified library")
        self.lib = C.CDLL(str(path))
        self.lib.im_cold_reset.argtypes = []
        self.lib.im_cold_reset.restype = None
        self.lib.im_cold_read.argtypes = [C.POINTER(C.c_int64)]
        self.lib.im_cold_read.restype = C.c_int

    def begin(self):
        self.lib.im_cold_reset()

    def end(self):
        buf = (C.c_int64 * (2 * 216 * 5))()
        n = self.lib.im_cold_read(buf)
        need(0 < n <= 216 and n % 18 == 0, "layer count")
        return [
            [buf[5 * (t * 216 + i) : 5 * (t * 216 + i + 1)] for t in (0, 1)]
            for i in range(n)
        ]


def verify(records, shapes):
    need(
        type(records) is list and len(records) == 18 * len(shapes) > 0, "layer coverage"
    )
    chunks = 0
    for i, lanes in enumerate(records):
        w, n = shapes[i // 18]
        direct = w in (26, 55) and n in (1, 2)
        need(type(lanes) is list and len(lanes) == 2, "worker count")
        seen = 0
        for t, r in enumerate(lanes):
            need(
                type(r) is list
                and len(r) == 5
                and all(type(x) is int for x in r)
                and r[:2] == [w, n],
                "layout drift",
            )
            mask, unused = (r[2], r[3]) if direct else (r[3], r[2])
            need(
                unused == 0
                and 0 < mask <= 255
                and not seen & mask
                and mask & (1 << t)
                and mask.bit_count() == r[4],
                "wrong dispatch",
            )
            seen |= mask
            chunks += r[4] if direct else 0
        need(seen == 255, "missing thread work")
    return {"direct": chunks, "stock": len(records) * 8 - chunks}
