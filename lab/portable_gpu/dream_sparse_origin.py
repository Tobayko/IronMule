"""Intervene on CPU table initialization in a fresh sandbox. No model or timing."""

import ctypes as C
import math
import struct
import sys

from ironmule._experience_store import encode, sha

from . import dream_sparse_worker as worker
from .dream_match import need


def table(lib):
    half = (C.c_float * 65536).in_dll(lib, "ggml_table_f32_f16")
    bad = 0
    for i, value in enumerate(half):
        oracle = struct.unpack("<e", i.to_bytes(2, "little"))[0]
        if math.isnan(oracle):
            bad += not math.isnan(value)
        else:
            bad += struct.pack("<f", oracle) != struct.pack("<f", value)
    return {"wrong": bad, "digest": sha(half), "nonzero": sum(x != 0 for x in half)}


def results(lib, n):
    x, y, out, ids = (C.c_void_p() for _ in range(4))
    need(
        lib.im_sparse_view(0, *[C.byref(p) for p in (x, y, out, ids)]) == n
        and out.value,
        "incorrect synthetic output shape",
    )
    return (C.c_float * (n * 8 * 2048)).from_address(out.value)


def series(lib):
    tests, frames = [], []
    before = table(lib)
    for n in range(1, 8):
        need(lib.im_sparse_synthetic(n) == n, "invalid stress width")
        reference = worker.snapshot(lib, 0, n, synthetic=True)
        gold = results(lib, n)
        frames.append(
            {
                "inputs": sha(
                    encode({k: v for k, v in reference.items() if k != "output"})
                ),
                "output": reference["output"],
                "first": gold[0],
                "nonzero": sum(v != 0 for v in gold),
            }
        )
        for arm in range(worker.PROGRAMS + 1):
            values = (C.c_int64 * 28)()
            status = lib.im_sparse_probe(0, arm, values)
            ledgers = [list(values[j + 5 : j + 14]) for j in (0, 14)]
            need(
                status == n
                and all(
                    v[:7] == [arm, n, 8, 8 * n, 0, 8192 * n, 8192 * n] for v in ledgers
                ),
                "damaged guard or incomplete intervention",
            )
            tests.append([n, arm, status, *[v[-2:] for v in ledgers]])
        need(reference == worker.snapshot(lib, 0, n, synthetic=True), "gold changed")
    need(before == table(lib), "reference table mutated")
    return {"table": before, "frames": frames, "rows": tests}


def intervention(binary, stage):
    need(stage in ("checked", "release"), "unknown numerical path")
    _, identity = worker.base.setup(binary)
    lib = worker.library("checked")
    worker.guard(lib)
    lib.ggml_cpu_init.argtypes = []
    lib.ggml_cpu_init.restype = None
    cold = series(lib)
    lib.ggml_cpu_init()
    once = series(lib)
    lib.ggml_cpu_init()
    twice = series(lib)
    return {
        "native": identity["native"],
        "phases": [cold, once, twice],
        "timing_labels": 0,
        "adopt": False,
        "g2": False,
        "model_execution": False,
    }


if __name__ == "__main__":
    print(encode(intervention(sys.argv[1], sys.argv[2])).decode())
