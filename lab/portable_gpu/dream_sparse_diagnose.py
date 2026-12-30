"""Synthetic-only fault localization. No serving path or performance label."""

import ctypes as C
import sys

from ironmule._experience_store import encode

from . import dream_sparse_worker as worker
from .dream_match import need


def boundary(binary, stage):
    need(stage in ("checked", "release"), "unknown numerical path")
    _, identity = worker.base.setup(binary)
    lib = worker.library("checked")
    worker.guard(lib)
    tests = []
    for n in range(1, 8):
        need(lib.im_sparse_synthetic(n) == n, "invalid stress width")
        reference = worker.snapshot(lib, 0, n, synthetic=True)
        for arm in range(worker.PROGRAMS + 1):
            values = (C.c_int64 * 28)()
            status = lib.im_sparse_probe(0, arm, values)
            ledgers = [list(values[j + 5 : j + 14]) for j in (0, 14)]
            need(
                status in (-2, n)
                and all(
                    v[0:7] == [arm, n, 8, 8 * n, 0, 8192 * n, 8192 * n] for v in ledgers
                ),
                "incomplete boundary intervention",
            )
            tests.append([n, arm, status, *[v[-2:] for v in ledgers]])
        need(reference == worker.snapshot(lib, 0, n, synthetic=True), "gold changed")
    return {
        "native": identity["native"],
        "rows": tests,
        "timing_labels": 0,
        "adopt": False,
        "g2": False,
        "model_execution": False,
    }


if __name__ == "__main__":
    print(encode(boundary(sys.argv[1], sys.argv[2])).decode())
