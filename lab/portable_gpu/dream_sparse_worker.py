"""Execute real GGML dispatch, then compare small expert rows inside the sandbox."""

import ctypes as C
import os
import resource
import sys
import time
from collections import Counter
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_dense_williams as crossover
from .dream_match import need

dense = crossover.old
base = dense.base
serving = dense.serving
I64 = dense.I64
PTR = dense.VP
CASES = ((55, 55), (26, 26), (55,), (26,), (41, 41), (149, 149))
SPLIT = ((0, 1, 2), (3, 4, 5))
PROGRAMS = 8
clock = time.monotonic_ns


def library(stage):
    lib = serving.previous.w.library()
    lib.im110_open.argtypes = [C.c_int] * 3
    if stage == "parent":
        return lib
    for func, args in {
        "open": [C.c_int] * 3,
        "close": [I64],
        "size": [],
        "view": [C.c_int, PTR, PTR, PTR, PTR],
        "probe": [C.c_int, C.c_int, I64],
        "synthetic": [C.c_int],
    }.items():
        op = getattr(lib, "im_sparse_" + func)
        op.argtypes = args
        op.restype = C.c_int
    return lib


def guard(lib):
    data = (C.c_int64 * 112)()
    need(
        lib.im_sparse_size() == PROGRAMS
        and lib.im_sparse_close(data) == -1
        and lib.im_sparse_probe(0, 0, data) == -1
        and all(
            lib.im_sparse_open(*entry) == 0
            for entry in (
                (-2, 55, 1),
                (PROGRAMS + 1, 55, 1),
                (1, 321, 1),
                (1, 1, 1),
                (1, 23, 2),
                (1, 26, 0),
                (0, 18, 3),
            )
        )
        and lib.im_sparse_synthetic(0) == lib.im_sparse_synthetic(8) == -1,
        "unsafe native API",
    )


def snapshot(lib, node, n, *, synthetic=False):
    x, y, out, ids = (C.c_void_p() for _ in range(4))
    need(
        lib.im_sparse_view(node, *[C.byref(ptr) for ptr in (x, y, out, ids)]) == n
        and all(p.value for p in (x, y, out, ids))
        and len({p.value for p in (x, y, out, ids)}) == 4,
        "invalid frame",
    )
    routing = list((C.c_int32 * (8 * n)).from_address(ids.value))
    need(
        all(0 <= p < 256 for p in routing)
        and all(len(set(routing[j : j + 8])) == 8 for j in range(0, n * 8, 8)),
        "unrecognized expert",
    )
    histogram = Counter(routing)
    width = 1 if synthetic else 256

    def digest(p, length):
        return sha((C.c_uint8 * length).from_address(p.value))

    return {
        "x": digest(x, width * 2048 * 2 * 176),
        "y": digest(y, n * 8 * 2 * 292),
        "output": digest(out, n * 8 * 2048 * 4),
        "routing": digest(ids, n * 8 * 4),
        "assignments": [histogram[i] for i in range(256)],
    }


def probe(lib, node, arm, n):
    data = (C.c_int64 * 28)()
    cpu = time.process_time_ns()
    before = clock()
    rc = lib.im_sparse_probe(node, arm, data)
    after = clock()
    retired = time.process_time_ns()
    workers = [list(data[j : j + 14]) for j in (0, 14)]
    need(
        rc == n
        and all(
            r[5:7] == [arm, n] and r[10] == r[11] > 0 and r[-2:] == [0, 0]
            for r in workers
        ),
        "failed sparse numeric or red-zone check",
    )
    return [before, after, cpu, retired, *workers]


def stress(lib):
    samples = []
    for n in range(1, 8):
        need(lib.im_sparse_synthetic(n) == n, "boundary case")
        before = snapshot(lib, 0, n, synthetic=True)
        checks = [probe(lib, 0, m, n) for m in range(9)]
        need(snapshot(lib, 0, n, synthetic=True) == before, "altered reference")
        samples.append({"witness": before, "records": checks})
    return samples


def exercise(e, lib, ids, mode):
    caller = e._decode_batch
    records = []

    def linked(b, outputs, **options):
        if b.pos[0]:
            return caller(b, outputs, **options)
        rows, count = int(b.n_tokens), len(outputs)
        need(
            lib.im_sparse_open(mode, rows, count) == 1
            and lib.im_sparse_open(0, rows, count) == 0,
            "operator outside intended call",
        )
        result = caller(b, outputs, **options)
        out = (C.c_int64 * 112)()
        need(lib.im_sparse_close(out) == 4, "expected four Q5 operations")
        records.append([list(out[i : i + 14]) for i in range(0, 112, 14)])
        return result

    with patch.object(e, "_decode_batch", linked):
        wave = serving.exercise(e, ids, lib, False)
    need(
        len(records) == len(wave["calls"]) - 1 and records,
        "unexpected prefill coverage",
    )
    return wave, records


def observe(lib, stage, i, shape):
    probes = []
    for layer in range(4):
        n = sum(shape) if layer < 3 else len(shape)
        witness = snapshot(lib, layer, n)
        schedule = crossover.schedule(stage, i, layer, PROGRAMS)
        checks = [probe(lib, layer, m, n) for m in schedule]
        need(snapshot(lib, layer, n) == witness, "changed sparse reference")
        probes.append({"witness": witness, "records": checks})
    return probes


def run(binary, stage, index):
    need(
        stage in ("stock", "checked", "parent", "exact", "timed")
        and 0 <= index < len(SPLIT),
        "unknown workload",
    )
    crossover.guard()
    model, identity = base.setup(binary)
    lib = None if stage == "stock" else library(stage)
    tracing = stage in ("checked", "exact", "timed")
    edge = []
    if tracing:
        guard(lib)
        if stage in ("checked", "exact") and index == 0:
            edge = stress(lib)
    panels = []
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        need(
            e.n_vocab == 248320
            and not e._moe_ordered
            and e.settings["flash_attn"]
            and e.recurrent
            and not e.prefix_reuse
            and e._argmax_only is None,
            "backend",
        )
        e.prefill_batch = True
        for i in SPLIT[index]:
            sizes = CASES[i]
            ids = serving.previous.prompts(tok, 35001 + 2 * i, sizes)
            if tracing:
                wave, records = exercise(e, lib, ids, -1)
                need(len(records) == 1, "missing output group")
                probes = observe(lib, stage, i, sizes)
            else:
                wave = serving.exercise(e, ids, lib, False)
                records, probes = [], []
            panels.append(
                {
                    "case": i,
                    "inputs": base.prior.panel.receipt(ids),
                    "live": wave,
                    "operations": records,
                    "probes": probes,
                }
            )
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    need(os.sched_getaffinity(0) == {0, 1}, "changed affinity")
    return {
        "identity": identity,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "stage": stage,
        "index": index,
        "panels": panels,
        "synthetic": edge,
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))).decode())
