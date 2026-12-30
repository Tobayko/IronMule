"""Capture actual Q8_0 operands and replay exact isolated projections in memory."""

import ctypes as C
import os
import resource
import sys
import time
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_census336_worker as serving
from .dream_match import need

base = serving.base
clock = time.monotonic_ns
CASES = ((55, 55), (26, 26), (55,), (26,), (38, 38), (149, 149))
SYNTHETIC = ((2, 0), (17, 1), (29, 0), (319, 0), (320, 0))
ARMS = 8
I64 = C.POINTER(C.c_int64)
VP = C.POINTER(C.c_void_p)


def library(stage):
    lib = serving.previous.w.library()
    lib.im110_open.argtypes = [C.c_int] * 3
    if stage == "parent":
        return lib
    for func, args in {
        "size": [],
        "open": [C.c_int, C.c_int],
        "close": [I64],
        "probe": [C.c_int, C.c_int, I64],
        "synthetic": [C.c_int, C.c_int],
        "view": [C.c_int, VP, VP, VP],
    }.items():
        op = getattr(lib, "im_dense_" + func)
        op.argtypes = args
        op.restype = C.c_int
    return lib


def guard(lib, arms):
    dummy = (C.c_int64 * 104)()
    need(
        lib.im_dense_size() == arms
        and lib.im_dense_close(dummy) == -1
        and all(
            lib.im_dense_open(m, n) == 0
            for m, n in ((-2, 55), (arms + 1, 55), (1, 321), (1, 1))
        )
        and lib.im_dense_probe(0, 0, dummy) == -1
        and lib.im_dense_synthetic(321, 0) == -1
        and lib.im_dense_synthetic(2, 2) == -1,
        "unsafe native entry point",
    )


def snapshot(lib, i, n):
    x, y, out = (C.c_void_p() for _ in range(3))
    need(
        lib.im_dense_view(i, C.byref(x), C.byref(y), C.byref(out)) == n
        and x.value
        and y.value
        and out.value
        and len({x.value, y.value, out.value}) == 3,
        "missing snapshot",
    )
    return [
        sha(C.string_at(ptr, count))
        for ptr, count in ((x, 8192 * 64 * 34), (y, n * 64 * 34), (out, n * 8192 * 4))
    ]


def probe(lib, i, arm, n, wrap):
    data = (C.c_int64 * 26)()
    a = time.process_time_ns()
    start = clock()
    rc = lib.im_dense_probe(i, arm, data)
    end = clock()
    b = time.process_time_ns()
    workers = [list(data[j : j + 13]) for j in (0, 13)]
    need(
        rc == n
        and all(
            w[6] == arm
            and w[9] == int(bool(arm) and wrap)
            and w[10:] == [n * 4096, 0, 0]
            for w in workers
        ),
        "unsafe or inaccurate probe",
    )
    return [start, end, a, b, *workers]


def synthetic(lib, arms):
    result = []
    for n, wrap in SYNTHETIC:
        need(
            lib.im_dense_synthetic(n, wrap) == 1 - wrap, "unsafe signed-byte treatment"
        )
        witness = snapshot(lib, 0, n)
        records = [probe(lib, 0, i, n, wrap) for i in range(arms + 1)]
        need(snapshot(lib, 0, n) == witness, "changed synthetic reference")
        result.append(
            {"width": n, "wrap": wrap, "witness": witness, "records": records}
        )
    return result


def capture(e, lib, ids, mode):
    n = sum(map(len, ids))
    call = e._decode_batch
    records = []

    def linked(b, outputs, **options):
        if b.pos[0]:
            return call(b, outputs, **options)
        need(
            int(b.n_tokens) == n and not records and lib.im_dense_open(mode, n) == 1,
            "operator outside intended call",
        )
        need(lib.im_dense_open(0, n) == 0, "nested observer")
        output = call(b, outputs, **options)
        out = (C.c_int64 * 104)()
        need(lib.im_dense_close(out) == 4, "expected four dense operations")
        records.extend([list(out[i : i + 13]) for i in range(0, 104, 13)])
        return output

    with patch.object(e, "_decode_batch", linked):
        result = serving.exercise(e, ids, lib, False)
    need(len(records) == 8 and len(result["calls"]) == 2, "wrong graph")
    return result, records


def schedule(stage, case, node, arms):
    if stage != "timed":
        return list(range(arms + 1))
    # Rotate and reverse, then cover both A B AA and B A AA per program.
    sequence = []
    for offset in range(arms):
        k = case * 4 + node
        pos = (offset + k // 2) % arms
        arm = 1 + (pos if k % 2 == 0 else arms - 1 - pos)
        sequence.extend([0, arm, 0, arm, 0, 0])
    return sequence


def diagnose(lib, stage, case, n, arms):
    series = []
    for node in range(4):
        witness = snapshot(lib, node, n)
        measurements = [
            probe(lib, node, m, n, 0) for m in schedule(stage, case, node, arms)
        ]
        need(snapshot(lib, node, n) == witness, "changed GGML reference")
        series.append({"witness": witness, "records": measurements})
    return series


CHUNKS = ((0, 1, 2), (3, 4, 5))


def run(binary, stage, index):
    need(
        stage in ("stock", "checked", "parent", "exact", "timed")
        and 0 <= index < len(CHUNKS),
        "unknown wave",
    )
    model, identity = base.setup(binary)
    lib = None if stage == "stock" else library(stage)
    tracing = stage not in ("stock", "parent")
    stress = []
    if tracing:
        guard(lib, ARMS)
        if stage in ("checked", "exact") and index == 0:
            stress = synthetic(lib, ARMS)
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
        for case in CHUNKS[index]:
            sizes = CASES[case]
            seed = 34001 + 2 * case
            ids = serving.previous.prompts(tok, seed, sizes)
            if tracing:
                wave, records = capture(e, lib, ids, -1)
                samples = diagnose(lib, stage, case, sum(sizes), ARMS)
            else:
                wave = serving.exercise(e, ids, lib, False)
                records, samples = [], []
            panels.append(
                {
                    "case": case,
                    "seed": seed,
                    "sizes": list(sizes),
                    "inputs": base.prior.panel.receipt(ids),
                    "live": wave,
                    "operations": records,
                    "probes": samples,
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
        "synthetic": stress,
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))).decode())
