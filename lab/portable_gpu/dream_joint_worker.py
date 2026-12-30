"""Fresh joint CPU engine probes for the admitted dense and sparse routes."""

import ctypes as C
import os
import resource
import sys
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_sparse_ready as verified
from .dream_match import need

sparse = verified.worker
dense = sparse.dense
base = sparse.base
serving = sparse.serving
FULL = (5, 5, 5, 6)
CASES = (
    (55, 55),
    (26, 26),
    (55, 26),
    (23, 23),
    (37, 84),
    (149, 149),
    (55, 55),
    (59, 59),
    (55, 55, 26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    (26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55),
    (26, 55),
    (71, 71),
    (36, 36),
    (55, 55),
    (33, 54, 27, 46, 61, 33, 54, 83, 27, 27, 35, 61, 27, 46, 54, 61),
)
PARTS = ((0, 1, 2, 3, 4), (5, 6, 7), (8, 9), (10,), (11, 12, 13, 14), (15,))
ROUNDS = 3
CONTROLS = ("off", "dense", "sparse", "shadow")


def prompts(tok, i):
    sizes = CASES[i]
    seed = 35501 + i * 2
    if i in (0, 1, 2, 5, 8, 9, 10, 11):
        return serving.previous.prompts(tok, seed, sizes)
    result = []
    for j, width in enumerate(sizes):
        if i % 2:
            text = " ".join(
                f"Lot {seed}/{j}, point {m}. La température du lac atteint {(11 * m + 7 * j + 2) % 39} degrés en surface."
                for m in range(13)
            )
        else:
            text = " ".join(
                f"Fahrt {seed}/{j}, Halt {m}. Der Regionalzug hält {(m + 3 * j) % 7 + 1} Minuten am Bahnsteig."
                for m in range(13)
            )
        result.append(tok.encode(text, add_special_tokens=False)[:width])
    need(
        tuple(map(len, result)) == sizes
        and len(set(map(tuple, result))) == len(result),
        "truncated workload",
    )
    return result


def sequence(stage, i, cycle):
    if stage != "timed":
        return {
            "stock": ["off"],
            "parent": ["off"],
            "checked": ["capture", "dense", "sparse", "both"],
            "exact": ["capture", "off", "dense", "sparse", "shadow", "both"],
        }[stage]
    shift = (i + cycle) % 4
    controls = [CONTROLS[(k + shift) % 4] for k in (0, 1, 3, 2)]
    return [v for a in controls for v in (a, "both", a, "both", a, a)]


def matrix_receipt(lib, n, capture):
    out = (C.c_int64 * 104)()
    need(lib.im_dense_close(out) == 4, "expected four dense operations")
    records = [list(out[i : i + 13]) for i in range(0, 104, 13)]
    probes = []
    if capture:
        for j in range(4):
            w = dense.snapshot(lib, j, n)
            samples = [dense.probe(lib, j, m, n, 0) for m in (0, 3)]
            need(w == dense.snapshot(lib, j, n), "modified Q8 reference")
            probes.append({"witness": w, "checks": samples})
    return {"rows": n, "ledger": records, "probes": probes}


def expert_receipt(lib, n, width, capture):
    out = (C.c_int64 * 112)()
    need(lib.im_sparse_close(out) == 4, "expected four expert operations")
    records = [list(out[i : i + 14]) for i in range(0, 112, 14)]
    probes = []
    if capture:
        for j, arm in enumerate(FULL):
            count = width if j == 3 else n
            witness = sparse.snapshot(lib, j, count)
            checks = [sparse.probe(lib, j, m, count) for m in (0, arm)]
            need(witness == sparse.snapshot(lib, j, count), "modified Q5 reference")
            probes.append({"witness": witness, "checks": checks})
    return {"rows": n, "outputs": width, "ledger": records, "probes": probes}


def exercise(e, d, s, ids, mode):
    if mode == "off":
        wave = serving.exercise(e, ids, d, False)
        return {"arm": mode, "wave": wave, "dense": [], "sparse": []}
    original = e._decode_batch
    need(mode in ("capture", "shadow", "dense", "sparse", "both"), "unknown joint arm")
    control = mode in ("capture", "shadow")
    capture = mode == "capture"
    use_dense = mode != "sparse"
    use_sparse = mode != "dense"
    matrix = []
    experts = []

    def invoke(batch, outputs, **options):
        if batch.pos[0]:
            return original(batch, outputs, **options)
        rows = int(batch.n_tokens)
        width = len(outputs)
        need(2 <= rows <= 320 and 1 <= width <= 2 and rows % width == 0, "shape drift")
        if use_dense:
            choice = (-1 if capture else 0) if control else 3
            need(d.im_dense_open(choice, rows) == 1, "stale matrix gate")
        if use_sparse:
            if control:
                status = s.im_sparse_open(-1 if capture else 0, rows, width)
            else:
                status = s.im_joint_open(rows, width)
            need(status == 1, "stale expert gate")
        result = original(batch, outputs, **options)
        if use_dense:
            matrix.append(matrix_receipt(d, rows, capture))
        if use_sparse:
            experts.append(expert_receipt(s, rows, width, capture))
        return result

    with patch.object(e, "_decode_batch", invoke):
        wave = serving.exercise(e, ids, d, False)
    count = len(wave["calls"]) - 1
    need(
        count > 0
        and len(matrix) == count * use_dense
        and len(experts) == count * use_sparse,
        "missing dispatch",
    )
    return {"arm": mode, "wave": wave, "dense": matrix, "sparse": experts}


def run(binary, stage, index):
    need(
        stage in ("stock", "checked", "parent", "exact", "timed")
        and 0 <= index < len(PARTS) * (ROUNDS if stage == "timed" else 1),
        "unknown workload",
    )
    cycle, part = divmod(index, len(PARTS))
    model, identity = base.setup(binary)
    d = None if stage == "stock" else dense.library(stage)
    s = None
    if stage not in ("stock", "parent"):
        s = sparse.library(stage)
        need(d._handle == s._handle, "separate native gates")
        dense.guard(d, dense.ARMS)
        sparse.guard(s)
        verified.ready(s)
        s.im_joint_open.argtypes = [C.c_int] * 2
        s.im_joint_open.restype = C.c_int
        need(
            all(
                s.im_joint_open(a, b) == 0
                for a, b in ((1, 1), (3, 2), (4, 3), (321, 1))
            ),
            "unsafe joint API",
        )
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
        for i in PARTS[part]:
            ids = prompts(tok, i)
            panels.append(
                {
                    "case": i,
                    "inputs": base.prior.panel.receipt(ids),
                    "records": [
                        exercise(e, d, s, ids, v) for v in sequence(stage, i, cycle)
                    ],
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
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))).decode())
