"""Conditional CPU transfer. All output rows are restored before the graph proceeds."""

import ctypes as C
import os
import resource
import sys
import time
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_equal426_worker as unit
from .dream_match import need

joint = unit.survey.joint
base = unit.base
MIX = unit.survey.MIX
CASES = (
    (55, 55),
    (26, 26),
    (55, 26),
    (25, 25),
    (57, 88),
    (149, 149),
    (55, 55),
    (55, 55),
    (55, 55, 26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    MIX,
    (26, 55),
    (33, 33),
    (39, 107),
    (55, 55),
    (38, 27, 42, 59, 32, 38, 27, 75, 32, 59, 33, 42, 39, 42, 39, 33),
)
PARTS = ((0, 1, 2, 3, 4), (5, 6, 7), (8, 9), (10,), (11, 12, 13, 14), (15,))
CONTROLS = ("off", "dense", "sparse", "shadow", "both", "sham")
ARM = 1
RELABEL = (
    (4, 3, 5, 1, 2, 0),
    (0, 3, 5, 2, 4, 1),
    (2, 3, 4, 5, 1, 0),
    (2, 3, 0, 4, 5, 1),
    (4, 1, 0, 5, 2, 3),
    (5, 1, 2, 0, 4, 3),
    (2, 1, 4, 0, 5, 3),
    (3, 4, 5, 1, 0, 2),
)
CLOCK = time.monotonic_ns


def prompts(tok, i):
    sizes = CASES[i]
    if i == 7:
        return [[47013 + 55 * j + k for k in range(55)] for j in range(2)]
    result = []
    for j, n in enumerate(sizes):
        code = 42831 + 103 * i + j
        lines = []
        for k in range(24):
            value = (23 * k + 7 * i + 11 * j) % 163
            lines.append(
                (
                    f"Report {code} at {k} UTC. Pump {value} returned a high pressure warning. List the next inspection steps.",
                    f"Fiche {code} du secteur {value}, ligne {k}. Indiquer le trajet et calculer la distance totale.",
                    f"Protokoll {code}, Abschnitt {k}. Bei {value} Grad wurde das Ventil geschlossen. Wie verändert sich der Druck?",
                    f"Registro {code} para el lote {value}. Explica por qué el evento {k} cambió la hora de salida.",
                    f"Track {code} parcel {k} has {value} labels. Recheck the manifest before signing.",
                )[(i + j) % 5]
            )
        result.append(tok.encode(" ".join(lines), add_special_tokens=False)[:n])
    need(
        tuple(map(len, result)) == sizes
        and len(set(map(tuple, result))) == len(result),
        "input mismatch",
    )
    return result


def sequence(stage, i, cycle, half):
    if stage != "timed":
        return {
            "stock": ["off"],
            "parent": ["off"],
            "prior": list(CONTROLS[:-1]),
            "checked": ["capture", "bundle", "sham"],
            "exact": ["capture", *CONTROLS, "bundle"],
        }[stage]
    row = [
        CONTROLS[RELABEL[i // 2][(i + 2 * cycle + d) % 6]] for d in (0, 1, -1, 2, -2, 3)
    ]
    return [
        mode
        for base_name in row[3 * half : 3 * half + 3]
        for mode in (base_name, "bundle", base_name, "bundle", base_name, base_name)
    ]


def capture(engine, d, s, ids):
    # All preflight probes happen inside the call that owns the current
    # snapshot. An independent verifier checks the non-overlapping order.
    saved = []
    original = joint.matrix_receipt
    decode = engine._decode_batch
    groups = 0

    def inner(batch, outputs, **options):
        nonlocal groups
        groups = len(outputs)
        return decode(batch, outputs, **options)

    def verify(lib, n, capture):
        need(capture and groups in (1, 2), "missing operand")
        row = original(lib, n, capture)
        saved.append(unit.replay(lib, n, groups, (0, ARM, 8 + ARM)))
        return row

    with (
        patch.object(engine, "_decode_batch", inner),
        patch.object(joint, "matrix_receipt", verify),
    ):
        trial = joint.exercise(engine, d, s, ids, "capture")
    need(len(saved) == len(trial["dense"]) > 0, "projection preflight")
    return trial, saved


class Buffers:
    """One bounded receipt per possible prefill. Never store input tensors."""

    def __init__(self, n):
        self.raw = [
            (
                (C.c_int64 * 104)(),
                (C.c_int64 * 112)(),
                (C.c_int64 * (2 * unit.DETAIL))(),
            )
            for _ in range(n)
        ]
        self.count = 0

    def read(self, sizes, dense, sparse, detail):
        matrices = []
        routes = []
        records = []
        need(self.count == len(sizes), "unexpected buffer count")
        for (rows, groups), (a, b, c) in zip(
            sizes, self.raw[: self.count], strict=True
        ):
            if dense:
                matrices.append(
                    {
                        "rows": rows,
                        "ledger": [list(a[j : j + 13]) for j in range(0, 104, 13)],
                        "probes": [],
                    }
                )
            if sparse:
                routes.append(
                    {
                        "rows": rows,
                        "outputs": groups,
                        "ledger": [list(b[j : j + 14]) for j in range(0, 112, 14)],
                        "probes": [],
                    }
                )
            if detail:
                records.append(unit.details(c, rows))
        self.count = 0
        return matrices, routes, records


def invoke(engine, d, s, ids, mode, buffers):
    if mode == "capture":
        return capture(engine, d, s, ids)
    if mode == "off":
        return joint.exercise(engine, d, s, ids, "off"), []
    need(mode in (*CONTROLS, "bundle") and not buffers.count, "stale worker state")
    extended = mode in ("sham", "bundle")
    dense = mode != "sparse"
    sparse = mode != "dense"
    decode = engine._decode_batch
    sizes = []

    def dispatch(batch, outputs, **options):
        if batch.pos[0]:
            return decode(batch, outputs, **options)
        rows = int(batch.n_tokens)
        groups = len(outputs)
        need(
            groups in (1, 2)
            and 2 <= rows <= 320
            and rows % groups == 0
            and buffers.count < len(buffers.raw),
            "shape",
        )
        a, b, c = buffers.raw[buffers.count]
        buffers.count += 1
        sizes.append((rows, groups))
        if extended:
            need(
                d.im_eq_open(ARM if mode == "bundle" else ARM + 8, rows, groups) == 1,
                "stale first projection",
            )
        elif dense:
            need(
                d.im_dense_open(0 if mode == "shadow" else 3, rows) == 1, "stale matrix"
            )
        if sparse:
            status = (
                s.im_sparse_open(0, rows, groups)
                if mode == "shadow"
                else s.im_joint_open(rows, groups)
            )
            need(status == 1, "stale expert")
        result = decode(batch, outputs, **options)
        if extended:
            need(d.im_eq_close(a, c) == 4, "first projection boundary")
        elif dense:
            need(d.im_dense_close(a) == 4, "dense coverage")
        if sparse:
            need(s.im_sparse_close(b) == 4, "expert coverage")
        return result

    with patch.object(engine, "_decode_batch", dispatch):
        wave = joint.serving.exercise(engine, ids, d, False)
    need(buffers.count == len(wave["calls"]) - 1 > 0, "lost prefill")
    matrices, routes, records = buffers.read(sizes, dense, sparse, extended)
    return {"arm": mode, "wave": wave, "dense": matrices, "sparse": routes}, records


def libraries(stage):
    if stage == "stock":
        return None, None
    if stage == "parent":
        return unit.dense.library("parent"), None
    d = unit.dense.library("exact") if stage == "prior" else unit.library("exact")
    s = joint.sparse.library("exact")
    need(d._handle == s._handle, "separate libraries")
    joint.dense.guard(d, joint.dense.ARMS)
    joint.sparse.guard(s)
    joint.verified.ready(s)
    s.im_joint_open.argtypes = [C.c_int] * 2
    s.im_joint_open.restype = C.c_int
    need(
        all(s.im_joint_open(a, b) == 0 for a, b in ((1, 1), (3, 2), (4, 3), (321, 1))),
        "unsafe joint API",
    )
    return d, s


def run(binary, stage, index):
    need(
        stage in ("stock", "parent", "prior", "checked", "exact", "timed")
        and 0 <= index < len(PARTS) * (6 if stage == "timed" else 1),
        "unknown workload",
    )
    group, part = divmod(index, len(PARTS))
    cycle, half = divmod(group, 2)
    model, identity = base.setup(binary)
    d, s = libraries(stage)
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
            buffers = Buffers(len(ids))
            events = []
            for mode in sequence(stage, i, cycle, half):
                start = CLOCK()
                trial, extra = invoke(e, d, s, ids, mode, buffers)
                end = CLOCK()
                events.append({"trial": trial, "extra": extra, "span": [start, end]})
            panels.append(
                {"case": i, "inputs": base.prior.panel.receipt(ids), "records": events}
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
