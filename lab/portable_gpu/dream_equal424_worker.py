"""Observe bitwise duplicate Q8 rows in the frozen four-block CPU probe."""

import ctypes as C
import os
import resource
import sys
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_joint_worker as joint
from .dream_match import need

base = joint.base
MIX = (26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55)
CASES = ((55, 55),) * 7 + (
    (55, 26),
    (55, 55, 26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    MIX,
    (137, 137),
)
PARTS = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9), (10,), (11,))
MODES = ("both", "capture", "both", "capture", "both", "both")


def prompts(tok, i):
    sizes = CASES[i]
    if 3 <= i <= 6:
        sequences = [
            [
                (
                    27000
                    + 200 * i
                    + (
                        55 * j + k
                        if i == 3
                        else j
                        if i == 4
                        else k
                        if i == 5 and k < 47
                        else k + 55 * j
                        if i == 5
                        else (k + j) % 55
                    )
                )
                for k in range(n)
            ]
            for j, n in enumerate(sizes)
        ]
    else:
        sequences = []
        for j, n in enumerate(sizes):
            label = 42411 + 103 * i + j
            lines = []
            for k in range(16):
                value = (53 * k + 13 * label) % 117
                lines.append(
                    (
                        f"Slab {label} has {value} samples at rack {k}. Check the next tray.",
                        f"Messpunkt {label} zeigt {value} Liter im Abschnitt {k}. Wann wurde das Ventil geschlossen?",
                        f"Lot {label}, relevé {k}. Le capteur a mesuré {value} degrés avant la prochaine inspection.",
                    )[i % 3]
                )
            sequences.append(tok.encode(" ".join(lines), add_special_tokens=False)[:n])
    need(
        tuple(map(len, sequences)) == sizes
        and len(set(map(tuple, sequences))) == len(sizes),
        "training input",
    )
    return sequences


def classes(rows):
    representatives = {}
    return [representatives.setdefault(x, i) for i, x in enumerate(rows)]


def observe(lib, index, rows, witness):
    a, b, c = (C.c_void_p() for _ in range(3))
    need(
        lib.im_dense_view(index, C.byref(a), C.byref(b), C.byref(c)) == rows
        and a.value
        and b.value
        and c.value,
        "missing projection",
    )
    data = C.string_at(b, rows * 2176)
    result = C.string_at(c, rows * 32768)
    need([sha(data), sha(result)] == witness[1:], "changed snapshot")
    x = [data[i : i + 2176] for i in range(0, len(data), 2176)]
    y = [result[i : i + 32768] for i in range(0, len(result), 32768)]
    sources = classes(x)
    need(all(y[i] == y[j] for i, j in enumerate(sources)), "non-deterministic matmul")
    # Independent reference without a hash table.
    need(
        all(x.index(buf) == j for buf, j in zip(x, sources, strict=True)),
        "row partition",
    )
    return {"operand": sources, "result": classes(y), "verified": rows * 8192}


def capture(engine, d, s, ids, mode):
    if mode != "capture":
        return {"trial": joint.exercise(engine, d, s, ids, mode), "equality": []}
    original = joint.matrix_receipt
    partitions = []

    def inspect(lib, n, active):
        need(active, "missing snapshot")
        receipt = original(lib, n, active)
        partitions.append(
            [
                observe(lib, k, n, item["witness"])
                for k, item in enumerate(receipt["probes"])
            ]
        )
        return receipt

    with patch.object(joint, "matrix_receipt", inspect):
        trial = joint.exercise(engine, d, s, ids, mode)
    need(len(partitions) == len(trial["dense"]) > 0, "projection count")
    return {"trial": trial, "equality": partitions}


def run(binary, stage, index):
    need(stage in ("stock", "trace") and 0 <= index < len(PARTS), "unplanned group")
    model, identity = base.setup(binary)
    d = s = None
    order = ["off"]
    if stage == "trace":
        d = joint.dense.library("exact")
        s = joint.sparse.library("exact")
        need(d._handle == s._handle, "separate native gates")
        joint.dense.guard(d, joint.dense.ARMS)
        joint.sparse.guard(s)
        joint.verified.ready(s)
        s.im_joint_open.argtypes = [C.c_int] * 2
        s.im_joint_open.restype = C.c_int
        need(
            all(
                s.im_joint_open(a, b) == 0
                for a, b in ((1, 1), (3, 2), (4, 3), (321, 1))
            ),
            "unsafe joint API",
        )
        order = MODES
    groups = []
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
        for i in PARTS[index]:
            ids = prompts(tok, i)
            groups.append(
                {
                    "case": i,
                    "inputs": base.prior.panel.receipt(ids),
                    "symbols": classes(
                        [
                            t
                            for j in sorted(range(len(ids)), key=lambda j: len(ids[j]))
                            for t in ids[j]
                        ]
                    ),
                    "records": [capture(e, d, s, ids, mode) for mode in order],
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
        "panels": groups,
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))).decode())
