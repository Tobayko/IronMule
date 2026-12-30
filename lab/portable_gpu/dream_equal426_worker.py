"""Crossover on the first cold projection only. Direct original outputs per call."""

import ctypes as C
import os
import resource
import sys
import time
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_equal424_worker as survey
from .dream_match import need

dense = survey.joint.dense
base = dense.base
CLOCK = time.monotonic_ns
DETAIL = 648
CASES = (
    ((55, 55), (26, 26), (29,), (64, 64), (44, 44), (71,), (89, 89), (157, 157)),
    ((55, 55), (33, 33), (37,), (72, 72), (53, 53), (79,), (103, 103), (151, 151)),
)
SYNTH = (
    (0, 2, 2),
    (0, 110, 2),
    (1, 320, 1),
    (2, 31, 1),
    (3, 74, 2),
    (4, 110, 2),
    (5, 319, 1),
)
PARTS = ((0, 1, 2, 3), (4, 5, 6, 7))


def inputs(tok, fold, i):
    result = []
    for j, n in enumerate(CASES[fold][i]):
        label = 42631 + 191 * i + 3 * j + 14000 * fold
        lines = []
        for k in range(32):
            val = (7 * k + 11 * j + 13 * i) % 107
            if fold:
                text = (
                    f"Beleg {label}: Die Kiste im Lager {val} ist belegt.",
                    f"Tour {label} passe par le port {val} avant le retour au port.",
                    f"Ref {label} input {val}. Read the input again.",
                    f"El tren {label} recorre {val} estaciones de la línea {k}.",
                )[i % 4]
            else:
                text = (
                    f"Unit {label}, row {val}. Load the row into unit {label}.",
                    f"Rang {label} enthält Teil {val}, Rang {label} enthält Teil {val}.",
                    f"Index {label} et mesure {val}. Vérifier la mesure.",
                    f"Registro {label} insieme {val}. Leggere il registro.",
                )[i % 4]
            lines.append(text)
        result.append(tok.encode(" ".join(lines), add_special_tokens=False)[:n])
    need(
        tuple(map(len, result)) == CASES[fold][i]
        and len(set(map(tuple, result))) == len(result),
        "prompt shape",
    )
    return result


def library(stage):
    lib = dense.library(stage)
    dense.guard(lib, dense.ARMS)
    for k, args in {
        "size": [],
        "open": [C.c_int] * 3,
        "close": [dense.I64, dense.I64],
        "probe": [C.c_int] * 3 + [dense.I64],
        "synth": [C.c_int] * 3,
    }.items():
        func = getattr(lib, "im_eq_" + k)
        func.argtypes = args
        func.restype = C.c_int
    buf = (C.c_int64 * (26 + 2 * DETAIL))()
    need(
        lib.im_eq_size() == 8
        and lib.im_eq_close(buf, buf) == -1
        and lib.im_eq_probe(0, 0, 1, buf) == -1
        and all(
            lib.im_eq_open(*args) == 0
            for args in (
                (1, 1, 1),
                (1, 321, 1),
                (-1, 4, 1),
                (17, 4, 1),
                (2, 5, 2),
                (2, 6, 0),
                (2, 9, 3),
            )
        )
        and lib.im_eq_synth(0, 4, 3) == -1
        and lib.im_eq_synth(6, 4, 2) == -1,
        "unsafe shape",
    )
    return lib


def details(data, n):
    pair = []
    for pos in (0, DETAIL):
        head = list(data[pos : pos + 8])
        rows = list(data[pos + 8 : pos + DETAIL])
        need(
            len(rows) == 640
            and all(v == -1 for k in (0, 320) for v in rows[k + n : k + 320]),
            "unclean padding",
        )
        pair.append([*head, sha(encode([rows[:n], rows[320 : 320 + n]]))])
    return pair


def probe(lib, n, groups, arm):
    buf = (C.c_int64 * (26 + 2 * DETAIL))()
    start = time.process_time_ns()
    wall = CLOCK()
    code = lib.im_eq_probe(0, arm, groups, buf)
    end = CLOCK()
    stop = time.process_time_ns()
    thread = [list(buf[j : j + 13]) for j in (0, 13)]
    need(
        code == n and all(row[10:] == [n * 4096, 0, 0] for row in thread),
        "numerical disagreement",
    )
    return [[wall, end, start, stop, *thread], details(buf[26:], n)]


def inspect(lib, n):
    x, y, out = (C.c_void_p() for _ in range(3))
    need(
        lib.im_dense_view(0, C.byref(x), C.byref(y), C.byref(out)) == n
        and x.value
        and y.value
        and out.value,
        "capture lost",
    )
    data = C.string_at(y, n * 2176)
    cells = [data[i * 2176 : (i + 1) * 2176] for i in range(n)]
    fingerprint = dense.snapshot(lib, 0, n)
    node = survey.observe(lib, 0, n, fingerprint)
    # Bucket identities are local equivalence labels. No activation bytes leave the worker.
    return {
        "witness": fingerprint,
        "rows": node,
        "buckets": survey.classes([cell[2] for cell in cells]),
        "wrap": any(
            128 in row[j + 2 : j + 34] for row in cells for j in range(0, 2176, 34)
        ),
    }


def order(case, repeat):
    start = (case + repeat * 3) % 8
    for pos in range(8):
        step = (pos + 1) // 2 if pos % 2 else -(pos // 2)
        arm = 1 + (start + step) % 8
        yield from (0, arm, 0, arm, 0, 0)


def replay(lib, n, groups, arms):
    mark = inspect(lib, n)
    samples = [probe(lib, n, groups, arm) for arm in arms]
    need(mark == inspect(lib, n), "changed projection")
    return {"identity": mark, "samples": samples}


def synthetic(lib):
    result = []
    for kind, n, groups in SYNTH:
        need(lib.im_eq_synth(kind, n, groups) == int(kind != 4), "fixture byte range")
        result.append(replay(lib, n, groups, range(17)))
    return result


def run(binary, partition, index):
    phase, stage = partition.split("_")
    fold = int(phase)
    need(
        fold in (0, 1)
        and stage in ("stock", "checked", "exact", "timed")
        and 0 <= index < len(PARTS) * (3 if stage == "timed" else 1),
        "unknown group",
    )
    cycle, chunk = divmod(index, len(PARTS))
    model, identity = base.setup(binary)
    lib = None if stage == "stock" else library(stage)
    stress = synthetic(lib) if stage in ("checked", "exact") and index == 0 else []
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
        for i in PARTS[chunk]:
            ids = inputs(tok, fold, i)
            n = sum(map(len, ids))
            if lib is None:
                wave = dense.serving.exercise(e, ids, None, False)
                capture = []
                trial = None
            else:
                wave, capture = dense.capture(e, lib, ids, -1)
                sequence = order(i, cycle) if stage == "timed" else range(17)
                trial = replay(lib, n, len(ids), sequence)
            panels.append(
                {
                    "case": i,
                    "inputs": base.prior.panel.receipt(ids),
                    "live": wave,
                    "operations": capture,
                    "probe": trial,
                }
            )
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    need(os.sched_getaffinity(0) == {0, 1}, "changed affinity")
    return {
        "identity": identity,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "stage": partition,
        "index": index,
        "panels": panels,
        "synthetic": stress,
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))).decode())
