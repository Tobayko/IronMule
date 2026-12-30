"""Exercise the selected Q8 program in the cold four-block GGML CPU engine."""

import ctypes as C
import os
import resource
import sys
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_dense_worker as dense
from .dream_match import need

base = dense.base
serving = dense.serving
ARM = 3
OFF = -2
SHADOW = 0
CAPTURE = -1
MIX = (26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55)
NOVEL = (63, 34, 41, 20, 39, 34, 74, 63, 29, 25, 74, 39, 44, 28, 47, 63)
CASES = (
    (55, 55),
    (26, 26),
    (55, 26),
    (19, 19),
    (43, 72),
    (149, 149),
    (55, 55),
    (61, 61),
    (55, 55, 26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    MIX,
    (26, 55),
    (75, 75),
    (34, 34),
    (55, 55),
    NOVEL,
)
PARTS = ((0, 1, 2, 3, 4), (5, 6, 7), (8, 9), (10,), (11, 12, 13, 14), (15,))
ROUNDS = 3


def prompts(tok, i):
    sizes = CASES[i]
    seed = 34501 + 2 * i
    if i in (0, 1, 2, 5, 8, 9, 10, 11):
        return serving.previous.prompts(tok, seed, sizes)
    texts = []
    for j in range(len(sizes)):
        if i % 2:
            text = " ".join(
                f"Depot {seed}/{j} weighs batch {z} at {(seed + 5 * j + 7 * z) % 93} kg. Inspect the next parcel."
                for z in range(12)
            )
        else:
            text = " ".join(
                f"{seed}/{j} Abschnitt {z} enthält {(j * 7 + z * 13) % 127} Messungen im Winter und eine Kontrollmessung."
                for z in range(12)
            )
        texts.append(tok.encode(text, add_special_tokens=False)[: sizes[j]])
    need(
        tuple(map(len, texts)) == sizes and len(set(map(tuple, texts))) == len(sizes),
        "invalid held-out input",
    )
    return texts


def sequence(stage, i, cycle):
    if stage != "timed":
        return {
            "stock": [OFF],
            "parent": [OFF],
            "checked": [CAPTURE, ARM],
            "exact": [CAPTURE, OFF, SHADOW, ARM],
        }[stage]
    order = (OFF, SHADOW) if (cycle + i) % 2 == 0 else (SHADOW, OFF)
    return [v for a in order for v in (a, ARM, a, ARM, a, a)]


def wave(e, lib, ids, mode):
    if mode == OFF:
        return {"arm": mode, "wave": serving.exercise(e, ids, lib, False), "dense": []}
    original = e._decode_batch
    records = []

    def invoke(batch, outputs, **options):
        if batch.pos[0]:
            return original(batch, outputs, **options)
        rows = int(batch.n_tokens)
        need(
            2 <= rows <= 320 and lib.im_dense_open(mode, rows) == 1,
            "unplanned dispatch",
        )
        result = original(batch, outputs, **options)
        out = (C.c_int64 * 104)()
        need(lib.im_dense_close(out) == 4, "expected four dense operations")
        ledgers = [list(out[i : i + 13]) for i in range(0, 104, 13)]
        probes = []
        if mode == CAPTURE:
            for node in range(4):
                witness = dense.snapshot(lib, node, rows)
                checks = [dense.probe(lib, node, a, rows, 0) for a in (SHADOW, ARM)]
                need(dense.snapshot(lib, node, rows) == witness, "changed reference")
                probes.append({"witness": witness, "checks": checks})
        records.append({"rows": rows, "ledger": ledgers, "probes": probes})
        return result

    with patch.object(e, "_decode_batch", invoke):
        live = serving.exercise(e, ids, lib, False)
    need(len(records) == len(live["calls"]) - 1 and records, "incomplete wave")
    return {"arm": mode, "wave": live, "dense": records}


def run(binary, stage, index):
    need(
        stage in ("stock", "checked", "parent", "exact", "timed")
        and 0 <= index < len(PARTS) * (ROUNDS if stage == "timed" else 1),
        "unknown workload",
    )
    cycle, part = divmod(index, len(PARTS))
    model, identity = base.setup(binary)
    lib = None if stage == "stock" else dense.library(stage)
    if stage not in ("stock", "parent"):
        dense.guard(lib, dense.ARMS)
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
                        wave(e, lib, ids, k) for k in sequence(stage, i, cycle)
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
