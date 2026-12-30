"""Run a single-use forward test on widths absent from calibration."""

import os
import resource
import sys
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_dense_williams as design
from .dream_match import need

dense = design.old
base = design.base
WIDTHS = (28, 34, 42, 49, 58, 66, 84, 96, 116, 138, 180, 236)
# Keep each calibration family out, spread the large cases across processes.
CHUNKS = ((0, 4, 11), (1, 5, 10), (2, 6, 9), (3, 7, 8))


def sizes(i):
    n = WIDTHS[i]
    return (n,) if n % 2 else (n // 2, n // 2)


def text(i, j):
    seed = 34801 + 2 * i
    if i % 3 == 0:
        return " ".join(
            f"Dossier {seed}/{j} contient {17 * k + 4} échantillons, en attente de vérification."
            for k in range(12)
        )
    if i % 3 == 1:
        return " ".join(
            f"列車 {seed}/{j} の観測データには {k * 3 + 9} 件の記録があります。"
            for k in range(12)
        )
    return "\n".join(
        f"sample_{seed}_{j}[{k}] = max(previous[{k}], {31 * k % 47})" for k in range(16)
    )


def run(binary, stage, index):
    need(
        stage in ("stock", "checked", "parent", "exact", "timed")
        and 0 <= index < len(CHUNKS),
        "unexpected trial",
    )
    design.guard()
    model, identity = base.setup(binary)
    lib = None if stage == "stock" else dense.library(stage)
    tracing = stage not in ("stock", "parent")
    if tracing:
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
        for i in CHUNKS[index]:
            shape = sizes(i)
            ids = [
                tok.encode(text(i, j), add_special_tokens=False)[:n]
                for j, n in enumerate(shape)
            ]
            need(
                tuple(map(len, ids)) == shape
                and len(set(map(tuple, ids))) == len(shape),
                "bad held-out data",
            )
            samples = []
            if tracing:
                wave, records = dense.capture(e, lib, ids, -1)
                n = WIDTHS[i]
                for node in range(4):
                    witness = dense.snapshot(lib, node, n)
                    checks = [
                        dense.probe(lib, node, k, n, 0)
                        for k in design.schedule(stage, i % 6, node, dense.ARMS)
                    ]
                    need(dense.snapshot(lib, node, n) == witness, "changed reference")
                    samples.append({"witness": witness, "records": checks})
            else:
                wave = dense.serving.exercise(e, ids, lib, False)
                records = []
            panels.append(
                {
                    "case": i,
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
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))).decode())
