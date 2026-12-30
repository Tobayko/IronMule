"""Cold, prepared-ID waves for a CPU-only negative control.

The three positions use the identical engine. There is no candidate
argument. The unmodified build provides independent accuracy receipts.
"""

import os
import resource
import sys
import time
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_offset_trace as trace
from .dream_match import need

base = trace.base
clock = time.monotonic_ns
MIX = (31, 55, 26, 30, 55, 31, 27, 30, 31, 55, 26, 35, 30, 55, 31, 55)
HIDDEN = (31, 19, 59, 46, 57, 38, 33, 38, 31, 22, 59, 46, 24, 52, 21, 59)
FOUR = (73, 41, 73, 28)
# A family reuses the prompts across arrivals, including the reversed pair.
CASES = (
    ((55, 55), 2, 0, 0),
    ((55, 26), 2, 0, 1),
    ((26, 55), 2, 0, 1),
    ((149, 149), 2, 0, 2),
    ((26, 26), 2, 0, 3),
    ((55, 26, 55, 26), 4, 0, 4),
    ((55, 26, 31, 55, 35, 26, 31, 55), 8, 0, 5),
    (MIX, 16, 0, 6),
    (MIX, 7, 30, 6),
    (MIX, 10, 47, 6),
    (MIX, 2, 76, 6),
    (HIDDEN, 16, 0, 7),
    (HIDDEN, 5, 53, 7),
    (HIDDEN, 9, 91, 7),
    (FOUR, 4, 0, 8),
    (FOUR, 2, 61, 8),
    ((43, 88), 2, 0, 9),
    ((88, 43), 2, 0, 9),
    ((55, 55), 2, 0, 10),
    ((68, 68, 29, 53, 79, 79, 53, 24), 8, 0, 11),
)
PARTS = (
    (0, 1, 2, 3, 4),
    (5, 6),
    (7,),
    (8,),
    (9,),
    (10,),
    (11,),
    (12,),
    (13,),
    (14, 15, 16, 17, 18),
    (19,),
)
STOCK = "639ca2fdabdfa57088a4bd0f3cd23f1ad1e2be864142ae53c979b7b4a2bda72a"
M = "7dd77efa3ee94fe9895f3cd7a91c77a5b04ee8145bc41e4d60f49b880e3fbda6"


def prompt(family, item):
    code = 397000 + 16 * family + item
    if family < 7:
        return " ".join(
            f"Train {code} at stop {x} moved {x * 3 + 9} parcels to a second vehicle near the railway station."
            for x in range(21)
        )
    if family in (7, 9):
        return " ".join(
            f"Pedido {code} del equipo {x}, la central espera una respuesta en {5 * x + 11} segundos."
            for x in range(21)
        )
    return " ".join(
        f"Badanie {code} w dziale {x} obejmuje pomiary temperatury po {9 * x + 2} minutach."
        for x in range(21)
    )


def prompts(tok, i):
    sizes, _, _, family = CASES[i]
    which = [1, 0] if i in (2, 17) else range(len(sizes))
    texts = [prompt(family, j) for j in which]
    started = clock()
    ids = [
        tok.encode(text, add_special_tokens=False)[:n]
        for text, n in zip(texts, sizes, strict=True)
    ]
    stop = clock()
    need(
        tuple(map(len, ids)) == sizes and len(set(map(tuple, ids))) == len(ids),
        "prompt lengths",
    )
    return ids, [started, stop], sha(encode(texts))


def run(binary, stage, index):
    need(
        stage in ("stock", "parent", "timed")
        and 0 <= index < len(PARTS)
        and binary == (STOCK if stage == "stock" else M),
        "unregistered service",
    )
    model, identity = base.setup(binary)
    lib = trace.old.library("stock" if stage == "stock" else "parent")
    groups = []
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        need(
            e.n_vocab == 248320
            and not e._moe_ordered
            and not e._moe_join
            and not e._moe_short
            and not e._moe_lead
            and not e._moe_bins
            and not e._moe_handoff
            and e.settings["flash_attn"]
            and e.recurrent
            and not e.prefix_reuse
            and not e.pack
            and e._argmax_only is None
            and not e.gpu_layers
            and e.pilot is None,
            "engine",
        )
        e.prefill_batch = True
        for i in PARTS[index]:
            sizes, initial, ms, family = CASES[i]
            enter = clock()
            ids, tokenization, texts = prompts(tok, i)
            ready = clock()
            records = [
                trace.exercise(e, ids, lib, initial, ms * 10**6)
                for _ in range(6 if stage == "timed" else 1)
            ]
            groups.append(
                {
                    "case": i,
                    "family": family,
                    "sizes": list(sizes),
                    "initial": initial,
                    "lag": ms * 10**6,
                    "inputs": base.prior.panel.receipt(ids),
                    "text_digest": texts,
                    "tokenization": tokenization,
                    "preparation": [enter, ready],
                    "records": records,
                }
            )
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    need(os.sched_getaffinity(0) == {0, 1}, "changed affinity")
    return {
        "stage": stage,
        "index": index,
        "identity": identity,
        "groups": groups,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    sys.stdout.buffer.write(
        encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))) + b"\n"
    )
