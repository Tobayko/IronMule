"""Cold 35B excerpt, one complete output projection per fresh panel."""

import ctypes as C
import os
import resource
import sys
from hashlib import sha256
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_census336_worker as serve
from .dream_match import need

base = serve.base
# Each 8-row cell is a complete first-order carryover design. Column one
# counts live output locations, column two is the shortest prompt width.
CASES = (
    (2, 55),
    (1, 26),
    (3, 31),
    (2, 26),
    (4, 30),
    (7, 32),
    (2, 149),
    (2, 39),
    (16, 26),
    (9, 33),
    (12, 25),
    (8, 31),
    (16, 28),
    (14, 27),
    (10, 32),
    (8, 38),
    (1, 55),
    (6, 34),
    (2, 55),
    (5, 30),
    (2, 41),
    (7, 24),
    (3, 43),
    (2, 63),
    (11, 29),
    (15, 26),
    (13, 28),
    (9, 27),
    (8, 40),
    (11, 32),
    (16, 31),
    (15, 33),
)
PARTS = tuple((s + i, s + 8 + ((i * 3 + 1) % 8)) for s in (0, 16) for i in range(8))


def sizes(i):
    n, m = CASES[i]
    if n <= 2:
        return (m,) * n
    return tuple(m + (7 * j + 3 * i + j * j) % 11 for j in range(n))


def prompts(tok, i):
    data = []
    for j, length in enumerate(sizes(i)):
        key = 368000 + 16 * i + j
        if i < 16:
            msg = " ".join(
                f"Station {key}, le capteur {u} relève {u * 3 + 2} variations de courant dans la galerie de service."
                for u in range(18)
            )
        elif i % 2:
            msg = " ".join(
                f"Anlage {key}, in Feld {u} wurden {u * 5 + 19} neue Proben für die Kontrollgruppe gezählt."
                for u in range(18)
            )
        else:
            msg = " ".join(
                f"Train {key}, coach {u}, five new passengers with {u + 4} bags are preparing for the next stop."
                for u in range(18)
            )
        data.append(tok.encode(msg, add_special_tokens=False)[:length])
    need(
        tuple(map(len, data)) == sizes(i) and len(set(map(tuple, data))) == len(data),
        "truncated or reused",
    )
    return data


def order(stage, i):
    if stage in ("stock", "parent"):
        return []
    n, _ = CASES[i]
    references = [0, -1] if 2 <= n < 8 else [0]
    if stage in ("checked", "exact"):
        return [*references, *range(1, 9)]
    need(stage == "timed", "unknown mode")
    runs = []
    for pos, step in enumerate((0, 1, -1, 2, -2, 3, -3, 4)):
        arm = (i + step) % 8 + 1
        for ref in references[::-1] if (i + pos) % 2 else references:
            runs.extend((ref, arm, ref, arm, ref, ref))
    return runs


def controller(stage):
    lib = serve.library("stock" if stage == "stock" else "parent")
    if stage not in ("stock", "parent"):
        lib.imv_open.argtypes = [C.c_int, C.c_int, C.POINTER(C.c_int)]
        lib.imv_open.restype = C.c_int
        lib.imv_close.argtypes = [C.POINTER(C.c_int64), C.POINTER(C.c_void_p)]
        lib.imv_close.restype = C.c_int
        null = (C.c_int * 2)(0, 1)
        need(
            lib.imv_close(None, None) == -1
            and lib.imv_open(2, 2, None) == 0
            and all(
                lib.imv_open(n, m, null) == 0
                for n, m in ((0, 2), (17, 2), (1, 97), (1, 1))
            )
            and all(
                lib.imv_open(n, 2, (C.c_int * 2)(a, b)) == 0
                for n, a, b in (
                    (1, -1, 1),
                    (8, -1, 1),
                    (3, -2, 1),
                    (2, 1, 9),
                    (3, 0, -1),
                )
            ),
            "invalid projection entry",
        )
    return lib


def digest(ptr, length):
    need(type(ptr) is int and ptr > 0, "invalid pointer")
    return sha256((C.c_uint8 * length).from_address(ptr)).hexdigest()


def receipt(e, lib, arms, cols):
    n = len(cols)
    buf = (C.c_int64 * (2 * 96 * 24))()
    ptrs = (C.c_void_p * 5)()
    need(
        lib.imv_close(buf, ptrs) == len(arms)
        and lib.imv_close(buf, ptrs) == -1
        and all(ptrs)
        and len(set(ptrs)) == 5,
        "wrong measurement count",
    )
    rows = []
    for w in range(2):
        cut = 96 * w * 24
        records = [list(buf[cut + j * 24 : cut + (j + 1) * 24]) for j in range(96)]
        need(all(not any(r) for r in records[len(arms) :]), "surplus record")
        rows.append(records[: len(arms)])
    result = sha256()
    for col in cols:
        data = e.L.llama_get_logits_ith(e.ctx, col)
        need(bool(data), "missing copied logit")
        result.update(C.string_at(data, 248320 * 4))
    ids = [
        digest(ptr, size)
        for ptr, size in zip(
            ptrs,
            (
                248320 * 8 * 210,
                n * 2048 * 4,
                n * 8 * 292,
                n * 248320 * 4,
                n * 248320 * 4,
            ),
            strict=True,
        )
    ]
    need(ids[3] == ids[4] == result.hexdigest(), "different visible logit")
    return {"ledgers": rows, "hashes": ids, "delivery": result.hexdigest()}


def capture(e, lib, stage, i, ids):
    n = CASES[i][0]
    arms = order(stage, i)
    if not arms:
        return serve.exercise(e, ids, lib, False), []
    original = e._decode_batch
    records = []

    def invoke(batch, outputs, **options):
        prefill = batch.pos[0] == 0
        if prefill != (n <= 2):
            return original(batch, outputs, **options)
        columns = list(outputs)
        orderbuf = (C.c_int * len(arms))(*arms)
        need(
            not records
            and len(columns) == n
            and lib.imv_open(n, len(arms), orderbuf) == 1
            and lib.imv_open(n, len(arms), orderbuf) == 0,
            "wrong call boundary",
        )
        result = original(batch, outputs, **options)
        records.append(receipt(e, lib, arms, columns))
        return result

    with patch.object(e, "_decode_batch", invoke):
        wave = serve.exercise(e, ids, lib, False)
    need(len(records) == 1, "no live projection")
    return wave, records


def run(binary, stage, index):
    need(
        stage in ("stock", "parent", "checked", "exact", "timed")
        and 0 <= index < len(PARTS),
        "unknown panel",
    )
    model, identity = base.setup(binary)
    lib = controller(stage)
    result = []
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        need(
            e.n_vocab == 248320
            and not e.prefix_reuse
            and e.settings["flash_attn"]
            and e.recurrent
            and e._argmax_only is None
            and not e._moe_ordered,
            "changed engine",
        )
        e.prefill_batch = True
        for i in PARTS[index]:
            ids = prompts(tok, i)
            wave, records = capture(e, lib, stage, i, ids)
            result.append(
                {
                    "case": i,
                    "inputs": base.prior.panel.receipt(ids),
                    "live": wave,
                    "probes": records,
                }
            )
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    need(os.sched_getaffinity(0) == {0, 1}, "changed affinity")
    return {
        "stage": stage,
        "index": index,
        "identity": identity,
        "panels": result,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))).decode())
