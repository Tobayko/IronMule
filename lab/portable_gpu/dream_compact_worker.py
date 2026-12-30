"""Run an isolated, precommitted CPU screen. No decision or verifier imports."""

import ctypes as C
import os
import resource
import sys
import time
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_slab_worker as previous
from .dream_match import need

cold = previous.cold
base = previous.base
WIDTHS = (33, 48, 61, 86, 108, 129, 193, 259, 26, 55, 72, 93, 110, 151, 223, 301)
CHUNKS = previous.CHUNKS
LAYERS = previous.LAYERS
schedule = previous.schedule
STRESS = (
    (2, 0),
    (4, 0),
    (6, 0),
    (7, 0),
    (9, 0),
    (11, 0),
    (13, 0),
    (17, 1),
    (29, 0),
    (55, 0),
    (319, 0),
    (320, 0),
    (8, 0),
    (10, 0),
    (12, 0),
    (14, 0),
    (16, 0),
    (320, 1),
)


def prompts(tok, i):
    width = WIDTHS[i]
    sizes = [width] if width % 2 or width == 26 else [width // 2] * 2
    inputs = []
    for j, n in enumerate(sizes):
        code = 45400 + 2 * i + j
        if i < 8:
            text = " ".join(
                f"Route {code} carried {23 * t + 5} passengers on day {t}. Which stops need a second bus?"
                for t in range(32)
            )
        elif i % 2:
            text = " ".join(
                f"Bucht {code} enthält im Monat {t} rund {8 * t + 1} Arten von Schnecken und {t + 2} Fischarten."
                for t in range(32)
            )
        else:
            text = " ".join(
                f"Amostra {code} da região {t} tem {5 * t + 8} sementes. Indique a mediana das medidas."
                for t in range(32)
            )
        inputs.append(tok.encode(text, add_special_tokens=False)[:n])
    need(
        list(map(len, inputs)) == sizes and len(set(map(tuple, inputs))) == len(sizes),
        "bad input",
    )
    return sizes, inputs


class _Symbols:
    """Resolve the same bounded probe ABI against only the new library symbols."""

    def __init__(self, lib):
        self._lib = lib

    def __getattr__(self, key):
        need(key.startswith(("im_slab0_", "im_slab1_")), "unrecognized symbol")
        return getattr(self._lib, "im_bank" + key[7:])


class Projection(previous.Projection):
    def __init__(self, library, kind):
        super().__init__(_Symbols(library), kind)

    def attempt(self, layer, n, arm, *, wrap=0):
        out = (C.c_int64 * 38)()
        a = time.process_time_ns()
        start = previous.clock()
        rc = self.probe(layer, arm, out)
        end = previous.clock()
        b = time.process_time_ns()
        records = [list(out[:19]), list(out[19:])]
        need(
            rc == n
            and all(
                w[6] == arm
                and w[9] == int(bool(arm) and wrap)
                and w[10:13] == [n * self.outputs // 2, 0, 0]
                for w in records
            ),
            "inaccurate or incomplete operation",
        )
        return [start, end, a, b, *records]

    def stop(self):
        out = (C.c_int64 * (2 * 19 * self.count))()
        need(self.close(out) == self.count, "incomplete graph")
        return [list(out[i : i + 19]) for i in range(0, len(out), 19)]

    def stress(self):
        results = []
        for n, wrap in STRESS:
            need(self.synthetic(n, wrap) == 1 - wrap, "unsafe signed-byte case")
            outcome = self.measure(0, n, range(9), wrap=wrap)
            results.append({"width": n, "wrap": wrap, **outcome})
        return results


def run(binary, stage, index):
    need(
        stage in ("stock", "checked", "parent", "exact", "timed")
        and 0 <= index < len(CHUNKS),
        "unknown stage",
    )
    model, identity = base.setup(binary)
    lib = None if stage == "stock" else cold.library("parent")
    traced = stage not in ("stock", "parent")
    operators = [Projection(lib, i) for i in range(2)] if traced else []
    stress = (
        [p.stress() for p in operators]
        if stage in ("exact", "checked") and index == 0
        else []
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
        for case in CHUNKS[index]:
            sizes, ids = prompts(tok, case)
            if traced:
                wave, records = previous.capture(e, lib, operators, ids, [-1, -1])
                samples = [
                    [
                        op.measure(j, sum(sizes), previous.schedule(stage, case, i, j))
                        for j in range(op.count)
                    ]
                    for i, op in enumerate(operators)
                ]
            else:
                wave = cold.serving.exercise(e, ids, lib, False)
                records, samples = [], []
            panels.append(
                {
                    "case": case,
                    "sizes": sizes,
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
