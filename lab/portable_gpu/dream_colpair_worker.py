"""Run an isolated, precommitted CPU screen. No decision or verifier imports."""

import os
import resource
import sys
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_slab_worker as previous
from .dream_match import need

cold = previous.cold
base = previous.base
WIDTHS = (26, 47, 63, 82, 106, 125, 179, 255, 27, 55, 72, 89, 110, 147, 211, 301)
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
)


def prompts(tok, i):
    width = WIDTHS[i]
    sizes = [width] if width % 2 or width == 26 else [width // 2] * 2
    inputs = []
    for j, n in enumerate(sizes):
        code = 37700 + 2 * i + j
        if i < 8:
            text = " ".join(
                f"Parcel {code} at stop {t} was counted twice by {7 * t + 3} volunteers. Report the total."
                for t in range(32)
            )
        elif i % 2:
            text = " ".join(
                f"Messplatz {code} erfasst für Abschnitt {t} insgesamt {9 * t + 2} blaue und {t + 3} grüne Teile."
                for t in range(32)
            )
        else:
            text = " ".join(
                f"調査番号{code}では、第{t}便で荷物を{17 * t + 5}個受け取り、倉庫に{t}個移した。"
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
        return getattr(self._lib, "im_cross" + key[7:])


class Projection(previous.Projection):
    def __init__(self, library, kind):
        super().__init__(_Symbols(library), kind)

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
