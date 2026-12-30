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
WIDTHS = (28, 51, 69, 83, 102, 131, 187, 269, 26, 55, 72, 97, 110, 157, 211, 301)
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
        code = 38700 + 2 * i + j
        if i < 8:
            text = " ".join(
                f"Manuscript {code} describes a train arriving on track {t} with {9 * t + 2} passengers. Count them."
                for t in range(32)
            )
        elif i % 2:
            text = " ".join(
                f"Le bulletin {code} annonce {9 * t + 4} places, dont {t + 3} sont déjà occupées. Combien restent libres ?"
                for t in range(32)
            )
        else:
            text = " ".join(
                f"記録{code}によると展示室{t}で{17 * t + 4}枚の写真と{t + 7}冊の本が見つかりました。"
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
        return getattr(self._lib, "im_rows" + key[7:])


class Projection(previous.Projection):
    def __init__(self, library, index):
        lib = _Symbols(library)
        self.depth, self.outputs, self.count = LAYERS[index]
        for name, args in {
            "size": [],
            "open": [C.c_int, C.c_int],
            "close": [cold.I64],
            "view": [C.c_int, cold.VP, cold.VP, cold.VP],
            "synthetic": [C.c_int, C.c_int],
            "probe": [C.c_int, C.c_int, cold.I64],
        }.items():
            f = getattr(lib, f"im_slab{index}_{name}")
            f.argtypes = args
            f.restype = C.c_int
            setattr(self, name, f)
        dummy = (C.c_int64 * 184)()
        need(
            self.size() == 8
            and self.close(dummy) == -1
            and self.probe(0, 0, dummy) == -1
            and all(
                self.open(a, n) == 0
                for a, n in ((-2, 55), (8 + 1, 55), (1, 321), (1, 1))
            )
            and self.synthetic(321, 0) == -1
            and self.synthetic(2, 2) == -1,
            "unsafe projection",
        )

    def attempt(self, layer, n, arm, *, wrap=0):
        out = (C.c_int64 * 46)()
        a = time.process_time_ns()
        start = time.monotonic_ns()
        rc = self.probe(layer, arm, out)
        end = time.monotonic_ns()
        b = time.process_time_ns()
        records = [list(out[:23]), list(out[23:])]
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
        out = (C.c_int64 * (2 * 23 * self.count))()
        need(self.close(out) == self.count, "incomplete graph")
        return [list(out[i : i + 23]) for i in range(0, len(out), 23)]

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
