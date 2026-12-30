"""Execute a predeclared isolated CPU screen. No decision or training imports."""

import ctypes as C
import os
import resource
import sys
import time
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_dense_worker as cold
from .dream_match import need

base = cold.base
clock = time.monotonic_ns
WIDTHS = (29, 52, 55, 81, 110, 123, 166, 239, 31, 57, 79, 93, 107, 137, 202, 296)
CHUNKS = tuple((start + i, start + 7 - i) for start in (0, 8) for i in range(4))
LAYERS = ((128, 2048, 4), (64, 4096, 3))
STRESS = ((2, 0), (17, 1), (29, 0), (55, 0), (319, 0), (320, 0))
ARMS = 8


def prompts(tok, i):
    width = WIDTHS[i]
    sizes = [width] if width % 2 else [width // 2] * 2
    inputs = []
    for j, n in enumerate(sizes):
        code = 36000 + 2 * i + j
        if i < 8:
            text = " ".join(
                f"Task {code} at checkpoint {t} recorded {9 * t + 2} pending requests across four queues."
                for t in range(24)
            )
        elif i % 2:
            text = " ".join(
                f"Uzel {code} zpracoval {13 * t + 1} případů, zbylých {t} čeká na výsledek."
                for t in range(24)
            )
        else:
            text = " ".join(
                f"관측소 {code}의 자료에 따르면 표본 {4 * t + 3}개를 검사했고 {t}개는 분석 중입니다."
                for t in range(24)
            )
        inputs.append(tok.encode(text, add_special_tokens=False)[:n])
    need(
        list(map(len, inputs)) == sizes and len(set(map(tuple, inputs))) == len(sizes),
        "bad input",
    )
    return sizes, inputs


class Projection:
    def __init__(self, lib, index):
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
        dummy = (C.c_int64 * 120)()
        need(
            self.size() == ARMS
            and self.close(dummy) == -1
            and self.probe(0, 0, dummy) == -1
            and all(
                self.open(a, n) == 0
                for a, n in ((-2, 55), (ARMS + 1, 55), (1, 321), (1, 1))
            )
            and self.synthetic(321, 0) == -1
            and self.synthetic(2, 2) == -1,
            "unsafe projection",
        )

    def snapshot(self, layer, n):
        x, y, c = (C.c_void_p() for _ in range(3))
        need(
            self.view(layer, C.byref(x), C.byref(y), C.byref(c)) == n
            and x.value
            and y.value
            and c.value
            and len({x.value, y.value, c.value}) == 3,
            "missing operand",
        )
        return [
            sha(C.string_at(ptr, count))
            for ptr, count in (
                (x, self.outputs * self.depth * 34),
                (y, n * self.depth * 34),
                (c, n * self.outputs * 4),
            )
        ]

    def attempt(self, layer, n, arm, *, wrap=0):
        out = (C.c_int64 * 30)()
        a = time.process_time_ns()
        start = clock()
        rc = self.probe(layer, arm, out)
        end = clock()
        b = time.process_time_ns()
        records = [list(out[:15]), list(out[15:])]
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

    def measure(self, layer, n, arms, *, wrap=0):
        before = self.snapshot(layer, n)
        records = [self.attempt(layer, n, a, wrap=wrap) for a in arms]
        need(before == self.snapshot(layer, n), "mutation of frozen operands")
        return {"witness": before, "records": records}

    def stress(self):
        cases = []
        for n, wrap in STRESS:
            need(self.synthetic(n, wrap) == 1 - wrap, "unsafe signed-byte case")
            outcome = self.measure(0, n, range(ARMS + 1), wrap=wrap)
            cases.append({"width": n, "wrap": wrap, **outcome})
        return cases

    def stop(self):
        out = (C.c_int64 * (2 * 15 * self.count))()
        need(self.close(out) == self.count, "incomplete graph")
        return [list(out[i : i + 15]) for i in range(0, len(out), 15)]


def schedule(stage, case, unit, layer):
    if stage != "timed":
        return list(range(ARMS + 1))
    # One Williams square per layer and split, shuffled by a coprime stride.
    offset = (3 * (case % 8) + 2 * layer + unit) % 8
    first = [1 + (v + offset) % 8 for v in (0, 1, 7, 2, 6, 3, 5, 4)]
    return [arm for a in first for arm in (0, a, 0, a, 0, 0)]


def capture(e, lib, projections, ids, modes):
    original = e._decode_batch
    records = []

    def observe(batch, outputs, **options):
        if batch.pos[0]:
            return original(batch, outputs, **options)
        n = int(batch.n_tokens)
        need(n == sum(map(len, ids)) and not records, "split prefill")
        for op, mode in zip(projections, modes, strict=True):
            need(op.open(mode, n) == 1 and op.open(0, n) == 0, "reentrant capture")
        result = original(batch, outputs, **options)
        records.extend(op.stop() for op in projections)
        return result

    with patch.object(e, "_decode_batch", observe):
        wave = cold.serving.exercise(e, ids, lib, False)
    need(len(records) == 2 and len(wave["calls"]) == 2, "wrong prefill")
    return wave, records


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
                wave, records = capture(e, lib, operators, ids, [-1, -1])
                samples = [
                    [
                        op.measure(j, sum(sizes), schedule(stage, case, i, j))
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
