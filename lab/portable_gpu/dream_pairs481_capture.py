"""Observe each actual prefill subgraph, including unequal sequence lengths.

No tuning, GPU action or sampling optimization. Instrumented and untouched
controls are separate processes. Raw captured tensors stay private.
"""

import ctypes as C
import os
import resource
import sys
from contextlib import closing, nullcontext
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_matrix413_capture as prior
from .dream_match import need

PLAN = "0f764e7f1a70691b151b5d693e200ffbc62679e0324039a8511796f04e758815"
PANEL = (
    (55, 55),
    (55, 55),
    (55, 55),
    (26, 26),
    (55, 26),
    (26, 55),
    (37, 94),
    (53, 53),
    (19, 91),
    (71, 33),
    (69, 69),
    (109, 109),
    (41, 73),
    (55,),
    (26,),
    (31,),
)
PAIRS = ((4, (1, 0)), (4, (0,)), (4, (1,)), (0, (1, 0)), (0, (0,)), (0, (1,)))
ORDERS = prior.ORDERS
t = prior.t


def prompt(idx, slot):
    digest = sha(encode([PLAN, idx, slot]))
    forms = (
        "An Station {a} blühten seit dem ersten Frost {b} gelbe Blumen.",
        "A school recorded {a} thin rings and {b} bright stripes in the stone.",
        "Les wagons {a} et {b} attendent devant le tunnel de la vallée.",
        "El documento {a} describe un desvío de {b} kilómetros en la ruta.",
    )
    return " ".join(
        forms[(idx + slot + i) % 4].format(
            a=int(digest[2 * i : 2 * i + 2], 16) + 1000,
            b=int(digest[32 + 2 * i : 34 + 2 * i], 16) + 10,
        )
        for i in range(12)
    )


def prompts(tok):
    ids = [
        [
            tok.encode(prompt(i, j), add_special_tokens=False)[:n]
            for j, n in enumerate(shape)
        ]
        for i, shape in enumerate(PANEL)
    ]
    need(
        [tuple(map(len, row)) for row in ids] == list(PANEL)
        and len({sha(encode(x)) for row in ids for x in row}) == sum(map(len, PANEL)),
        "duplicate or truncated input",
    )
    return ids + [[ids[i][j] for j in slots] for i, slots in PAIRS]


class Segments(prior.Probe):
    """Begin a segment only when its input tensor is observed."""

    def begin(self, n):
        need(not self.active and 2 <= n <= 256, "bad call")
        self.requested = n
        self.frames = []
        self.pointers = {}
        self.error = None
        self.active = True

    def capture(self, ptr, ask, extra):
        if not self.active or self.error is not None:
            return False
        try:
            if not ask:
                key = self.names.get(self.lib.ggml_get_name(ptr))
                if key == (0, "attn_post_norm"):
                    need(
                        not self.frames
                        or all(set(r) == set(prior.earlier.STAGES) for r in self.rows),
                        "incomplete graph",
                    )
                    tensor = C.cast(ptr, t.Pointer).contents
                    self.n = self.m = int(tensor.ne[1])
                    need(
                        2 <= self.n <= self.requested and len(self.frames) < 2,
                        "invalid graph size",
                    )
                    self.rows = [{} for _ in range(prior.earlier.LAYERS)]
                    self.frames.append((self.n, self.rows))
                    self.pointers = {}
                if key is not None:
                    need(self.frames, "missing graph start")
            return super().capture(ptr, ask, extra)
        except BaseException as exc:  # noqa: BLE001 - never unwind through a native frame
            self.error = exc
            return False

    def snapshot(self, file):
        self.active = False
        if self.error is not None:
            raise self.error
        need(sum(n for n, _ in self.frames) == self.requested, "incomplete prefill")
        results = []
        for n, rows in self.frames:
            self.n = self.m = n
            self.rows = rows
            results.append({"columns": n, "layers": super().snapshot(file)})
        return results


def collect(order):
    need(
        type(order) is int
        and 0 <= order < len(ORDERS)
        and os.sched_getaffinity(0) == {0, 1}
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and not any(k.startswith("GGML_CPU_TILED_") for k in os.environ),
        "CPU-only execution",
    )
    model = Path("/model")
    t.data.validate(model)
    lib = t.gg.bindings()
    t.loaded(lib)
    with closing(t.GgufTokenizer(str(model))) as tok:
        records = prompts(tok)
    observe = ORDERS[order] == "B"
    tap = Segments(lib) if observe else None
    target = Path("/out/private.bin")
    with (
        closing(t.context(model, tap)) as engine,
        target.open("xb") if observe else nullcontext() as stream,
    ):
        t.loaded(lib)
        need(
            engine.settings["flash_attn"]
            and not engine.settings["kv_unified"]
            and not engine.prefix_reuse
            and engine.n_vocab == 248320
            and not engine.gpu_layers
            and engine.recurrent
            and lib.llama_model_n_layer(engine.model) == 4,
            "CPU excerpt",
        )
        outputs = [prior.measure(engine, tap, ids, stream) for ids in records]
        if stream is not None:
            stream.flush()
            os.fsync(stream.fileno())
        t.loaded(lib)
    need(os.sched_getaffinity(0) == {0, 1}, "changed affinity")
    return {
        "index": order,
        "role": ORDERS[order],
        "plan": PLAN,
        "model": t.data.EXCERPT,
        "records": outputs,
        "private_sha": sha(target.read_bytes()) if observe else None,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    need(len(sys.argv) == 2 and sys.argv[1] in list("012345"), "position")
    sys.stdout.buffer.write(encode(collect(int(sys.argv[1]))) + b"\n")
