"""Read private expert inputs on a reserved CPU workload after code freeze.

The controls do not install a callback. The two instrumented passes must
agree with them on every full output vector. Inputs never leave the worker
directory and may only support a numerical projection.
"""

import os
import resource
import sys
from contextlib import closing, nullcontext
from pathlib import Path

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_bank276_capture as earlier
from . import dream_partition_worker as execution
from .dream_match import need

PLAN = "5ead59e5f5074c6e7171fad1acca5a9a37244747c8d6bc697d0f9f43a4477a44"
ORDERS = ("A", "B", "AA", "B", "A", "AA")
PANEL = ((55, 2), (26, 2), (37, 2), (61, 2), (29, 2), (57, 2), (55, 1), (26, 1))
t = earlier.t


def prompt(idx, slot):
    key = sha(encode([PLAN, idx, slot]))
    forms = (
        "Auf der Strecke {a} zählt der Sensor {b} Fahrräder vor dem zweiten Regen.",
        "The probe sampled {a} quiet windows and {b} long transients near the coast.",
        "Las cajas {a} y {b} llegaron a dos almacenes antes de la revisión.",
        "En hiver, {a} relevés sur {b} ont dépassé la cote de la semaine passée.",
    )
    return " ".join(
        forms[(idx + slot + i) % 4].format(
            a=int(key[2 * i : 2 * i + 2], 16), b=int(key[32 + 2 * i : 34 + 2 * i], 16)
        )
        for i in range(10)
    )


class Probe(earlier.Boundary):
    def begin(self, n):
        need(n in {v * w for v, w in PANEL} and not self.active, "bad size")
        self.n = self.m = n
        self.rows = [{} for _ in range(earlier.LAYERS)]
        self.pointers = {}
        self.error = None
        self.active = True

    def snapshot(self, file):
        self.active = False
        if self.error is not None:
            raise self.error
        details = []
        for layer in self.rows:
            need(set(layer) == set(earlier.STAGES), "partial input")
            data = layer["attn_post_norm"].tobytes()
            routes = layer["topk"].astype("u1").tobytes()
            need(
                len(data) == 8192 * self.n
                and len(routes) == 8 * self.n
                and np.isfinite(layer["attn_post_norm"]).all(),
                "bad capture",
            )
            need(
                file.write(routes) == len(routes) and file.write(data) == len(data),
                "truncated capture",
            )
            details.append(
                {
                    "routes": sha(routes),
                    "values": sha(data),
                    "gate": sha(layer["gate"].tobytes()),
                    "up": sha(layer["up"].tobytes()),
                }
            )
        return details


def measure(engine, tap, ids, stream):
    engine._clear()
    if tap is not None:
        tap.begin(sum(map(len, ids)))
    rows = [
        (v, i, j, i == len(piece) - 1)
        for j, piece in enumerate(ids)
        for i, v in enumerate(piece)
    ]
    times, picks = execution.issue(engine, rows)
    frames = tap.snapshot(stream) if tap is not None else []
    outputs = [
        earlier.worker.previous.fingerprint(engine, i)
        for i, row in enumerate(rows)
        if row[-1]
    ]
    need(
        [v[1] for v in outputs] == [sha(encode(int(k))) for k in picks],
        "changed selection",
    )
    return {
        "inputs": [sha(encode(v)) for v in ids],
        "lengths": list(map(len, ids)),
        "calls": times,
        "output": outputs,
        "frames": frames,
    }


def collect(order):
    need(
        os.sched_getaffinity(0) == {0, 1}
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and not any(k.startswith("GGML_CPU_TILED_") for k in os.environ)
        and type(order) is int
        and 0 <= order < len(ORDERS),
        "isolation",
    )
    model = Path("/model")
    t.data.validate(model)
    lib = t.gg.bindings()
    t.loaded(lib)
    with closing(t.GgufTokenizer(str(model))) as tok:
        prompts = [
            [tok.encode(prompt(i, s), add_special_tokens=False)[:n] for s in range(w)]
            for i, (n, w) in enumerate(PANEL)
        ]
    need(
        all(
            len(ids) == n
            for row, (n, _) in zip(prompts, PANEL, strict=True)
            for ids in row
        ),
        "short prompt",
    )
    observe = ORDERS[order] == "B"
    tap = Probe(lib) if observe else None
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
        records = [measure(engine, tap, ids, stream) for ids in prompts]
        if stream is not None:
            stream.flush()
            os.fsync(stream.fileno())
        t.loaded(lib)
    need(os.sched_getaffinity(0) == {0, 1}, "affinity")
    return {
        "index": order,
        "role": ORDERS[order],
        "plan": PLAN,
        "model": t.data.EXCERPT,
        "records": records,
        "private_sha": sha(target.read_bytes()) if observe else None,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    need(len(sys.argv) == 2 and sys.argv[1] in list("012345"), "position")
    sys.stdout.buffer.write(encode(collect(int(sys.argv[1]))) + b"\n")
