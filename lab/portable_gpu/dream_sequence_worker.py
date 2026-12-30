"""CPU diagnosis with fixed inputs and exact checks at both prompt and decode."""

import os
import sys
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_prefill_worker as prior
from . import dream_sequence_panel as panel
from . import dream_sequence_trace as trace
from .dream_match import need

t = trace.t
INPUTS = "52bd76d31c0c8c43fe86520521e27113f8ed0e5baa63080f58b5f0bd84eade23"


def fingerprint(e, i):
    v = prior.output(e, i)
    return [sha(v.tobytes()), sha(encode(int(v.argmax())))]


def evaluate(engine, tap, key, prompts):
    mode, _, _, arm, rep = key
    swap = rep == 1
    engine._clear()
    streams = [
        {"prefill": [], "decode": [], **({"trace": []} if tap else {})}
        for _ in range(2)
    ]
    for group in panel.schedule(mode, arm, swap):
        if tap:
            tap.start(group, panel.ARMS.index(arm) if len(group) == 2 else 0)
        batch = [
            (prompts[logical][0][i], i, slot, i == start + n - 1)
            for logical, slot, start, n in group
            for i in range(start, start + n)
        ]
        need(len(engine._decode(batch)) == len(group), "prompt outputs")
        traces = tap.finish() if tap else None
        index = -1
        for offset, (logical, _, _, n) in enumerate(group):
            index += n
            streams[logical]["prefill"].append(fingerprint(engine, index))
            if tap:
                streams[logical]["trace"].append(traces[offset])
    for step in (0, 1):
        batch = [
            (prompts[s ^ swap][1][step], len(prompts[s ^ swap][0]) + step, s, True)
            for s in (0, 1)
        ]
        need(len(engine._decode(batch)) == 2, "paired decode")
        for slot in (0, 1):
            streams[slot ^ swap]["decode"].append(fingerprint(engine, slot))
    return {"key": list(key), "streams": streams}


def run(model, probe):
    need(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and not any(k.startswith("GGML_CPU_TILED_") for k in os.environ),
        "nonprivate CPU environment",
    )
    t.data.validate(model)
    lib = t.gg.bindings()
    verifier = trace.loaded if probe else t.loaded
    verifier(lib)
    with closing(t.GgufTokenizer(str(model))) as tok:
        prompts = panel.inputs(tok)
    need(sha(encode(panel.receipt(prompts)) + b"\n") == INPUTS, "new input mismatch")
    tap = trace.Reader(lib) if probe else None
    with closing(t.context(model, tap)) as engine:
        verifier(lib)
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
        rows = [
            evaluate(engine, tap, key, panel.paired(prompts, *key[:3]))
            for key in panel.jobs(probe)
        ]
        verifier(lib)
    verifier(lib)
    return rows


if __name__ == "__main__":
    need(len(sys.argv) == 3 and sys.argv[2] in ("reader", "stock"), "worker mode")
    print(encode(run(Path(sys.argv[1]), sys.argv[2] == "reader")).decode())
