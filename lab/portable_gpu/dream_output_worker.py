"""Probe one fixed fresh panel per isolated process, emitting only reduced evidence."""

import os
import sys
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_output_panel as panel
from . import dream_output_trace as trace
from . import dream_sequence_worker as previous
from .dream_match import need

INPUTS = "c52412fc39e33fb494f49bce9bec6e302d03eb2de787bebb5bc9b9cfddde3436"
t = previous.t


def evaluate(engine, tap, key, prompts):
    mode, _, _, arm, rep = key
    swap = rep == 1
    engine._clear()
    streams = [{"calls": [], "decode": []} for _ in range(2)]
    for group, policy, positions in panel.schedule(mode, arm, swap):
        if tap:
            tap.start(group, policy, positions)
        batch = [
            (prompts[s][0][i], i, slot)
            for s, slot, start, n in group
            for i in range(start, start + n)
        ]
        ids = engine._decode([(*r, i in positions) for i, r in enumerate(batch)])
        need(len(ids) == len(positions), "bad output count")
        logits = [previous.fingerprint(engine, i) for i in positions]
        need(
            [v[1] for v in logits] == [sha(encode(int(x))) for x in ids],
            "wrong selected rows",
        )
        if tap:
            traces, observed = tap.finish()
            need(observed == logits, "output mismatch")
        for j, (s, slot, start, n) in enumerate(group):
            end = (j + 1) * n - 1
            call = {
                "slot": slot,
                "span": [start, n],
                "selected": positions,
                "output": logits[positions.index(end)] if end in positions else None,
                "spare": logits[0] if end - 1 in positions else None,
            }
            if tap:
                call["trace"] = traces[j]
            streams[s]["calls"].append(call)
    for step in (0, 1):
        batch = [
            (prompts[s ^ swap][1][step], len(prompts[s ^ swap][0]) + step, s, True)
            for s in (0, 1)
        ]
        need(len(engine._decode(batch)) == 2, "paired continuation")
        for slot in (0, 1):
            streams[slot ^ swap]["decode"].append(previous.fingerprint(engine, slot))
    return {"key": list(key), "streams": streams}


def run(model, probe):
    need(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and not any(k.startswith("GGML_CPU_TILED_") for k in os.environ),
        "nonprivate CPU environment",
    )
    t.data.validate(model)
    lib = t.gg.bindings()
    verifier = trace.prior.loaded if probe else t.loaded
    verifier(lib)
    with closing(t.GgufTokenizer(str(model))) as tok:
        prompts = panel.inputs(tok)
    need(
        sha(encode(panel.prev.receipt(prompts)) + b"\n") == INPUTS, "new input mismatch"
    )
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
            evaluate(engine, tap, key, panel.prev.paired(prompts, *key[:3]))
            for key in panel.jobs(probe)
        ]
        verifier(lib)
    verifier(lib)
    return rows


if __name__ == "__main__":
    need(len(sys.argv) == 3 and sys.argv[2] in ("reader", "stock"), "worker mode")
    print(encode(run(Path(sys.argv[1]), sys.argv[2] == "reader")).decode())
