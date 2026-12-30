"""Isolated CPU measurements. Intern full row hashes for compact replay."""

import os
import sys
import zlib
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_segment_panel as panel
from . import dream_segment_trace as trace
from . import dream_sequence_worker as previous
from .dream_match import need

t = previous.t
INPUTS = "8fa46c9d06cbf6e9b68bf2a18eaebf00234fb0cd4c393b4ade23c54ad41236dc"


def evaluate(engine, tap, key, prompt):
    i, cut, mask, rep = key
    slot = int(rep == 1)
    engine._clear()
    x, y = prompt

    def observe(batch):
        ids = engine._decode(batch)
        logits = previous.fingerprint(engine, len(batch) - 1)
        need(
            len(ids) == 1 and logits[1] == sha(encode(int(ids[0]))), "output ownership"
        )
        return logits

    calls = []
    for start, n in panel.spans(i, cut):
        if tap:
            tap.start(start, n, slot, mask)
        value = observe(
            [(x[j], j, slot, j + 1 == start + n) for j in range(start, start + n)]
        )
        calls.append(
            {
                "span": [start, n],
                "output": value,
                **({"trace": tap.finish()} if tap else {}),
            }
        )
    decode = [observe([(y[j], len(x) + j, slot, True)]) for j in (0, 1)]
    return {"key": list(key), "slot": slot, "calls": calls, "decode": decode}


def run(model, probe):
    need(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and not any(k.startswith("GGML_CPU_TILED_") for k in os.environ),
        "CPU environment",
    )
    t.data.validate(model)
    lib = t.gg.bindings()
    verifier = trace.loaded if probe else t.loaded
    verifier(lib)
    with closing(t.GgufTokenizer(str(model))) as tok:
        prompts = panel.inputs(tok)
    need(
        sha(encode(panel.prev.prev.receipt(prompts)) + b"\n") == INPUTS,
        "input mismatch",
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
            evaluate(engine, tap, key, prompts[key[0],]) for key in panel.jobs(probe)
        ]
        verifier(lib)
    verifier(lib)
    if tap:
        return zlib.compress(encode({"rows": rows, "pool": list(tap.pool)}), 6)
    return encode(rows) + b"\n"


if __name__ == "__main__":
    need(len(sys.argv) == 3 and sys.argv[2] in ("reader", "stock"), "worker mode")
    sys.stdout.buffer.write(run(Path(sys.argv[1]), sys.argv[2] == "reader"))
