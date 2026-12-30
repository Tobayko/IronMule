"""Read disjoint 35B panel per isolated V102 process, emitting only reduced evidence."""

import os
import sys
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_regret102_panel as panel
from . import dream_router_trace as trace
from . import dream_router_worker as router
from .dream_match import need

INPUTS = "427640f5e06899da1f9085214a8e6df2f4ea67fab9dae1971962e923ec2cfbd8"
t = router.t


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
            router.evaluate(
                engine, tap, key, panel.router.prev.paired(prompts, *key[:3])
            )
            for key in panel.jobs(probe)
        ]
        verifier(lib)
    verifier(lib)
    return rows


if __name__ == "__main__":
    need(len(sys.argv) == 3 and sys.argv[2] in ("reader", "stock"), "worker mode")
    print(encode(run(Path(sys.argv[1]), sys.argv[2] == "reader")).decode())
