"""Direct, serial GGML controls for the registered HTTP diagnostics."""

import argparse
import os
import sys
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_stream as p
from . import dream_wave_worker as prev

need = p.need


def scope():
    return p.scope("wave_worker", "stream_reference")


def environment(model):
    trace = p.ready.trace
    need(
        os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
        and not any(k.startswith("IRONMULE_MOE_") for k in os.environ),
        "CPU process",
    )
    for k, h in trace.build.LIBS.items():
        path = Path(os.environ["LLAMA_CPP_LIB_PATH"]) / ("lib" + k + ".so.1")
        need(sha(path.read_bytes()) == h, "CPU library")
    return trace.cpu(model, trace.build.LIBS["ggml-cpu"])


def clean(e):
    prev.check(e)
    need(
        e.pool is None
        and e._argmax_only is None
        and not getattr(e, "_early_prefill", False),
        "unexpected fallback path",
    )


@contextmanager
def backend(model):
    from ironmule.gguf_tokenizer import GgufTokenizer
    from ironmule_product import worker
    from ironmule_product.ggml_bridge import GgmlBridge

    gate = {
        "sequences": {"sequences": 16},
        "settings": {"flash_attn": True, "kv_unified": False},
    }
    with (
        closing(GgufTokenizer(str(model))) as tok,
        patch.object(worker, "THINKING", False),
        closing(GgmlBridge(str(model), tok, speculate=False, gate=gate)) as bridge,
    ):
        need(
            not bridge._engine.prefill_batch
            and not bridge._idle_thread
            and bridge.gguf_sha256 == prev.probe.MODEL,
            "CPU fixture",
        )
        clean(bridge._engine)
        yield bridge, tok
        clean(bridge._engine)


def widths(tok):
    ids = {k: p.ready.trace.render(tok, t) for k, t in p.unique().items()}
    for seed, case, _ in p.panels():
        sizes = [len(ids[p.identity(t)]) for t in p.tasks(seed, case)]
        need(
            sizes == {"long": [55, 26], "short": [26, 55]}.get(case, [149, 149]),
            "changed prompts",
        )
    return ids


def run(model, store):
    native = environment(model)
    from ironmule.ggml_engine import Job

    code = scope()
    with p.locked(store) as db, backend(model) as (bridge, tok):
        ids = widths(tok)
        dep, fixed = p.design(db)
        p.claim(db, "stream_serial", code, fixed, [dep])
        e = bridge._engine
        rows = {}
        for i, (k, t) in enumerate(p.unique().items()):
            print("reference", i, len(ids[k]), file=sys.stderr, flush=True)
            clean(e)
            job = Job(ids[k].copy(), t.limit)
            result = e.run([job], admit=None)
            clean(e)
            need(
                result == [job] and not job.reused and job.ids == ids[k],
                "serial execution",
            )
            text, ok = p.decode(tok, t, job.tokens)
            rows[k] = [
                sha(encode(ids[k])),
                job.tokens,
                job.reason,
                sha(encode(text)),
                ok,
            ]
        need(code == scope() and native == environment(model), "changed setup")
        return {"source": code, "plan": sha(encode(fixed)), "cpu": native, "rows": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--store", type=Path, required=True)
    cli.add_argument("--collect", action="store_true", required=True)
    opt = cli.parse_args()
    print(encode(run(opt.model, opt.store)).decode())
