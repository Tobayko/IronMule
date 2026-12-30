"""Measure GGML operator intervals on first picks. No server, no promotion."""

import ctypes as C
import hashlib
import os
import sys
import time
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_native_cpu as build
from . import pair_first_worker as probe
from . import paired_35b as prompts

need = build.need
DENY = {
    "launch_authorized": False,
    "adopt": False,
    "g2": False,
    "serving_authorized": False,
    "performance_evidence": False,
}


class Node(C.Structure):
    _fields_ = [("op", C.c_char_p), ("dtype", C.c_char_p)] + [
        (s, C.c_int64) for s in ("k", "m", "n", "fused", "ns")
    ]


def cpu(model, digest):
    need(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and os.environ.get("IRONMULE_GGML_GPU_LAYERS") == "0",
        "device",
    )
    with model.open("rb") as f:
        need(hashlib.file_digest(f, "sha256").hexdigest() == probe.MODEL, "model")
    cores = sorted(os.sched_getaffinity(0))[:2]
    need(len(cores) == 2, "budget")
    os.sched_setaffinity(0, cores)
    from ironmule import ggml_binary

    got = ggml_binary.identity()["sha256"]
    need(
        got
        == {
            "llama_backend_init": build.LIBS["llama"],
            "ggml_backend_reg_count": build.LIBS["ggml"],
            "ggml_init": build.LIBS["ggml-base"],
            "backend/CPU": digest,
        },
        "loaded libraries",
    )
    return {"model": probe.MODEL, "native": got, "cores": cores, **DENY}


def context(model):
    from ironmule.ggml_engine import GgmlEngine

    return closing(
        GgmlEngine(
            str(model),
            seqs=2,
            seq_ctx=256,
            threads=2,
            speculate=False,
            kv_unified=False,
            flash_attn=True,
        )
    )


def check(e):
    need(
        e.recurrent
        and not e.prefix_reuse
        and not e.shared
        and not e.speculate
        and not e.gpu_layers
        and e.seqs
        == e.L.llama_n_threads(e.ctx)
        == e.L.llama_n_threads_batch(e.ctx)
        == 2,
        "execution mode",
    )


def render(tokenizer, t):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": t.prompt}],
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
    )


def sample(model, digest):
    header = cpu(model, digest)
    from ironmule.gguf_tokenizer import GgufTokenizer

    impl = C.CDLL(str(Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml-cpu.so.1"))
    impl.im_begin.argtypes = []
    impl.im_begin.restype = None
    impl.im_end.argtypes = [C.POINTER(C.POINTER(Node))]
    impl.im_end.restype = C.c_int
    copy, waves = prompts._workload(70000)
    rows = []
    with closing(GgufTokenizer(str(model))) as tok, context(model) as e:
        check(e)
        tasks = [*waves[-1], copy[0][0]]
        inputs = {len(ids): ids for ids in [render(tok, t) for t in tasks]}
        need(sorted(inputs) == [26, 55, 149], "shapes")
        for size in (55, 26, 149, 149, 26, 55):
            ids = inputs[size]
            e._clear()
            buf = C.POINTER(Node)()
            impl.im_begin()
            start = time.monotonic_ns()
            pick = e._prefill(ids, 0)
            elapsed = time.monotonic_ns() - start
            count = impl.im_end(C.byref(buf))
            need(0 < count <= 8192, "capacity")
            samples = {}
            for i in range(count):
                n = buf[i]
                key = (n.op.decode(), n.dtype.decode(), n.k, n.m, n.n, n.fused)
                stat = samples.setdefault(key, [0, 0])
                stat[0] += 1
                stat[1] += n.ns
            need(0 < sum(t for _, t in samples.values()) <= elapsed, "coverage")
            rows.append(
                {
                    "prompt": sha(encode(ids)),
                    "size": size,
                    "elapsed_ns": elapsed,
                    "pick": int(pick),
                    "nodes": [[*k, *v] for k, v in sorted(samples.items())],
                }
            )
    need(header == cpu(model, digest), "runtime changed")
    return {**header, "rows": rows}


if __name__ == "__main__":
    print(encode(sample(Path(sys.argv[1]), sys.argv[2])).decode())
