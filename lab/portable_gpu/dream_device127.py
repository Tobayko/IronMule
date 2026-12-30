"""Collector for a trusted, disposable lab process. Never installs a binary or starts a server.

The external supervisor supplies the predeclared diagnostic identity, model path,
observer-enabled library and pinned reference. The caller retains the artifact
digest separately. This module has no rental, promotion or CLI entry point.
"""

import contextlib
import ctypes
import json
import os
import tempfile
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_join127 as evidence
from .dream_match import need

trace = evidence.trace
wire = trace.wire
kernel = trace.kernel


def fingerprint(batch, outputs):
    n = batch.n_tokens
    need(type(n) is int and 0 < n <= 4096, "invalid batch")
    rows = []
    for i in range(n):
        need(
            batch.n_seq_id[i] == 1 and batch.logits[i] in (0, 1), "ambiguous input row"
        )
        rows.append([batch.token[i], batch.pos[i], batch.seq_id[i][0], batch.logits[i]])
    need(
        encode(outputs) == encode([i for i, r in enumerate(rows) if r[3]]), "logit rows"
    )
    return sha(encode(rows))


@contextlib.contextmanager
def observe_inputs(engine, expected=None):
    observed = engine._decode_batch
    hashes = []

    def wrapped(batch, outputs, **kwargs):
        digest = fingerprint(batch, outputs)
        if expected is not None:
            need(
                len(hashes) < len(expected) and expected[len(hashes)] == digest,
                "native input changed",
            )
        hashes.append(digest)
        return observed(batch, outputs, **kwargs)

    engine._decode_batch = wrapped
    try:
        yield hashes
        need(expected is None or expected == hashes, "incomplete replay")
    finally:
        engine._decode_batch = observed


@contextlib.contextmanager
def region(torch, lib, scope, label, ref, index, frames):
    shape = ref["full_shapes"][index]
    name = trace.marker(scope, label, index, ref)
    n = shape["prompt"]
    if not n:
        with torch.profiler.record_function(name):
            yield
        return
    key = wire.ticket(scope, label, index, ref)
    width = ref["width"]
    count = wire.LAYERS * wire.words(n, width)
    buf = ctypes.create_string_buffer(4 * count)
    nonce = ctypes.create_string_buffer(bytes.fromhex(key), 32)
    need(lib.ironmule125_begin(n, width, nonce) == 1, "busy or unsupported observer")
    try:
        with torch.profiler.record_function(name):
            yield
    finally:
        ok = lib.ironmule125_end(buf, count)
    need(ok == 1, "missing slot, graph or mismatched dispatch")
    frames.extend(buf.raw)


def record(torch, lib, engine, tokenizer, tasks, split, label, scope, ref):
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": t.prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for t in tasks
    ]

    def reference(answers, shapes):
        doc = {
            "width": ref["width"],
            "lengths": list(map(len, prompts)),
            "prompt_sha256": sha(encode(prompts)),
            "reference": answers,
            "full_shapes": shapes,
        }
        need(encode(doc) == encode(ref), "unexpected answers or native shapes")
        return doc

    engine._clear()
    with (
        kernel.observe(
            engine, lambda: None, lambda _: contextlib.nullcontext(), lambda: None
        ) as (_, shapes),
        observe_inputs(engine) as control,
    ):
        before = reference(
            kernel._run(engine, tokenizer, tasks, split, prompts), shapes
        )
    bound = evidence.fingerprints(scope, label, ref, control)
    frames = bytearray()

    def marker(name):
        need(name.startswith(kernel.MARK), "missing annotation")
        index = int(name.removeprefix(kernel.MARK))
        return region(torch, lib, bound, label, ref, index, frames)

    engine._clear()
    torch.cuda.synchronize()
    with contextlib.ExitStack() as capture:
        prof = capture.enter_context(kernel._profile(torch))
        with (
            kernel.observe(engine, torch.cuda.synchronize, marker, capture.close) as (
                calls,
                shapes,
            ),
            observe_inputs(engine, control) as replay,
        ):
            after = reference(
                kernel._run(engine, tokenizer, tasks, split, prompts), shapes
            )
    need(encode(calls) == encode(trace.calls(ref)), "profile boundary drift")
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "private.json"
        prof.export_chrome_trace(str(path))
        raw = evidence.generation_bundle._read(path, 512 << 20)
        data = trace.project(json.loads(raw)["traceEvents"])
    return {
        "control": before,
        "observed": after,
        "inputs": control,
        "replay": replay,
        "trace": data,
    }, bytes(frames)


def collect(model, reference, scope):
    """Return private bytes only after both passes and all named waves succeed."""
    evidence.check_scope(scope)
    need(
        scope["kind"] == "diagnostic"
        and os.getenv("GGML_CUDA_DISABLE_GRAPHS") == "1"
        and not any(
            os.getenv(k) for k in ("GGML_BACKEND_PATH", "LD_PRELOAD", "RUNPOD_API_KEY")
        )
        and not any(k.startswith("IRONMULE_MOE_") for k in os.environ),
        "unsafe observer configuration",
    )
    required = {
        "IRONMULE_GGML_REDUCTION_TRIAL": "1",
        "IRONMULE_GGML_PREFILL_BATCH": "1",
        "IRONMULE_ARGMAX": "1",
        "IRONMULE_GGML_PACK": "0",
        "IRONMULE_KG": "0",
        "IRONMULE_W4": "0",
        "IRONMULE_PILOT": "0",
    }
    need(all(os.getenv(k) == v for k, v in required.items()), "unbound setup")
    ref = wire.routes._reference(reference)
    import torch

    from ironmule import ggml_engine as gg
    from ironmule.ggml_binary import loaded_objects
    from ironmule.gguf_tokenizer import GgufTokenizer

    from . import cuda_dream, reduction_build

    path = Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml-cuda.so"
    need(
        gg.file_sha256(str(model)) == scope["model"]
        and gg.file_sha256(str(path)) == scope["binary"]["backend/CUDA"]
        and cuda_dream._hardware() == scope["hardware"],
        "machine or image changed",
    )
    probe = reduction_build.probe(path, (256, 64))
    need(
        encode(probe["oracle"]) == encode({"matched": 40, "fallback_batches": 3}),
        "reduction probe",
    )
    kernel.check_cupti()
    with (
        contextlib.closing(GgufTokenizer(str(model))) as tokenizer,
        contextlib.closing(
            gg.GgmlEngine(
                str(model),
                seqs=16,
                seq_ctx=1024,
                threads=6,
                speculate=False,
                flash_attn=True,
                kv_unified=False,
                kv_f32=False,
            )
        ) as engine,
    ):

        def check():
            need(
                cuda_dream._hardware() == scope["hardware"]
                and scope["binary"] == loaded_objects(engine.L.llama_cpp._lib)
                and gg.cuda_kernel_device(engine.L)
                and engine.recurrent
                and engine.gpu_layers == 999
                and not engine.prefix_reuse
                and not engine.pack
                and engine.prefill_batch
                and engine._argmax_only is not None
                and not engine.settings.get("kv_unified")
                and engine.settings.get("flash_attn"),
                "changed backend",
            )

        check()
        lib = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD)
        lib.ironmule125_begin.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.ironmule125_begin.restype = ctypes.c_int
        lib.ironmule125_end.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.ironmule125_end.restype = ctypes.c_int

        def waves():
            for seed in wire.routes.paired_35b.SEEDS:
                for key, (tasks, split) in kernel.panel(seed).items():
                    label = f"{seed}-{key}"
                    result = record(
                        torch,
                        lib,
                        engine,
                        tokenizer,
                        tasks,
                        split,
                        label,
                        scope,
                        ref["waves"][label],
                    )
                    check()
                    yield label, *result

        return evidence.build(scope, reference, waves())
