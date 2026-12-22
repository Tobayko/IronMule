"""Private, read-only CUPTI diagnosis of the 35B direct GGML workload.

No HTTP timing, promotion, scheduler search or model training. Only device
kernel events inside synchronized native batches enter the diagnostic trace.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import tempfile
import zipfile
from bisect import bisect_right
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import paired_35b, paired_watch, strategy_probe

VERSION = "ggml-cupti-v1"
MARK = "ironmule.native."
DECODE_STEPS = 8
CASES = ("copy2", "copy4", "mixed16", "2+14", "7+9", "tail2")


def panel(seed):
    if seed not in paired_35b.SEEDS:
        raise ValueError("foreign workload")
    copies, mixed = paired_35b._workload(seed)
    first, tail = mixed
    if tuple(map(len, (copies[0], copies[2], first, tail))) != (2, 4, 16, 2):
        raise ValueError("unexpected workload widths")
    return dict(zip(CASES, ((copies[0], None), (copies[2], None), (first, None),
                            (first, 2), (first, 7), (tail, None)), strict=True))


def _ns(value):
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value < 1e17:
        raise ValueError("invalid CUPTI time")
    return round(value * 1000)


def extract(events, calls):
    """Retain relative device times and launch shapes. Drop host paths, IDs and stacks."""
    spans = {}
    kernels = []
    for e in events:
        if e.get("ph") != "X":
            continue
        category = e.get("cat")
        if category == "user_annotation" and e["name"].startswith(MARK):
            key = e["name"]
            if key in spans:
                raise ValueError("duplicate native annotation")
            spans[key] = (_ns(e["ts"]), _ns(e["dur"]))
        elif category == "kernel":
            args = e["args"]
            if type(args["device"]) is not int or args["device"] != 0:
                raise ValueError("unexpected CUDA device")
            kernels.append((_ns(e["ts"]), _ns(e["dur"]), e["name"], args["grid"], args["block"]))
    if not calls or set(spans) != {MARK + str(i) for i in range(len(calls))}:
        raise ValueError("missing or foreign native interval")
    starts, batches = [], []
    for i, shape in enumerate(calls):
        start, duration = spans[MARK + str(i)]
        if duration <= 0 or (i and starts[-1] + batches[-1]["span_ns"] > start):
            raise ValueError("overlapping or empty native intervals")
        starts.append(start)
        batches.append(dict(shape, span_ns=duration, events=[]))
    symbols = {}
    outside = {"count": 0, "duration_ns": 0}
    for start, duration, name, grid, block in sorted(kernels):
        i = bisect_right(starts, start) - 1
        if duration <= 0:
            raise ValueError("empty CUDA event")
        if i < 0 or start >= starts[i] + batches[i]["span_ns"]:
            if i + 1 < len(starts) and start + duration > starts[i + 1]:
                raise ValueError("CUDA event crosses into native batch")
            outside["count"] += 1
            outside["duration_ns"] += duration
            continue
        if start + duration > starts[i] + batches[i]["span_ns"]:
            raise ValueError("CUDA event outside synchronized native batch")
        symbol = (name, tuple(grid), tuple(block))
        batches[i]["events"].append([start - starts[i], duration, symbols.setdefault(symbol, len(symbols))])
    if any(not b["events"] for b in batches):
        raise ValueError("missing CUPTI activity")
    return {"symbols": list(symbols), "batches": batches, "outside": outside}


@contextlib.contextmanager
def observe(engine, synchronize, marker, stop):
    """Couple each native launch to its own observer event, including the column writer."""
    native, old = engine._decode_batch, engine.observer
    if old is not None:
        raise ValueError("a private idle engine is required")
    counts, calls, shapes = [], [], []
    decode = 0

    def wrapped(batch, outputs, **kwargs):
        if len(counts) != len(shapes):
            raise ValueError("missing shape observation")
        counts.append((batch.n_tokens, len(outputs)))
        if decode >= DECODE_STEPS:
            return native(batch, outputs, **kwargs)
        synchronize()
        with marker(MARK + str(len(calls))):
            result = native(batch, outputs, **kwargs)
            synchronize()
        return result

    def observer(d, p, kv, seconds):
        nonlocal decode
        if len(counts) != len(shapes) + 1 or counts[-1][0] != d + p or min(d, p) < 0:
            raise ValueError("unmatched shape observation")
        row = {"decode": d, "prompt": p, "logits": counts[-1][1]}
        shapes.append(row)
        if decode < DECODE_STEPS:
            calls.append(row)
            if not p:
                decode += 1
                if decode == DECODE_STEPS:
                    stop()
        elif p:
            raise ValueError("late prefill outside profile")

    engine._decode_batch, engine.observer = wrapped, observer
    try:
        yield calls, shapes
        if len(counts) != len(shapes) or not decode or not any(c["prompt"] for c in calls):
            raise ValueError("incomplete native phases")
    finally:
        engine._decode_batch, engine.observer = native, old


def _run(engine, tokenizer, tasks, split, prompts, *, staggered=None):
    from ironmule.ggml_engine import Job

    jobs = [Job(list(ids), task.limit) for task, ids in zip(tasks, prompts, strict=True)]
    before = engine.compact_rows
    fallback = engine.full_fallback_rows
    if staggered is not None:
        if split not in (2, 7):
            raise ValueError("unassigned staggered timing panel")
        strategy_probe._stagger(engine, jobs, split, staggered=staggered)
    elif split is not None:
        strategy_probe._stagger(engine, jobs, split)
    else:
        served = engine.run(jobs)
        if any(a is not b for a, b in zip(served, jobs, strict=True)):
            raise ValueError("job order changed")
    if (engine.full_fallback_rows != fallback or engine._argmax_only is None
            or engine.compact_rows - before != sum(len(job.tokens) for job in jobs)):
        raise ValueError("missing compact outputs")
    answers = []
    for task, job in zip(tasks, jobs, strict=True):
        if not job.tokens or job.reason not in ("length", "eos") or job.reused:
            raise ValueError("incomplete cold job")
        text = tokenizer.decode([token for token in job.tokens if not engine.eog(token)])
        answers.append({"digest": sha(encode([job.tokens, job.reason])), "tokens": len(job.tokens),
                        "reason": job.reason, "correct": task.grade(text)})
    return answers


def _profile(torch):
    return torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                              torch.profiler.ProfilerActivity.CUDA])


def _trace(prof, calls):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "trace.json"
        prof.export_chrome_trace(str(path))
        return extract(json.loads(path.read_bytes())["traceEvents"], calls)


def check_cupti():
    """Require a real GPU event, not just profiler availability or CUDA API calls."""
    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("expected one SM86 GPU")
    x = torch.ones(1024, device="cuda")
    torch.cuda.synchronize()
    with _profile(torch) as prof, torch.profiler.record_function(MARK + "0"):
        x.add_(1)
        torch.cuda.synchronize()
    _trace(prof, [{}])


def measure(torch, engine, tokenizer, tasks, split):
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": task.prompt}],
               tokenize=True, add_generation_prompt=True, enable_thinking=False) for task in tasks]
    # The untraced control warms the same shape. Run both through the last token.
    engine._clear()
    with observe(engine, lambda: None, lambda _: contextlib.nullcontext(), lambda: None) as (_, control):
        reference = _run(engine, tokenizer, tasks, split, prompts)
    engine._clear()
    torch.cuda.synchronize()
    with contextlib.ExitStack() as capture:
        prof = capture.enter_context(_profile(torch))
        with observe(engine, torch.cuda.synchronize, torch.profiler.record_function, capture.close) as (calls, shapes):
            answers = _run(engine, tokenizer, tasks, split, prompts)
    if control != shapes or sum(map(len, prompts)) != sum(item["prompt"] for item in calls):
        raise ValueError("native shapes changed or prompt coverage incomplete")
    return {"lengths": list(map(len, prompts)), "prompt_sha256": sha(encode(prompts)),
            "reference": reference, "profiled": answers, "full_shapes": shapes, **_trace(prof, calls)}


def collect(model, output):
    if os.getenv("LD_PRELOAD") or os.getenv("GGML_BACKEND_PATH") or any(
            key.startswith("IRONMULE_MOE_") for key in os.environ):
        raise ValueError("unexpected library or scheduling overrides")
    os.environ.update(IRONMULE_GGML_REDUCTION_TRIAL="1", IRONMULE_GGML_PREFILL_BATCH="1",
                      IRONMULE_ARGMAX="1", IRONMULE_GGML_PACK="0", IRONMULE_KG="0",
                      IRONMULE_W4="0", IRONMULE_PILOT="0")
    import torch

    from ironmule import ggml_engine as gg
    from ironmule.ggml_binary import loaded_objects
    from ironmule.gguf_tokenizer import GgufTokenizer

    from . import cuda_dream, reduction_build

    if gg.file_sha256(str(model)) != paired_watch.MODEL_SHA256:
        raise ValueError("unexpected model")
    hw = cuda_dream._hardware()
    if hw["gpu"] != "NVIDIA RTX A6000" or hw["cc"] != "8.6" or hw["vram_mib"] < 44000:
        raise ValueError("unexpected hardware")
    lib = Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml-cuda.so"
    digest = gg.file_sha256(str(lib))
    probe = reduction_build.probe(lib, (256, 64))
    if probe["oracle"] != {"matched": 40, "fallback_batches": 3}:
        raise ValueError("reduction oracle failed")
    check_cupti()
    with contextlib.closing(GgufTokenizer(str(model))) as tokenizer, contextlib.closing(gg.GgmlEngine(
            str(model), seqs=16, seq_ctx=1024, threads=6, speculate=False, flash_attn=True,
            kv_unified=False, kv_f32=False)) as engine:
        binary = loaded_objects(engine.L.llama_cpp._lib)
        if (not gg.cuda_kernel_device(engine.L) or not engine.recurrent or engine.gpu_layers != 999
                or engine.prefix_reuse or engine.pack or not engine.prefill_batch or engine._argmax_only is None
                or engine.settings.get("kv_unified") or not engine.settings.get("flash_attn")
                or binary.get("backend/CUDA") != digest):
            raise ValueError("unverified GGML backend")
        scope = {"version": VERSION, "hardware": hw, "binary": binary, "model": paired_watch.MODEL_SHA256,
                 "torch": str(torch.__version__), "cuda": str(torch.version.cuda), "oracle": probe["oracle"],
                 "serving_authorized": False, "decode_limit": DECODE_STEPS,
                 "source": sha(Path(__file__).read_bytes()), "workload": [paired_35b.workload_digest(s)
                                                                         for s in paired_35b.SEEDS]}
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("scope.json", encode(scope))
            for seed in paired_35b.SEEDS:
                for key, (tasks, split) in panel(seed).items():
                    row = measure(torch, engine, tokenizer, tasks, split)
                    z.writestr(f"{seed}-{key}.json", encode(row))
                    print("captured", seed, key, len(row["batches"]), flush=True)
            if binary != loaded_objects(engine.L.llama_cpp._lib) or hw != cuda_dream._hardware():
                raise RuntimeError("runtime changed during capture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.model, args.output)
