"""Offline split-KV emission timing on a local GGUF. No HTTP, GPU offload, or serving rule changes."""

from __future__ import annotations

import argparse
import json
import os
from statistics import median
from time import perf_counter_ns

from ironmule import ggml_engine as ge
from ironmule.ggml_batch import PromptBatch


def measure(engine, pairs):
    # Exercise the split-KV packed path on CPU with the same physical limit in both arms.
    engine.pack = True
    engine._prompt_batch = PromptBatch.create(type(engine.batch), engine.batch_cap)
    engine._argmax_only = engine._check_argmax()
    if not engine._early_prefill or engine._prompt_batch is None:
        raise RuntimeError("Requires the AM1 v2 build, a compatible llama_batch and matching startup outputs")
    rows = (36, 444) * 4

    def sample(early, seed):
        engine._clear()
        engine._early_prefill = early
        events = [[] for _ in rows]
        jobs = []
        for i, size in enumerate(rows):
            # Synthetic IDs only. Avoid special IDs for the local random Llama fixture.
            ids = [3 + (j * 13 + i + seed) % min(320, engine.n_vocab - 3) for j in range(size)]
            jobs.append(ge.Job(ids, 6, emit=lambda token, i=i: events[i].append((perf_counter_ns(), token))))
        calls = engine.pack_calls
        started = perf_counter_ns()
        engine.run(jobs)
        elapsed = (perf_counter_ns() - started) / 1e6
        if engine.pack_calls != calls + 1 or engine.free_slots() != len(rows):
            raise ValueError("the prompts must all share one native call")
        if not all([t for _, t in stream] == job.tokens and len(stream) >= 2
                   for stream, job in zip(events, jobs, strict=True)):
            raise ValueError("incomplete or inconsistent streamed tokens")
        first = [(stream[0][0] - started) / 1e6 for stream in events]
        gaps = [(stream[1][0] - stream[0][0]) / 1e6 for stream in events]
        return [(job.tokens, job.reason) for job in jobs], {
            "short_first": median(first[::2]), "long_first": median(first[1::2]), "last_first": max(first),
            "short_first_gap": median(gaps[::2]), "wall": elapsed}

    results = {"normal": [], "early": []}
    for i in range(pairs + 1):  # warm up both paths on the same first wave
        reference = None
        for early in ((True, False) if i % 2 else (False, True)):
            output, metrics = sample(early, i)
            if reference is not None and output != reference:
                raise ValueError(f"outputs differed in pair {i}")
            reference = output
            if i:
                results["early" if early else "normal"].append(metrics)
    return {"scope": "native_cpu_split_kv", "pairs": pairs, "prompt_lengths": rows, "equal_outputs": True,
            "median_ms": {name: {metric: median(r[metric] for r in data) for metric in data[0]}
                          for name, data in results.items()}, "samples_ms": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True, help="Local Llama GGUF for a synthetic emission test")
    parser.add_argument("--pairs", type=int, default=15)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    ge.PILOT, ge.GPU_LAYERS = False, "0"
    os.environ["IRONMULE_EARLY_PREFILL"] = "1"
    engine = ge.GgmlEngine(args.gguf, threads=1, seqs=8, seq_ctx=2048, speculate=False, kv_unified=False)
    try:
        print(json.dumps(measure(engine, args.pairs), allow_nan=False))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
