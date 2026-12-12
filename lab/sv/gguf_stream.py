"""Replay streamed GGML token delivery on CPU with fixed IDs, in-memory events and a local vocabulary.

Run python -m lab.sv.gguf_stream --gguf /path/to/ggml-vocab-qwen2.gguf.
The model, chat rendering, pipe writer and HTTP server are outside the timed path.
"""
import argparse
import json
from pathlib import Path
import statistics
import threading
from time import perf_counter_ns
from unittest.mock import patch

from ironmule.gguf_tokenizer import GgufTokenizer
from ironmule_product import worker
from ironmule_product.ggml_bridge import GgmlBridge


class Replay:
    seq_ctx = 2048
    settings = {}

    def __init__(self, outputs):
        self.outputs = outputs

    def summary(self):
        return {"steps": self.steps, "speculation": "off"}

    def free_slots(self):
        return len(self.outputs)

    def run(self, jobs, **kwargs):
        self.steps = 0
        for step in zip(*self.outputs, strict=True):
            self.steps += 1
            for job, token in zip(jobs, step, strict=True):
                job.tokens.append(token)
                job.emit(token)
                job.reason = "length"
        self.last = perf_counter_ns()
        return jobs


def measure(tokenizer, width, count, pairs):
    outputs = [tokenizer.encode(f"Answer number {i}. " + "A small ASCII text. " * count)[:count] for i in range(width)]
    bridge = GgmlBridge.__new__(GgmlBridge)
    bridge._engine, bridge._tokenizer, bridge._eos = Replay(outputs), tokenizer, tokenizer.eos_token_ids
    bridge._gguf_sha256, bridge._speculate = "0" * 64, False
    bridge._run_lock, bridge._agent, bridge._gate = threading.Lock(), None, {}
    requests = [{"request_id": str(i), "model": "m", "messages": [{"role": "user", "content": "same"}],
                 "max_tokens": count, "stream": True} for i in range(width)]
    command = {"type": "generate_batch", "batch_id": "b", "variant": "current_engine", "requests": requests}
    methods = {"full": bridge.generate_many, "streamed": bridge.generate_streamed_batch}
    times = {key: [] for key in methods}
    tail = {key: [] for key in times}
    reference = None
    ids = [[1]] * width
    sent = []
    with (patch.object(worker, "_emit", sent.append), patch.object(worker, "_render_many", lambda *_: ids),
          patch.object(worker, "_memory_counters", lambda: None), patch.object(worker, "_DETOKENIZER_POOLS", {})):
        for i in range(pairs + 1):  # warm up both paths once
            for name in (methods if i % 2 == 0 else reversed(methods)):
                sent.clear()
                with patch.object(bridge, "generate_streamed_batch", methods[name]):
                    start = perf_counter_ns()
                    worker._run_engine_batch(command, "m", tokenizer, bridge, {}, set(), threading.Lock())
                    end = perf_counter_ns()
                if len(sent) != width * (count + 1) + 1 or sent[-1]["type"] != "batch_done":
                    raise ValueError("incomplete replay")
                if reference is None:
                    reference = sent.copy()
                if sent != reference:
                    raise ValueError("worker event mismatch")
                if i:
                    times[name].append((end - start) / 1e6)
                    tail[name].append((end - bridge._engine.last) / 1e6)
    return {"width": width, "completion_tokens": count, "pairs": pairs, "equal_events": True,
            "median_ms": {k: statistics.median(v) for k, v in times.items()},
            "median_tail_ms": {k: statistics.median(v) for k, v in tail.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=25)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    tokenizer = GgufTokenizer(str(args.gguf))
    try:
        for width in [8, 32]:
            print(json.dumps(measure(tokenizer, width, 32, args.pairs)))
    finally:
        tokenizer.close()
