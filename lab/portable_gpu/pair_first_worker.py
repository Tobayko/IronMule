"""Private, synchronous GGML worker probe. No serving entry point or performance vote.

Run only inside a dedicated process. Exercise real chat rendering, streaming,
join admission, the bridge and native GGML. Release a known suffix at a token
boundary. No network, server, GPU, timing or generation state is involved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from ironmule_product import worker
from ironmule_product.ggml_bridge import GgmlBridge

from . import pair_first, paired_35b
from .strategy_probe import _INTERLEAVE

MODEL = "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"
_NAME = "pair-first-cpu"
_BATCH = "isolated"
CPU_LIBS = {"llama_backend_init", "ggml_init", "ggml_backend_reg_count", "backend/CPU"}
SEEDS = (44021, 44117)
CASES = ((7, "first"), (7, "late"), (10, "first"), (10, "late"), (13, "first"), (2, "first"), (3, "first"))


def require(ok, label):
    if not ok:
        raise ValueError(f"invalid private worker observation ({label})")


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True,
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def workload(tokenizer, seed, split):
    """Use actual chat messages, sorted by rendered length before the fixed interleave."""
    copy, quality = paired_35b._workload(seed)
    tasks = next(w for w in copy if len(w) == 4) if split == 3 else quality[0]
    rows = []
    for task in tasks:
        messages = [{"role": "user", "content": task.prompt}]
        ids = worker._render(tokenizer, messages)
        rows.append((messages, list(ids), task))
    if split != 3:
        rows.sort(key=lambda item: len(item[1]))
        rows = [rows[i] for i in _INTERLEAVE]
    require(len({tuple(ids) for _, ids, _ in rows}) == len(rows), "distinct prompts")
    requests = [{"model": _NAME, "request_id": str(i), "messages": messages,
                 "max_tokens": task.limit, "stream": True} for i, (messages, _, task) in enumerate(rows)]
    return requests, [ids for _, ids, _ in rows], [task for _, _, task in rows]


class Trace:
    """Match the native batch input and returned picks to each streamed request."""

    def __init__(self, requests, inputs, arm, split, release, stops):
        self.requests = requests
        self.inputs = inputs
        self.stops = stops
        self.arm, self.split, self.release = arm, split, release
        self.by_tokens = {tuple(ids): i for i, ids in enumerate(inputs)}
        self.native = [[] for _ in inputs]
        self.sent = [[] for _ in inputs]
        self.text = [[] for _ in inputs]
        self.events = []
        self.slots = {}
        self.retired = []
        self.released = self.joined = self.complete = self.started = False
        self.terminal = {}
        self.route = None

    def _rows(self, batch, outputs):
        """Snapshot the cold rectangles before the native batch buffer is reused."""
        n = int(batch.n_tokens)
        require(0 < n <= 1024 and all(batch.n_seq_id[i] == 1 for i in range(n)), "row membership")
        require(outputs == [i for i in range(n) if batch.logits[i]], "logit positions")
        slots = [int(batch.seq_id[i][0]) for i in range(n)]
        require(all(0 <= slot < 16 for slot in slots), "physical slot")
        if batch.pos[0] != 0:
            require(outputs == list(range(n)) and len(set(slots)) == n, "decode width")
            items = [self.slots[slot] for slot in slots]
            for i, item in enumerate(items):
                prior = self.native[item]
                require(prior and int(batch.token[i]) == prior[-1]
                        and int(batch.pos[i]) == len(self.inputs[item]) + len(prior) - 1, "decode continuation")
            return items, {}
        start = 0
        mapping = {}
        require(len(outputs) in (1, 2) and outputs[-1] == n-1, "cold width")
        for end in outputs:
            seq = slots[start]
            span = range(start, end+1)
            require(seq not in self.slots and seq not in mapping
                    and all(slots[i] == seq and batch.pos[i] == i-start for i in span), "cold layout")
            item = self.by_tokens.get(tuple(int(batch.token[i]) for i in span))
            require(item is not None and item not in mapping.values() and not self.native[item]
                    and (item < self.split or self.joined), "cold identity")
            mapping[seq] = item
            start = end+1
        return list(mapping.values()), mapping

    def decode(self, native):
        def observe(batch, outputs, **options):
            items, mapping = self._rows(batch, outputs)
            picks = native(batch, outputs, **options)
            # Never record a failed or incomplete call as an executed pair.
            require(len(picks) == len(items), "native outputs")
            for item, pick in zip(items, picks, strict=True):
                self.native[item].append(pick)
            self.slots.update(mapping)
            if len(mapping) == 2:
                self.events.append({"kind": "pair", "items": items, "slots": list(mapping),
                                    "rows": int(batch.n_tokens)})
            return picks
        return observe

    def admit(self, take):
        def receive(room):
            jobs = take(room)
            if jobs:
                require(self.released and not self.joined and len(jobs) <= room
                        and [j.ids for j in jobs] == self.inputs[self.split:], "join membership")
                self.joined = True
                self.events.append({"kind": "join", "width": len(jobs), "retired": sorted(self.retired)})
            return jobs
        return receive

    def emit(self, frame):
        require(not self.complete and frame.get("batch_id") == _BATCH, "batch identity")
        kind = frame["type"]
        if kind == "batch_done":
            require(frame["request_ids"] == [r["request_id"] for r in self.requests]
                    and len(self.terminal) == len(self.inputs), "terminal order")
            self.complete = True
            return
        require(kind in ("token", "done"), "worker failure")
        i = int(frame["request_id"])
        require(0 <= i < len(self.inputs) and str(i) == frame["request_id"]
                and i not in self.terminal and frame["prompt_tokens"] == len(self.inputs[i]), "member")
        delivered = self.sent[i]
        limit = self.requests[i]["max_tokens"]
        if kind == "token":
            require(len(delivered) < limit and frame["completion_tokens"] == len(delivered)+1
                    and self.native[i] == delivered + [frame["token_id"]], "token stream")
            delivered.append(frame["token_id"])
            self.text[i].append(frame["text"])
            if len(delivered) == 1:
                self.events.append({"kind": "first", "item": i})
                if not self.released and (self.release == "first" or all(self.sent[:self.split])):
                    self.released = True
                    worker.JOINS.put_nowait({"type": "join_batch", "batch_id": _BATCH,
                                             "requests": self.requests[self.split:]})
                    self.events.append({"kind": "release", "width": len(self.inputs) - self.split})
            return
        require(delivered and frame["completion_tokens"] == len(delivered)
                and frame["engine"]["computed_tokens"] == len(delivered)
                and frame["engine"]["delivery"] == "streamed" and frame["variant"] == "current_engine"
                and frame["prompt_ids_sha256"] == digest(self.inputs[i]), "terminal fingerprint")
        reason = "stop" if delivered[-1] in self.stops else "length"
        require(frame["finish_reason"] == reason and (reason == "stop" or len(delivered) == limit)
                and not self.stops.intersection(delivered[:-1]), "stop reason")
        self.terminal[i] = digest([delivered, reason, "".join(self.text[i])])

        # Job completion may free a stream before late admission. Only a
        # verified stop on the second pick of the leading pair can do so here.
        if not self.joined:
            slots = [slot for slot, owner in self.slots.items() if owner == i]
            require(self.arm == "B" and self.release == "late" and reason == "stop"
                    and len(delivered) == 2 and len(slots) == 1 and slots[0] in (0, 1)
                    and self.native[i] == delivered, "unexpected pre-join stop")
            self.retired.append([slots[0], i, len(delivered)])
            del self.slots[slots[0]]

    def report(self, counts):
        require(self.complete and self.joined and self.sent == self.native
                and set(self.slots.values()) | {r[1] for r in self.retired} == set(range(len(self.inputs))),
                "incomplete dispatch")
        return {"arm": self.arm, "split": self.split, "release": self.release,
                "lengths": list(map(len, self.inputs)), "prompts": list(map(digest, self.inputs)),
                "outputs": [self.terminal[i] for i in range(len(self.inputs))],
                "trace": self.events, "counts": counts, "route": self.route}


class _Bridge(GgmlBridge):
    trace = None

    def _run_jobs(self, jobs, admit):
        trace = self.trace
        require(trace is not None and not trace.started and admit is not None
                and [job.ids for job in jobs] == trace.inputs[:trace.split], "one initial run")
        trace.started = True
        engine = self._engine
        with patch.object(engine, "_decode_batch", trace.decode(engine._decode_batch)):
            if trace.arm == "B":
                served, trace.route = pair_first.run(engine, jobs, trace.admit(admit))
            else:
                served = super()._run_jobs(jobs, trace.admit(admit))
        require([j.ids for j in served] == trace.inputs and [j.tokens for j in served] == trace.native,
                "job order and native picks")
        return served


def _counts(engine):
    return {"calls": engine.prefill_batch_calls, "prompts": engine.prefill_batch_prompts,
            "rows": engine.prefill_batch_rows}


def _clean(engine):
    require(engine._free == list(range(16)) and not engine._kept and worker.JOINS.empty()
            and all(engine.L.llama_memory_seq_pos_max(engine.memory, seq) == -1 for seq in range(16)),
            "dirty engine or queue")


def wave(bridge, tokenizer, seed, arm, split, release):
    require(arm in ("A", "B", "AA") and (split, release) in CASES and seed in SEEDS, "workload")
    requests, inputs, _ = workload(tokenizer, seed, split)
    print(seed, split, release, arm, file=sys.stderr, flush=True)
    trace = Trace(requests, inputs, arm, split, release, set(bridge.eos_ids()))
    command = {"type": "generate_batch", "batch_id": _BATCH, "variant": "current_engine",
               "trace_prompt_identity": True, "requests": requests[:split]}
    engine = bridge._engine
    _clean(engine)
    before = _counts(engine)
    cancellations, pending = {}, set()
    with patch.object(bridge, "trace", trace), patch.object(worker, "_emit", trace.emit):
        worker._run_engine_batch(command, _NAME, tokenizer, bridge, cancellations, pending, threading.Lock())
    require(not cancellations and not pending, "unretired members")
    _clean(engine)
    return trace.report({k: v - before[k] for k, v in _counts(engine).items()}), trace.sent


def run(model, seed, order, cases=CASES):
    from ironmule import ggml_binary, ggml_engine
    from ironmule.gguf_tokenizer import GgufTokenizer

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" and os.environ.get("IRONMULE_GGML_GPU_LAYERS") == "0"
            and os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
            and not any(k.startswith("IRONMULE_MOE_") for k in os.environ), "CPU-only fixture")
    require(ggml_engine.GPU_LAYERS == "0", "cached GPU setting")
    native = ggml_binary.identity().get("sha256")
    require(isinstance(native, dict) and native.keys() == CPU_LIBS and
            all(isinstance(h, str) and len(h) == 64 and len(bytes.fromhex(h)) == 32
                for h in native.values()), "CPU registry")
    require(order in (("A", "B", "AA"), ("B", "A", "AA")), "order")
    with Path(model).open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == MODEL, "pinned 0.8B model")
    gate = {"sequences": {"sequences": 16}, "settings": {"flash_attn": True, "kv_unified": False}}
    with closing(GgufTokenizer(str(model))) as tokenizer, patch.object(worker, "THINKING", False), closing(
            _Bridge(str(model), tokenizer, speculate=False, gate=gate)) as bridge:
        engine = bridge._engine
        require(bridge.gguf_sha256 == MODEL and engine.gpu_layers == 0 and not engine.prefill_batch
                and not bridge._idle_thread and engine.recurrent and engine.seqs == 16, "private engine")
        engine.prefill_batch = True
        try:
            results = [[wave(bridge, tokenizer, seed, arm, split, release)
                        for arm in order] for split, release in cases]
            require(native == bridge.metadata()["ggml"]["trial_native"] == ggml_binary.identity().get("sha256"),
                    "CPU registry drift")
            return {"seed": seed, "model": MODEL, "native": native, "cases": results}
        finally:
            engine.prefill_batch = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    order = ("A", "B", "AA") if args.seed == SEEDS[0] else ("B", "A", "AA")
    result = run(args.model, args.seed, order)
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
