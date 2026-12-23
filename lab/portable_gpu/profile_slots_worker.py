"""Private 16-stream CPU experiment. No HTTP, device, model selection or serving authority."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha
from ironmule_product import worker

from . import pair_first, paired_35b, paired_watch, profile_slots
from .pair_first_worker import CPU_LIBS, MODEL
from .profile_slots import require


def runs(slots):
    require(slots and sorted(set(slots)) == slots, "unordered or duplicate slots")
    groups = []
    for slot in slots:
        if not groups or slot != groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(slot)
    return groups


class NativeSplits:
    """Keep only integer shapes from successful native calls. Discard all token and pointer logs."""

    def __init__(self):
        self.parts = None

    def begin(self):
        require(self.parts is None, "overlapping decode calls")
        self.parts = []
        self.pending = None
        self.error = False

    def log(self, level, msg, data):
        if self.parts is None or not msg:
            return
        try:
            if msg == b"ubatch_add: added ubatch to split:\n":
                if self.pending is not None:
                    self.error = True
                self.pending = {}
            elif self.pending is not None:
                match = re.fullmatch(rb"ubatch_print: +(n_tokens|n_seq_tokens|n_seqs|n_seqs_unq) += ([0-9]+)\n", msg)
                if match:
                    field, count = match.groups()
                    if field in self.pending:
                        self.error = True
                    self.pending[field] = int(count)
                elif ids := re.fullmatch(rb"ubatch_print: +seq_id_unq += \[ ((?:[0-9]+ )+)\]\n", msg):
                    self.parts.append((self.pending, list(map(int, ids[1].split()))))
                    self.pending = None
        except (ValueError, TypeError, OverflowError):
            self.error = True

    def end(self, expected, width):
        parts, self.parts = self.parts, None
        require(not self.error and self.pending is None and len(parts) == len(expected), "split trace")
        for (fields, seqs), group in zip(parts, expected, strict=True):
            require(seqs == group and fields == {
                b"n_tokens": len(group) * width, b"n_seq_tokens": width,
                b"n_seqs": len(group), b"n_seqs_unq": len(group),
            }, "native split geometry")
        return [seqs for _, seqs in parts]


@contextmanager
def _logger(lib, debug):
    if not debug:
        yield None
        return
    trace = NativeSplits()
    prior, data = lib.llama_log_callback(), ctypes.c_void_p()
    lib.llama_log_get(ctypes.byref(prior), ctypes.byref(data))
    callback = lib.llama_log_callback(trace.log)
    lib.llama_log_set(callback, None)
    try:
        yield trace
    finally:
        lib.llama_log_set(prior, data)


def _empty(engine):
    return all(engine.L.llama_memory_seq_pos_max(engine.memory, n) == -1 for n in range(16))


def _place(engine, fresh, jobs, plan):
    # At the prefill boundary all claims are complete and no KV has been written.
    require(len(jobs) == len(fresh) == 16 and len({id(j) for j in jobs}) == 16
            and not engine._free and not engine._kept and _empty(engine), "not an empty full wave")
    queue = sorted(jobs, key=lambda j: len(j.ids))
    require(all(slot == i and keep == 0 and job is queue[i] and pair_first._cold(job)
                and job.cancelled is None and job.limit == paired_35b.MAX_TOKENS
                for i, (slot, job, keep) in enumerate(fresh)), "noncanonical claims")
    lengths = [len(j.ids) for j in queue]
    slots = tuple(range(16)) if plan is None else plan.assign(lengths)
    require(sorted(slots) == list(range(16)) and all(
        lengths[i] != lengths[i - 1] or slots[i] == slots[i - 1] + 1 for i in range(1, 16)
    ), "broken prefill rectangle")
    # Keep the original list (including its use by exception cleanup).
    fresh[:] = [(slots[i], j, keep) for i, (_, j, keep) in enumerate(fresh)]
    return dict(zip(slots, queue, strict=True))


class Capture:
    def __init__(self, engine, jobs, plan, trace):
        self.engine, self.jobs, self.plan, self.trace = engine, jobs, plan, trace
        self.groups, self.decode = engine._prefill_groups, engine._decode_batch
        self.mapping = {}
        self.initial, self.steps, self.picks = [], [], {}
        self.decode_ns = 0

    def assign(self, fresh):
        require(not self.mapping, "second admission")
        self.mapping = _place(self.engine, fresh, self.jobs, self.plan)
        return self.groups(fresh)

    def call(self, batch, outputs, **options):
        count = int(batch.n_tokens)
        require(outputs and count % len(outputs) == 0 and self.mapping, "native rows")
        width = count // len(outputs)
        ids = [int(batch.seq_id[i][0]) for i in outputs]
        expected = runs(ids)
        if self.trace:
            require(outputs == list(range(width - 1, count, width)), "output positions")
            for column, slot in enumerate(ids):
                job = self.mapping[slot]
                positions = range(column * width, (column + 1) * width)
                if width == 1:
                    require(slot in self.picks and job.tokens == self.picks[slot]
                            and not job.reason, "orphan decode")
                    tokens, pos = job.tokens[-1:], len(job.ids) + len(job.tokens) - 1
                else:
                    require(slot not in self.picks, "repeated prompt")
                    tokens, pos = job.ids, 0
                require(len(tokens) == width and all(
                    batch.n_seq_id[i] == 1 and batch.seq_id[i][0] == slot and batch.pos[i] == pos + j
                    and batch.token[i] == tokens[j] and bool(batch.logits[i]) == (i in outputs)
                    for j, i in enumerate(positions)
                ), "native slot contents")
            self.trace.begin()
        start = time.monotonic_ns()
        picks = self.decode(batch, outputs, **options)
        elapsed = time.monotonic_ns() - start
        require(len(picks) == len(ids), "incomplete native outputs")
        if self.trace:
            actual = self.trace.end(expected, width)
            for slot, token in zip(ids, picks, strict=True):
                self.picks.setdefault(slot, []).append(token)
        else:
            actual = None
        if width == 1:
            self.steps.append({"slots": ids, "native": actual})
            self.decode_ns += elapsed
        else:
            require(len(ids) <= 2 and not self.steps and len(expected) == 1, "invalid prefill")
            self.initial.append((ids, width))
        return picks


def _counts(engine):
    return (engine.prefill_batch_calls, engine.prefill_batch_prompts, engine.prefill_batch_rows)


def _wave(engine, tokenizer, tasks, prompts, plan, trace):
    from ironmule.ggml_engine import Job

    require(pair_first._compatible(engine) and _empty(engine) and engine.gpu_layers == 0
            and engine.collective is None and engine._argmax_only is None
            and engine.seq_ctx >= sum(map(len, prompts)) and not engine.speculate, "CPU state")
    emitted = [[] for _ in prompts]
    jobs = [Job(list(ids), task.limit, emit=out.append)
            for ids, task, out in zip(prompts, tasks, emitted, strict=True)]
    capture = Capture(engine, jobs, plan, trace)
    before = _counts(engine)
    with patch.object(engine, "_prefill_groups", capture.assign), patch.object(engine, "_decode_batch", capture.call):
        start = time.monotonic_ns()
        served = engine.run(jobs)
        elapsed = time.monotonic_ns() - start
    require(all(a is b for a, b in zip(jobs, served, strict=True)) and _empty(engine)
            and pair_first._compatible(engine) and not engine.compact_rows and not engine.full_fallback_rows,
            "served order or cleanup")
    counts = [a - b for a, b in zip(_counts(engine), before, strict=True)]
    pairs = [width for width, n in Counter(map(len, prompts)).items() for _ in range(n // 2)]
    require(counts == [len(pairs), 2 * len(pairs), 2 * sum(pairs)], "paired prefill counts")
    ids = {id(j): i for i, j in enumerate(jobs)}
    order = [[ids[id(capture.mapping[s])] for s in slots] for slots, _ in capture.initial]
    require(sorted(i for row in order for i in row) == list(range(16)), "prompt coverage")
    by_job = {id(j): s for s, j in capture.mapping.items()}
    result = []
    for job, prompt, output, task in zip(jobs, prompts, emitted, tasks, strict=True):
        slot = by_job[id(job)]
        require(output and job.ids == prompt and job.tokens == output and job.reason == "eos"
                and engine.eog(output[-1]) and not any(map(engine.eog, output[:-1]))
                and (not trace or capture.picks[slot] == output), "token delivery")
        answer = tokenizer.decode(output[:-1])
        require(start < job.first_ns <= job.finished_ns <= start + elapsed, "request clocks")
        result.append({"slot": slot, "prompt": sha(encode(prompt)), "length": len(prompt), "tokens": output,
                       "answer": sha(answer.encode()), "correct": task.grade(answer), "stop": job.reason})
    steps = capture.steps
    require(len(steps) == max(len(j.tokens) for j in jobs) - 1, "decode steps")
    for step, row in enumerate(steps, 1):
        require(row["slots"] == sorted(r["slot"] for r in result if len(r["tokens"]) > step), "decode membership")
    timing = {} if trace else {"elapsed_ns": elapsed, "decode_ns": capture.decode_ns,
                                "first_ns": [j.first_ns - start for j in jobs],
                                "finished_ns": [j.finished_ns - start for j in jobs]}
    return {"requests": result, "steps": steps, "prefill": order, "counters": counts, **timing}


def run(model, archive, debug):
    from ironmule import ggml_binary, ggml_engine
    from ironmule.gguf_tokenizer import GgufTokenizer

    require(type(debug) is bool and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" and ggml_engine.GPU_LAYERS == "0"
            and os.environ.get("IRONMULE_PILOT") == "0" and os.environ.get("IRONMULE_W4") == "0"
            and os.environ.get("IRONMULE_KG") == "0" and not os.getenv("IRONMULE_KG_LIB")
            and os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1" and not ggml_engine.TRACE
            and os.environ.get("LLAMA_BATCH_DEBUG") == str(int(debug))
            and not any(k.startswith("IRONMULE_MOE_") for k in os.environ), "CPU-only mode")
    raw, records = profile_slots.controls(archive)
    plan = profile_slots.learn(records)
    require(plan is not None, "no move")
    with model.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == MODEL, "pinned 0.8B model")
    lib = ggml_engine.bindings()
    native = ggml_binary.identity()["sha256"]
    require(native.keys() == CPU_LIBS, "unexpected library")
    result = {"training": raw, "controls": sha(encode(records)), "model": MODEL, "native": native,
              "length": plan.length, "right": plan.right, "diagnostic": debug, "periods": [],
              "gpu_runs": 0, "g2": False, "serving_authorized": False}
    with _logger(lib, debug) as trace, closing(GgufTokenizer(str(model))) as tok, patch.object(
            worker, "THINKING", False), closing(ggml_engine.GgmlEngine(
                str(model), speculate=False, seqs=16, seq_ctx=1024, flash_attn=True, kv_unified=False)) as engine:
        require(engine.recurrent and not engine.prefill_batch, "recurrent CPU fixture")
        # Paired prefills are normally a GPU option. Explicit lab override, with CPU layers unchanged.
        with patch.object(engine, "prefill_batch", True):
            for seed in paired_35b.SEEDS:
                tasks = paired_35b._workload(seed)[1][0]
                prompts = [worker._render(tok, [{"role": "user", "content": t.prompt}]) for t in tasks]
                require(len(prompts) == len({tuple(p) for p in prompts}) == 16, "16 distinct prompts")
                for order in paired_watch.ORDERS:
                    period = {"seed": seed, "order": list(order), "arms": {}}
                    result["periods"].append(period)
                    for arm in order:
                        print(seed, order[0], arm, flush=True, file=sys.stderr)
                        period["arms"][arm] = _wave(engine, tok, tasks, prompts, plan if arm == "B" else None, trace)
        require(native == ggml_binary.identity()["sha256"], "native library drift")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.archive, args.diagnose), sort_keys=True, allow_nan=False))
