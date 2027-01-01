"""Execution witnesses for the experimental graph. CPU only, one worker at a time."""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
import resource
import sys
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from ironmule import ggml_binary
from ironmule._experience_store import encode, sha
from ironmule.ggml_engine import GgmlEngine
from ironmule.ggml_recurrent import RecurrentPlan
from ironmule.gguf_tokenizer import GgufTokenizer

from . import recurrent_build as build
from . import recurrent_codegen as gen
from . import recurrent_panel as p
from . import recurrent_worker as worker

need = p.require
ORDERS = (("A", "B", "AA", "C", "D", "R"), ("B", "A", "AA", "D", "C", "R"))
VARIANTS = {"A": "baseline", "B": "both", "AA": "baseline", "C": "conv", "D": "delta", "R": "baseline"}
SEEDS = (2580173, 2580319)
DEPTH = 2
SLOTS = 4
LAYERS = 18
STATE_BYTES = 128 * 128 * 16 * 4
CONV_BYTES = 3 * (2048 + 2 * 16 * 128) * 4
DESIGN = {"slots": SLOTS, "threads": 2, "seq_ctx": 512, "max_rows": 64,
          "depth": DEPTH, "anchored": True, "match": 6}
PROBE = ((1, 1, 0), (2, 2, 1), (2, 3, 1), (2, 3, 2), (4, 4, 0), (2, 26, 0))


def tasks(i, label):
    need(type(i) is int and i in (0, 1) and label in VARIANTS, "native cases")
    rng = p.random.Random(SEEDS[i])
    first = []
    for j in range(8):
        base = p.dream_ready.task("repeat", j + i + 1, 26 if j == 3 else 55, 5)
        val = str(rng.randrange(31000, 49000))
        first.append(p.paired.Task("lookup-" + str(j), base.prompt.replace(base.expected, val), val, 12))
    long = p.paired._workload(SEEDS[i])[0][0]
    panel = [("pair", first[:2]), ("uneven", first[2:4]), ("four", first[4:]), ("copy_2", long)]
    return panel if label not in ("C", "D") else panel[:3]


def manifest():
    items = (*p.SOURCES, "ironmule/ggml_binary.py", "ironmule/_experience_store.py",
             "ironmule/performance_metrics.py", "lab/portable_gpu/recurrent_codegen.py",
             "lab/portable_gpu/recurrent_build.py", "lab/portable_gpu/recurrent_native.py",
             "lab/portable_gpu/recurrent_native_review.py", "lab/portable_gpu/recurrent_study.py",
             "lab/portable_gpu/recurrent_replay.py", "lab/portable_gpu/recurrent_review.py",
             "lab/portable_gpu/recurrent_assessment.py",
             "lab/portable_gpu/dream_native_cpu.py", "lab/portable_gpu/dream_restore146.py")
    return {
        "version": "recurrent-native/1", "model": p.trace.probe.MODEL,
        "sources": {name: sha((p.ROOT / name).read_bytes()) for name in items},
        "seeds": SEEDS, "variants": VARIANTS, "orders": ORDERS, "plan": DESIGN, "probes": PROBE,
        "panels": [{label: sha(encode([[key, [[t.key, t.prompt, t.expected, t.limit] for t in wave]]
                                         for key, wave in tasks(i, label)])) for label in order}
                   for i, order in enumerate(ORDERS)], **p.DENY,
    }


def expected(arm, depth, width, n):
    """Independent byte accounting for the fixed 24-layer 0.8B model only."""
    need(arm in gen.ARMS and all(type(v) is int for v in (depth, width, n))
         and depth in (0, DEPTH) and 1 <= width <= SLOTS and 1 <= n <= 512,
         "native geometry")
    protected = depth and 1 < n <= depth + 1
    k = 1 if not depth or (arm in ("both", "delta") and not protected) else 1 + depth
    conv = int(depth > 0 and (arm in ("baseline", "delta") or protected))
    copies = min(n, k) * width
    return [LAYERS * x for x in (1, n * width, width * k, copies, copies * STATE_BYTES,
                                  int(1 < n <= 3 and k != 3), int(n > 3 and k != 1),
                                  conv, conv * min(n, depth + 1) * width * CONV_BYTES)]


class Witness:
    def __init__(self, library, arm, depth):
        self.lib = C.CDLL(str(library))
        self.read = self.lib.im_snapshot_ops
        self.read.argtypes = [C.POINTER(C.c_uint64)]
        self.read.restype = None
        self.arm, self.depth = arm, depth
        self.buf = (C.c_uint64 * 9)()
        self.logs = []

    def drain(self):
        self.read(self.buf)
        return list(self.buf)

    def verify(self, width, n):
        got = self.drain()
        expected_ops = expected(self.arm, self.depth, width, n)
        need(got == expected_ops, f"operator dispatch {self.arm}/{width}/{n} {got} vs {expected_ops}")
        self.logs.append([width, n, got])


def observed(e, witness):
    ordinary = e._decode_batch

    def observe(batch, outputs, **kw):
        result = ordinary(batch, outputs, **kw)
        slots = [batch.seq_id[i][0] for i in range(batch.n_tokens)]
        counts = {slots.count(s) for s in set(slots)}
        need(len(counts) == 1, "irregular execution")
        witness.verify(len(set(slots)), counts.pop())
        return result

    return patch.object(e, "_decode_batch", observe)


def probe(e, witness):
    """Force valid rewinds at both edges and verify the continuation after each one."""
    out = []
    for width, n, rollback in PROBE:
        e._clear()
        witness.logs.clear()

        def feed(pos, count, value, width=width):
            rows = [(value + slot * 21 + j, pos + j, slot, True)
                    for slot in range(width) for j in range(count)]
            picks = e._decode(rows)
            hashes = []
            for j, k in enumerate(picks):
                ptr = e.L.llama_get_logits_ith(e.ctx, j)
                vec = e.np.ctypeslib.as_array(ptr, shape=(e.n_vocab,))
                need(e.np.isfinite(vec).all() and int(vec.argmax()) == k, "finite projection")
                hashes.append(sha(vec.tobytes()))
            need(len(rows) == len(hashes) and all(e.L.llama_memory_seq_pos_max(e.memory, slot) ==
                                                 pos + count - 1 for slot in range(width)), "state position")
            return hashes

        before = feed(0, n, 201)
        for slot in range(width):
            if rollback:
                need(e.L.llama_memory_seq_rm(e.memory, slot, n - rollback, -1)
                     and e.L.llama_memory_seq_pos_max(e.memory, slot) == n - rollback - 1, "rollback")
        after = feed(n - rollback, 1, 741)
        out.append({"shape": [width, n, rollback], "before": before, "after": after, "calls": list(witness.logs)})
    e._clear()
    return out


def hardware(model, receipt, arm):
    need(os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
         and os.environ.get("IRONMULE_PILOT") == "0" and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
         and os.environ.get("IRONMULE_GGML_GPU_LAYERS") == "0" and sorted(os.sched_getaffinity(0)) == [0, 1]
         and not any(k.startswith("IRONMULE_MOE_") for k in os.environ), "offline CPU")
    with model.open("rb") as f:
        need(hashlib.file_digest(f, "sha256").hexdigest() == p.trace.probe.MODEL, "model")
    got = ggml_binary.identity()["sha256"]
    need(got == {"llama_backend_init": receipt["arms"][arm]["llama"],
                 "ggml_backend_reg_count": build.native.LIBS["ggml"],
                 "ggml_init": build.native.LIBS["ggml-base"], "backend/CPU": receipt["observer"]["binary"]},
         "loaded graph")
    return got


def collect(model, libraries, pin, target, step, label):
    need(label in VARIANTS and step in (-1, 0, 1) and (step != -1 or label in ("A", "B", "C", "D")), "arm")
    raw = (libraries / "build.json").read_bytes()
    need(sha(raw) == pin, "external build pin")
    receipt = json.loads(raw)
    arm = VARIANTS[label]
    cpu = libraries / arm / "libggml-cpu.so.1"
    need(sha(cpu.read_bytes()) == receipt["observer"]["binary"], "observer")
    loaded = hardware(model, receipt, arm)
    depth = 0 if label == "R" else DEPTH
    verification = RecurrentPlan(depth, SLOTS, DESIGN["match"], anchored=True) if depth else None
    data = {"source": sha(encode(manifest())), "build": pin, "loaded": loaded, "step": step, "label": label,
            "created": time.time_ns(), "depth": depth, "weights": p.trace.probe.MODEL, **p.DENY}
    with target.open("xb") as file, closing(GgufTokenizer(str(model))) as tok, closing(GgmlEngine(
        str(model), threads=2, seqs=SLOTS, seq_ctx=DESIGN["seq_ctx"], max_rows=DESIGN["max_rows"],
        speculate=False, flash_attn=True, _recurrent_plan=verification,
    )) as e:
        e.prefill_batch = True
        worker.health(e, DESIGN, depth)
        need(e.n_vocab == 248320, "vocabulary")
        witness = Witness(cpu, arm, depth)
        witness.drain()
        data["bound"] = e.kv_cell_bytes() * e.seq_ctx * e.seqs
        with observed(e, witness):
            if step == -1:
                data["checks"] = probe(e, witness)
            else:
                data["waves"] = []
                for key, group in tasks(step, label):
                    witness.logs.clear()
                    trial = worker.wave(e, tok, group, 0)
                    data["waves"].append({"key": key, "trace": trial, "native": list(witness.logs)})
                    worker.health(e, DESIGN, depth)
                    print(step, label, key, len(trial["calls"]), round(trial["elapsed"] / 1e9, 3), flush=True)
        worker.health(e, DESIGN, depth)
        need(not any(witness.drain()) and hardware(model, receipt, arm) == loaded, "residual activity")
        data["ended"] = time.time_ns()
        data["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        file.write(encode(data))
        file.flush()
        os.fsync(file.fileno())


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
