"""One fixed-order CPU diagnostic of the 55/55 prefill, on a fresh 10+6 panel."""

import ctypes as C
import os
import resource
import sys
import time
from contextlib import closing
from pathlib import Path
from statistics import median
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_native_cpu as build
from . import dream_order104_worker as prior
from .dream_match import need

clock = time.monotonic_ns
trace = prior.trace
SEEDS = (10511, 10513, 10517)
TARGET = [14, 15]


class Node(C.Structure):
    _fields_ = [("op", C.c_char_p), ("dtype", C.c_char_p)] + [
        (s, C.c_int64) for s in ("k", "m", "n", "fused", "ns", "tokens")
    ]


def source(raw):
    text = build.profile_source(raw).decode()
    text = build.inject(text, "k,m,n,fused,ns;", "k,m,n,fused,ns,tokens;")
    return build.inject(
        text, "node->ne[1],n_fused,elapsed", "node->ne[1],n_fused,elapsed,node->ne[2]"
    ).encode()


def setup(binary):
    need(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and not os.getenv("RUNPOD_API_KEY"),
        "CPU only",
    )
    os.sched_setaffinity(0, {0, 1})
    model = Path("/model")
    trace.data.validate(model)
    lib = trace.gg.bindings()
    # Check every loaded path, including the candidate, before any computation.
    with patch.object(trace, "LIBS", {**trace.LIBS, "libggml-cpu": binary}):
        trace.loaded(lib)
        identity = prior.panel.identity()
    need(
        identity["affinity"] == [0, 1] and identity["gpu"] is False, "thread assignment"
    )
    return model, identity


def engine(model):
    return closing(
        trace.gg.GgmlEngine(
            str(model),
            seqs=16,
            seq_ctx=1024,
            threads=2,
            speculate=False,
            kv_unified=False,
            flash_attn=True,
            kernel_mask=False,
        )
    )


def inputs(tok, seed):
    s = prior.panel.strategy_probe
    ids = s._prompts(tok, 16, True, seed, modern=True)
    jobs = [ids[i] for i in s._INTERLEAVE]
    need(
        tuple(map(len, jobs)) == prior.panel.LENGTHS
        and len(set(map(tuple, jobs))) == 16,
        "wrong inputs",
    )
    return jobs


def summarize(buf, count):
    need(0 < count <= 8192, "missing native profile")
    stats = {}
    for i in range(count):
        v = buf[i]
        key = (v.op.decode(), v.dtype.decode(), v.k, v.m, v.n, v.tokens, v.fused)
        need(v.ns >= 0, "clock")
        item = stats.setdefault(key, [0, 0])
        item[0] += 1
        item[1] += v.ns
    return [[*k, *v] for k, v in sorted(stats.items())]


def observe(e, jobs, lib):
    # The intervals are nested. The one-thread graph clock includes barriers.
    # Process CPU time is recorded separately and never added to elapsed time.
    groups = []
    calls = []
    graph = []
    original = e._decode_batch
    group = e._group_prefill
    native = e.L.llama_decode
    marks = []

    def invoke(*args):
        start = clock()
        rc = native(*args)
        marks.append([start, clock()])
        return rc

    def batch(b, outputs, **options):
        slots = [int(b.seq_id[i][0]) for i in outputs]
        active = b.pos[0] == 0 and b.n_tokens == 110 and slots == TARGET
        if active:
            lib.im_begin()
        before = time.process_time_ns()
        start = clock()
        picks = original(b, outputs, **options)
        stop = clock()
        cpu = time.process_time_ns() - before
        need(len(marks) == 1, "retry or missing native call")
        a, z = marks.pop()
        need(start < a < z < stop, "non-nested backend")
        calls.append([start, stop, a, z, cpu])
        if active:
            ptr = C.POINTER(Node)()
            count = lib.im_end(C.byref(ptr))
            graph.append((len(calls) - 1, ptr, count))
        return picks

    def rectangle(items):
        first = len(calls)
        t = clock()
        result = group(items)
        end = clock()
        need(len(calls) == first + 1, "unexpected prefill")
        groups.append([first, t, end])
        return result

    with (
        patch.object(e, "_decode_batch", batch),
        patch.object(e, "_group_prefill", rectangle),
        patch.object(e.L, "llama_decode", invoke),
    ):
        row = prior.wave(e, jobs, 0)
    need(
        len(graph) == 1 and len(calls) == len(row["calls"]) == 24,
        "wrong graph coverage",
    )
    idx, ptr, count = graph[0]
    need(
        idx == 7
        and row["calls"][idx]["slots"] == TARGET
        and row["release"] < row["calls"][idx]["start"],
        "wrong target",
    )
    # The buffer remains valid until the next im_begin().
    nodes = summarize(ptr, count)
    for frame, call in zip(calls, row["calls"], strict=True):
        t, z = frame[:2]
        need(z - t <= call["stop"] - call["start"], "outer clock")
    origin = calls[0][0]
    return {
        "wave": row,
        "target": idx,
        "nodes": nodes,
        "batches": [
            [a - origin, b - origin, c - origin, d - origin, p]
            for a, b, c, d, p in calls
        ],
        "groups": [[i, a - origin, b - origin] for i, a, b in groups],
    }


def account(record):
    w = record["wave"]
    idx = record["target"]
    batch = record["batches"]
    need(
        len(batch) == len(w["calls"]) == 24
        and idx == 7
        and w["calls"][idx]["slots"] == TARGET,
        "batch census",
    )
    spans = {"early_prefill": 0, "other_late_prefill": 0, "decode": 0}
    last = None
    for i, (start, end, a, b, cpu) in enumerate(batch):
        need(
            start < a < b < end and cpu > 0 and (last is None or start > last),
            "batch boundary",
        )
        last = end
        need(w["calls"][i]["kind"] == ("P" if i < 12 else "D"), "wrong phase")
        if i != idx:
            key = (
                "early_prefill"
                if i < 7
                else "other_late_prefill"
                if i < 12
                else "decode"
            )
            spans[key] += end - start
    t, z, a, b, cpu = batch[idx]
    group = {i: (u, v) for i, u, v in record["groups"]}
    need(len(group) == len(record["groups"]) and idx in group, "missing rectangle")
    start, end = group[idx]
    need(batch[idx - 1][1] < start < t < z < end < batch[idx + 1][0], "overlap")
    ops = {}
    for op, dtype, k, m, n, tokens, fused, count, ns in record["nodes"]:
        need(type(ns) is int and ns >= 0 and count >= 1, "bad duration")
        key = f"{op}/{dtype}/{k}/{m}/{n}/{tokens}"
        ops[key] = ops.get(key, 0) + ns
    spans.update(
        rectangle_glue=(end - start) - (z - t),
        selection_and_wrappers=(z - t) - (b - a),
        native_other=b - a - sum(ops.values()),
        operators=sum(ops.values()),
    )
    spans["outside"] = w["end"] - sum(spans.values())
    need(min(spans.values()) >= 0 and 0 < sum(ops.values()) <= b - a, "double counting")
    return {
        "wave_ns": w["end"],
        "pair_ns": end - start,
        "process_batch_ns": cpu,
        "parts": spans,
        "ops": ops,
        "preparation_ns": t - start,
        "after_native_ns": z - b,
    }


def diagnose(records):
    need([r["seed"] for r in records] == list(SEEDS), "not the fixed training panel")
    clocks = [account(r) for r in records]
    leaders = [max(c["ops"], key=c["ops"].get) for c in clocks]
    leader = leaders[0] if len(set(leaders)) == 1 else None
    ratios = {}
    if leader:
        for unit in ("wave_ns", "pair_ns"):
            shares = [c["ops"][leader] / c[unit] for c in clocks]
            ratios[unit] = {
                "fractions": shares,
                "median": median(shares),
                "max_saved_fraction": max(shares),
                "double_speed_scenario": median(shares) / 2,
            }
    return {
        "clocks": clocks,
        "dominant": leader,
        "fixed_other_work": ratios,
        "permit_serving": False,
        "gpu_effect": None,
    }


def measure(binary):
    model, identity = setup(binary)
    impl = C.CDLL("/libexec/libggml-cpu.so.1")
    impl.im_begin.argtypes = []
    impl.im_begin.restype = None
    impl.im_end.argtypes = [C.POINTER(C.POINTER(Node))]
    impl.im_end.restype = C.c_int
    records = []
    with closing(trace.GgufTokenizer(str(model))) as tok, engine(model) as e:
        e.prefill_batch = True
        prior.old.check(e)
        for seed in SEEDS:
            t = clock()
            jobs = inputs(tok, seed)
            tokenization = clock() - t
            records.append(
                {
                    "seed": seed,
                    "tokenization_ns": tokenization,
                    "inputs": prior.panel.receipt(jobs),
                    **observe(e, jobs, impl),
                }
            )
        prior.old.check(e)
    with patch.object(trace, "LIBS", identity["native"]):
        trace.loaded(trace.gg.bindings())
    return {
        "identity": identity,
        "records": records,
        "diagnosis": diagnose(records),
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    print(encode(measure(sys.argv[1])).decode())
