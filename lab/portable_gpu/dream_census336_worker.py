"""Cold CPU engine workload with inclusive graph traces and ordinary controls."""

import ctypes as C
import os
import resource
import sys
import time
import zlib
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_census336 as build
from . import dream_serving330_worker as previous
from .dream_match import need

clock = time.monotonic_ns
base = previous.base

CASES = (
    (55, 55),
    (26, 26),
    (55, 26),
    (149, 149),
    (55, 55),
    (61, 61),
    (26, 55),
    (24, 73),
    (55, 55, 26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    (55, 55),
    (149, 149),
    (39, 39),
    previous.MIX,
)
SPLIT = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9), (10, 11, 12), (13,))


class Node(C.Structure):
    _fields_ = [
        ("op", C.c_char_p),
        ("dtype", C.c_char_p),
        ("v", C.c_int64 * 13),
    ]


class Expert(C.Structure):
    _fields_ = [("v", C.c_int64 * 6)]


def library(stage):
    if stage == "stock":
        return None
    lib = previous.w.library()
    lib.im110_open.argtypes = [C.c_int, C.c_int, C.c_int]
    if stage != "parent":
        lib.im336_read.argtypes = [
            C.c_int,
            C.POINTER(C.POINTER(Node)),
            C.POINTER(C.POINTER(Expert)),
            C.POINTER(C.c_int),
        ]
        lib.im336_checkpoint.argtypes = [C.c_int]
        for k in ("im336_begin", "im336_close"):
            getattr(lib, k).argtypes = []
        need(lib.im336_close() == 0 and lib.im336_begin() == 1, "stale trace")
        need(lib.im336_begin() == 0 and lib.im336_close() == 1, "trace re-entry")
        need(lib.im336_checkpoint(0) == -1, "unclosed trace")
    return lib


def harvest(lib, t):
    p, q, num = C.POINTER(Node)(), C.POINTER(Expert)(), C.c_int()
    n = lib.im336_read(t, C.byref(p), C.byref(q), C.byref(num))
    need(0 < n <= 8192 and 0 < num.value <= 32768, "empty trace or overflow")
    return {
        "graph": [[p[i].op.decode(), p[i].dtype.decode(), *p[i].v] for i in range(n)],
        "pieces": [list(q[i].v) for i in range(num.value)],
    }


def exercise(e, ids, lib, observe):
    e._clear()
    jobs = [base.trace.gg.Job(x.copy(), 2) for x in ids]
    decode, inner = e._decode_batch, e.L.llama_decode
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    assigned = [ids[i] for i in order]
    calls, scores, events, windows = [], [], [], []

    def native(*args):
        thread = time.thread_time_ns()
        start = clock()
        rc = inner(*args)
        end = clock()
        retired = time.thread_time_ns()
        need(rc == 0, "native error")
        windows.append([start, end, thread, retired])
        return rc

    def step(batch, outputs, **options):
        enter = clock()
        indices = list(outputs)
        rows = int(batch.n_tokens)
        slots = [int(batch.seq_id[i][0]) for i in indices]
        need(
            options.get("notify") is None
            and len(set(slots)) == len(indices)
            and all(0 <= j < len(ids) for j in slots),
            "slot mismatch",
        )
        prefill = batch.pos[0] == 0
        if prefill:
            need(1 <= len(slots) <= 2 and 4 <= rows <= 512, "shape")
            expected = [(s, k, v) for s in slots for k, v in enumerate(assigned[s])]
        else:
            need(sorted(slots) == list(range(len(ids))), "partial decode")
            expected = [(s, len(assigned[s]), jobs[order[s]].tokens[0]) for s in slots]
        need(
            len(expected) == rows
            and all(
                batch.n_seq_id[i] == 1
                and batch.seq_id[i][0] == s
                and batch.pos[i] == k
                and batch.token[i] == token
                and bool(batch.logits[i]) == (i in indices)
                and (i in indices) == (not prefill or k + 1 == len(assigned[s]))
                for i, (s, k, token) in enumerate(expected)
            ),
            "wrong token, position, slot or output",
        )
        grouped = lib is not None and prefill and rows <= 128
        if grouped:
            need(lib.im110_open(2, rows, len(slots)) == 1, "stale parent gate")
        start = clock()
        picks = decode(batch, outputs, **options)
        stop = clock()
        need(len(windows) == 1, "missing or repeated decode")
        window = windows.pop()
        fence = [lib.im336_checkpoint(t) for t in (0, 1)] if observe else []
        ops = previous.harvest(lib) if grouped else []
        check = clock()
        scores.extend(previous.w.head.trial.logits(e, indices, picks))
        end = clock()
        events.append([prefill, rows, slots, list(picks)])
        calls.append(
            {
                "prefill": prefill,
                "rows": rows,
                "slots": slots,
                "marks": [enter, start, stop, check, end],
                "window": window,
                "fence": fence,
                "ops": ops,
            }
        )
        return picks

    if observe:
        need(lib.im336_begin() == 1, "trace did not open")
    with (
        patch.object(e, "_decode_batch", step),
        patch.object(e.L, "llama_decode", native),
    ):
        cpu = time.process_time_ns()
        start = clock()
        served = e.run(jobs, admit=None)
        stop = clock()
        retired = time.process_time_ns()
    if observe:
        need(lib.im336_close() == 1, "trace did not close")
    need(
        len(served) == len(jobs)
        and len(scores) == 2 * len(jobs)
        and sorted(s for c in calls[:-1] for s in c["slots"]) == list(range(len(jobs)))
        and all(c["prefill"] for c in calls[:-1])
        and not calls[-1]["prefill"]
        and not windows
        and all(
            j is served[i]
            and j.ids == ids[i]
            and j.reason == "length"
            and len(j.tokens) == 2
            and not j.reused
            for i, j in enumerate(jobs)
        ),
        "incomplete wave",
    )
    return {
        "mode": int(observe),
        "logits": sha(encode(scores)),
        "events": sha(encode(events)),
        "tokens": sha(encode([j.tokens for j in jobs])),
        "calls": calls,
        "order": order,
        "run": [start, stop],
        "process": [cpu, retired],
        "first": [j.first_ns for j in jobs],
        "finish": [j.finished_ns for j in jobs],
        "workers": [harvest(lib, t) for t in (0, 1)] if observe else [],
    }


def run(binary, stage, index):
    need(stage in ("stock", "checked", "parent", "timed"), "stage")
    need(0 <= index < len(SPLIT), "part")
    if stage in ("stock", "parent"):
        need(
            binary
            == (base.build.LIBS["ggml-cpu"] if stage == "stock" else build.PARENT_DSO),
            "bad reference",
        )
    model, identity = base.setup(binary)
    lib = library(stage)
    groups = []
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        need(
            e.n_vocab == 248320
            and not e._moe_ordered
            and e.settings["flash_attn"]
            and e.recurrent
            and not e.prefix_reuse
            and e._argmax_only is None,
            "backend",
        )
        e.prefill_batch = True
        for i in SPLIT[index]:
            sizes = CASES[i]
            seed = 33601 + 2 * i
            start = clock()
            ids = previous.prompts(tok, seed, sizes)
            end = clock()
            modes = (
                (0, 1, 0, 1, 0, 0) if stage == "timed" else (int(stage == "checked"),)
            )
            groups.append(
                {
                    "seed": seed,
                    "sizes": list(sizes),
                    "inputs": base.prior.panel.receipt(ids),
                    "preparation": [start, end],
                    "records": [exercise(e, ids, lib, bool(m)) for m in modes],
                }
            )
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    need(os.sched_getaffinity(0) == {0, 1}, "affinity changed")
    return {
        "groups": groups,
        "identity": identity,
        "stage": stage,
        "index": index,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    data = encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))) + b"\n"
    sys.stdout.buffer.write(zlib.compress(data, 3))
