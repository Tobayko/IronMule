"""Observe native waits in the four-block CPU harness. Never enable service mode."""

import ctypes as C
import os
import resource
import sys
import time
import zlib
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_equal428_worker as base
from . import dream_ledger450_trace as hooks
from .dream_match import need

TECH = ((55, 55), (55, 26), (149, 149))
PIN = {
    "stock": "639ca2fdabdfa57088a4bd0f3cd23f1ad1e2be864142ae53c979b7b4a2bda72a",
    "baseline": "5994aa7a61a587fa25142d4bc7c5f828a21da32aa08edc127c2acc66d3e5bd42",
    "checked": "58e37bc49c644d39ecfa860dd13c18741b5525b53e8942486679f63b0f8ffb87",
    "observer": "a22a99724536ae52ac717ef2aaed0317f2731fec351b4bbed43b3618bd454079",
}
CLOCK = time.monotonic_ns


class Node(C.Structure):
    _fields_ = [("op", C.c_char_p), ("kind", C.c_char_p), ("v", C.c_int64 * 12)]


class Edge(C.Structure):
    _fields_ = [("v", C.c_int64 * 6)]


def pointers():
    return C.POINTER(Node)(), C.POINTER(Edge)(), C.c_int()


def prepare(d):
    need(C.sizeof(Node) == 112 and C.sizeof(Edge) == 48, "observer layout")
    d.im450_read.argtypes = [
        C.c_int,
        C.POINTER(C.POINTER(Node)),
        C.POINTER(C.POINTER(Edge)),
        C.POINTER(C.c_int),
    ]
    d.im450_read.restype = C.c_int
    for name in ("im450_begin", "im450_close"):
        entry = getattr(d, name)
        entry.argtypes = []
        entry.restype = C.c_int
    ptr = tuple(C.byref(item) for item in pointers())
    status = [
        d.im450_close(),
        d.im450_begin(),
        d.im450_begin(),
        d.im450_read(0, *ptr),
        d.im450_close(),
        d.im450_close(),
        d.im450_read(-1, *ptr),
        d.im450_read(2, *ptr),
    ]
    for i in range(3):
        q = list(ptr)
        q[i] = None
        status.append(d.im450_read(1, *q))
    status.extend(d.im450_read(t, *ptr) for t in (0, 1))
    need(
        status == [0, 1, 0, -1, 1, 0, -1, -1, -1, -1, -1, 0, 0],
        "unsupported trace call",
    )
    return status


def collect(d, t, observed):
    p, q, num = pointers()
    count = d.im450_read(t, C.byref(p), C.byref(q), C.byref(num))
    if not observed:
        need(count == num.value == 0, "disabled observer recorded work")
        return None
    need(
        0 < count <= hooks.NODES and 0 < num.value <= hooks.FENCES,
        "missing trace or capacity",
    )
    return {
        "graph": [
            [p[j].op.decode("ascii"), p[j].kind.decode("ascii"), *p[j].v]
            for j in range(count)
        ],
        "edges": [list(q[j].v) for j in range(num.value)],
    }


def transaction(e, d, s, ids, mode, buffers, instrumented, observe):
    need(instrumented or not observe, "observer unavailable")
    if instrumented:
        # Clear prior traces before each disabled and each enabled run alike.
        need(d.im450_begin() == 1, "stale worker state")
        if not observe:
            need(d.im450_close() == 1, "cannot disarm")
    begin = CLOCK()
    trial, extra = base.invoke(e, d, s, ids, mode, buffers)
    end = CLOCK()
    if observe:
        need(d.im450_close() == 1, "unfinished worker")
    timeline = [collect(d, t, observe) for t in range(2)] if instrumented else []
    return {
        "record": {"trial": trial, "extra": extra, "span": [begin, end]},
        "timeline": timeline,
    }


def prompts(tok, i, sizes):
    result = []
    for j, n in enumerate(sizes):
        code = 450712 + 23 * i + j
        lines = [
            f"Record {code} at station {j} needs a new inspection after {(i + 7 * k) % 127} days. Compute the next day and check checkpoint {k}."
            for k in range(16)
        ]
        result.append(tok.encode(" ".join(lines), add_special_tokens=False)[:n])
    return result


def panel(binary, stage, index, cases, case_ids, recipe, inputs, instrumented):
    model, identity = base.base.setup(binary)
    d, s = base.libraries("stock" if stage == "stock" else "exact")
    diagnostics = prepare(d) if instrumented else []
    panels = []
    with (
        base.base.closing(base.base.trace.GgufTokenizer(str(model))) as tok,
        base.base.engine(model) as e,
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
        for i in case_ids:
            sizes = cases[i]
            ids = inputs(tok, i, sizes)
            need(
                tuple(map(len, ids)) == sizes and len(set(map(tuple, ids))) == len(ids),
                "input mismatch",
            )
            buffers = base.Buffers(len(ids))
            events = [
                transaction(e, d, s, ids, mode, buffers, instrumented, on)
                for mode, on in recipe(i)
            ]
            panels.append(
                {
                    "case": i,
                    "inputs": base.base.prior.panel.receipt(ids),
                    "records": events,
                }
            )
    with patch.object(base.base.trace, "LIBS", identity["native"]):
        base.base.trace.loaded(base.base.trace.gg.bindings())
    need(os.sched_getaffinity(0) == {0, 1}, "changed affinity")
    return {
        "identity": identity,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "stage": stage,
        "index": index,
        "panels": panels,
        "diagnostics": diagnostics,
    }


def run(binary, stage, index):
    need(stage in PIN and binary == PIN[stage] and index == 0, "wrong technical study")
    recipe = {
        "stock": [("off", False)],
        "baseline": [("capture", False), ("both", False), ("bundle", False)],
        "checked": [("both", True), ("bundle", True), ("both", False)],
        "observer": [
            ("bundle", False),
            ("both", True),
            ("bundle", True),
            ("both", False),
        ],
    }
    return panel(
        binary,
        stage,
        index,
        TECH,
        range(len(TECH)),
        lambda _: recipe[stage],
        prompts,
        stage in ("checked", "observer"),
    )


def emit(row):
    raw = encode(row) + b"\n"
    need(len(raw) < 64 << 20, "raw limit")
    packet = zlib.compress(raw, 6)
    need(len(packet) < 8 << 20, "capture overflow")
    sys.stdout.buffer.write(packet)


if __name__ == "__main__":
    emit(run(sys.argv[1], sys.argv[2], int(sys.argv[3])))
