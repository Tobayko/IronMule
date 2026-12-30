"""Fresh inputs. A single target pair and a frozen CPU-only implementation."""

import ctypes as C
import resource
import sys
import time
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_inner105_family as family
from . import dream_inner105_profile as base
from .dream_match import need

TESTS = ((10561, 55, 0), (10567, 53, 0), (10571, 61, 0), (10573, 55, 10))
ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))
CLOCKS = (
    "calls",
    "changed",
    "verified",
    "mismatch",
    "fallback",
    "ns",
    "values",
    "nonfinite",
)
clock = base.clock


class Stats(C.Structure):
    _fields_ = [(s, C.c_int64) for s in CLOCKS]


def controller():
    lib = C.CDLL("/libexec/libggml-cpu.so.1")
    lib.im105_begin.argtypes = [C.c_int]
    lib.im105_begin.restype = C.c_int
    lib.im105_end.argtypes = []
    lib.im105_end.restype = C.POINTER(Stats)
    return lib


def counters(ptr):
    return [{k: int(getattr(ptr[i], k)) for k in CLOCKS} for i in range(2)]


def logits(e, indices, picks):
    result = []
    for i, token in zip(indices, picks, strict=True):
        ptr = e.L.llama_get_logits_ith(e.ctx, i)
        need(bool(ptr), "missing output")
        values = e.np.ctypeslib.as_array(ptr, shape=(e.n_vocab,))
        need(
            e.np.isfinite(values).all() and int(values.argmax()) == token,
            "inconsistent greedy token",
        )
        result.append(sha(values.tobytes()))
    return result


def wave(e, ids, test, arm, lib, quality):
    _, length, initial = test
    e._clear()
    base.prior.old.check(e)
    jobs = [base.trace.gg.Job(x.copy(), 12) for x in ids]
    target = [14, 15] if initial else [0, 1]
    original = e._decode_batch
    release = None
    observed = []
    events = []
    scores = []

    def admit(room):
        nonlocal release
        if release is not None or not any(j.first_ns for j in jobs[:initial]):
            return []
        need(
            room >= 6
            and all(j.first_ns and len(j.tokens) == 1 for j in jobs[:initial]),
            "admission changed",
        )
        release = clock()
        return jobs[initial:]

    def invoke(b, outputs, **options):
        indices = list(outputs)
        slots = [int(b.seq_id[i][0]) for i in indices]
        active = b.pos[0] == 0 and slots == target
        if active:
            index = [13, 15] if initial else [0, 1]
            need(
                not observed
                and b.n_tokens == length * 2
                and indices == [length - 1, length * 2 - 1]
                and all(
                    b.n_seq_id[i] == 1
                    and b.pos[i] == i % length
                    and b.seq_id[i][0] == target[i // length]
                    and b.token[i] == ids[index[i // length]][i % length]
                    for i in range(b.n_tokens)
                ),
                "wrong pair",
            )
            if lib is not None:
                mode = 3 if arm == "verify" else 2 if arm == "B" else 1
                need(lib.im105_begin(mode) == 1, "stale mode")
            cpu = time.process_time_ns()
            t = clock()
        picks = original(b, outputs, **options)
        if active:
            end = clock()
            delta = time.process_time_ns() - cpu
            stats = counters(lib.im105_end()) if lib is not None else []
            observed.append(
                {
                    "ns": end - t,
                    "process_ns": delta,
                    "workers": stats,
                    "ordinal": len(events),
                }
            )
        if quality:
            scores.extend(logits(e, indices, picks))
        events.append([int(b.n_tokens), slots, list(picks)])
        return picks

    with patch.object(e, "_decode_batch", invoke):
        start = clock()
        served = e.run(
            jobs[:initial] if initial else jobs, admit=admit if initial else None
        )
        stop = clock()
    base.prior.old.check(e)
    need(
        len(observed) == 1
        and len(events) == (24 if initial else 12)
        and (release is not None) == bool(initial)
        and len(served) == len(jobs)
        and len(scores) == (len(ids) * 12 if quality else 0),
        "missing pair or output",
    )
    origin = [release if initial and j >= initial else start for j in range(len(jobs))]
    for j, item in enumerate(jobs):
        need(
            item is served[j]
            and item.ids == ids[j]
            and not item.reused
            and item.reason == "length"
            and len(item.tokens) == 12
            and origin[j] < item.first_ns < item.finished_ns < stop,
            "job mismatch",
        )
    return {
        "case": list(test),
        "arm": arm,
        "inputs": sha(encode(base.prior.panel.receipt(ids))),
        "events": sha(encode(events)),
        "sequences": sha(encode([x.tokens for x in jobs])),
        "logits": sha(encode(scores)) if quality else None,
        "pair": observed[0],
        "wave_ns": stop - start,
        "release_ns": release - start if initial else None,
        "requests": [
            [j.first_ns - o, j.finished_ns - o]
            for j, o in zip(jobs, origin, strict=True)
        ],
    }


def run(binary, stage):
    need(stage in ("stock", "checked", "exact", "timed"), "unknown phase")
    model, identity = base.setup(binary)
    if stage == "stock":
        need(binary == base.build.LIBS["ggml-cpu"], "stock mismatch")
    lib = None if stage == "stock" else controller()
    records = []
    schedule = {
        "stock": ["stock"],
        "checked": ["verify"],
        "exact": ["A", "B"],
        "timed": [a for order in ORDERS for a in order],
    }[stage]
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        e.prefill_batch = True
        need(
            e.n_vocab == 248320 and not e._moe_ordered and e.settings["flash_attn"],
            "backend mismatch",
        )
        for test in TESTS:
            seed, width, initial = test
            jobs = base.inputs(tok, seed) if initial else family.pair(tok, seed, width)
            for arm in schedule:
                records.append(wave(e, jobs, test, arm, lib, stage != "timed"))
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    return {
        "identity": identity,
        "stage": stage,
        "records": records,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2])).decode())
