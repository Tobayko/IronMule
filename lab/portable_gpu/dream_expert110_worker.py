"""Synchronous CPU excerpt only. No imports from the optimizer or deployment state."""

import ctypes as C
import resource
import sys
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_head107_worker as head
from .dream_match import need

base = head.base
PROFILES = ((11003, 2, 55), (11007, 2, 43), (11009, 2, 63))


def library():
    lib = C.CDLL("/libexec/libggml-cpu.so.1")
    lib.im110_open.argtypes = [C.c_int, C.c_int]
    lib.im110_open.restype = C.c_int
    lib.im110_close.argtypes = [C.POINTER(C.c_int64)]
    lib.im110_close.restype = C.c_int
    return lib


def read_trace(lib):
    buf = (C.c_int64 * (2 * 8 * 134))()
    need(lib.im110_close(buf) == 8, "missing expert execution")
    result = []
    for i in range(8):

        def sample(j, i=i):
            off = (j * 8 + i) * 134
            return list(buf[off : off + 5]), list(buf[off + 5 : off + 134])

        a, count = sample(0)
        b, other = sample(1)
        need(count == other, "routing disagreement")
        result.append(
            {"workers": [a, b], "widths": [[j, v] for j, v in enumerate(count) if v]}
        )
    return result


def probe(e, ids, test, lib, mode, receipt):
    _, n, length = test
    e._clear()
    jobs = [base.trace.gg.Job(x.copy(), 2) for x in ids]
    original = e._decode_batch
    marks = []
    scores = []
    events = []

    def invoke(b, outputs, **options):
        indices = list(outputs)
        slots = [int(b.seq_id[i][0]) for i in indices]
        prefill = b.pos[0] == 0
        need(n == 2 and slots == [0, 1], "wrong pair")
        if prefill:
            need(
                not marks
                and b.n_tokens == 2 * length
                and indices == [length - 1, 2 * length - 1]
                and all(
                    b.n_seq_id[i] == 1
                    and b.pos[i] == i % length
                    and b.seq_id[i][0] == i // length
                    and b.token[i] == ids[i // length][i % length]
                    for i in range(b.n_tokens)
                ),
                "wrong inputs",
            )
            if lib:
                need(lib.im110_open(mode, b.n_tokens) == 1, "stale gate")
            start = base.clock()
        picks = original(b, outputs, **options)
        if prefill:
            end = base.clock()
            marks.append({"window": [start, end], "ops": receipt(lib) if lib else []})
        scores.extend(head.trial.logits(e, indices, picks))
        events.append([prefill, int(b.n_tokens), slots, list(picks)])
        return picks

    with patch.object(e, "_decode_batch", invoke):
        served = e.run(jobs, admit=None)
    need(
        len(marks) == 1
        and len(served) == n
        and len(scores) == 2 * n
        and len(events) == 2
        and all(
            j is served[i]
            and j.ids == ids[i]
            and j.reason == "length"
            and len(j.tokens) == 2
            and not j.reused
            for i, j in enumerate(jobs)
        ),
        "incomplete pair",
    )
    return {
        "case": list(test),
        "inputs": base.prior.panel.receipt(ids),
        "logits": sha(encode(scores)),
        "events": sha(encode(events)),
        "tokens": sha(encode([j.tokens for j in jobs])),
        **marks[0],
    }


def run(binary, stage, cases, modes, read=read_trace):
    model, identity = base.setup(binary)
    if stage == "stock":
        need(binary == base.build.LIBS["ggml-cpu"] and modes == (0,), "bad control")
    lib = None if stage == "stock" else library()
    records = []
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        need(
            e.n_vocab == 248320 and not e._moe_ordered and e.settings["flash_attn"],
            "backend mismatch",
        )
        e.prefill_batch = True
        for test in cases:
            ids = head.prompts(tok, test)
            for mode in modes:
                records.append({**probe(e, ids, test, lib, mode, read), "mode": mode})
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    return {
        "records": records,
        "identity": identity,
        "stage": stage,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    stage = sys.argv[2]
    print(
        encode(
            run(sys.argv[1], stage, PROFILES, {"stock": (0,), "trace": (1,)}[stage])
        ).decode()
    )
