"""One fixed CPU head panel. The isolated timers exclude other model work."""

import ctypes as C
import resource
import sys
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_head107_codegen as gen
from . import dream_inner105_trial as trial
from .dream_match import need

base = trial.base
STAGES = {"stock": 0, "checked": 1, "exact": 2, "timed": 3}


def control():
    lib = C.CDLL("/libexec/libggml-cpu.so.1")
    lib.im107_open.argtypes = [C.c_int, C.c_int]
    lib.im107_open.restype = C.c_int
    lib.im107_close.argtypes = [C.POINTER(C.c_int64)]
    lib.im107_close.restype = C.c_int
    return lib


def finish(lib, count):
    buf = (C.c_int64 * 36)()
    need(lib.im107_close(buf) == count, "missing native projection")
    return [list(buf[i * 6 : i * 6 + 6]) for i in range(count)]


def prompts(tok, case):
    seed, n, length = case
    generate = base.prior.panel.strategy_probe._specimen
    jobs = [generate(tok, seed, i)[:length] for i in range(n)]
    need(
        len(set(map(tuple, jobs))) == n and all(len(x) == length for x in jobs),
        "prompt census",
    )
    return jobs


def probe(e, ids, case, lib, mode):
    _, n, length = case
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
        active = prefill if n == 2 else not prefill
        if active:
            need(
                not marks
                and slots == list(range(n))
                and b.n_tokens == (2 * length if n == 2 else n),
                "misplaced projection",
            )
            if lib:
                need(lib.im107_open(mode, n) == 1, "stale gate")
        picks = original(b, outputs, **options)
        if active:
            marks.append(finish(lib, 6 if mode == 3 else 1) if lib else [])
        scores.extend(trial.logits(e, indices, picks))
        events.append([prefill, int(b.n_tokens), slots, list(picks)])
        return picks

    with patch.object(e, "_decode_batch", invoke):
        served = e.run(jobs, admit=None)
    need(
        len(marks) == 1
        and len(scores) == 2 * n
        and len(events) == (n + 1) // 2 + 1
        and len(served) == n
        and all(
            j is served[i]
            and j.ids == ids[i]
            and len(j.tokens) == 2
            and j.reason == "length"
            and not j.reused
            for i, j in enumerate(jobs)
        ),
        "incomplete fresh panel",
    )
    return {
        "case": list(case),
        "inputs": base.prior.panel.receipt(ids),
        "runs": marks[0],
        "logits": sha(encode(scores)),
        "tokens": sha(encode([j.tokens for j in jobs])),
        "events": sha(encode(events)),
    }


def run(binary, stage):
    mode = STAGES[stage]
    model, identity = base.setup(binary)
    if not mode:
        need(binary == base.build.LIBS["ggml-cpu"], "wrong stock")
    lib = control() if mode else None
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        need(
            e.n_vocab == 248320 and not e._moe_ordered and e.settings["flash_attn"],
            "backend mismatch",
        )
        e.prefill_batch = True
        records = [probe(e, prompts(tok, case), case, lib, mode) for case in gen.CASES]
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    return {
        "records": records,
        "identity": identity,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2])).decode())
