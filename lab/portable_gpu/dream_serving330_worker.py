"""Sealed, CPU-only service excerpt. One cold wave per scheduled invocation."""

import ctypes as C
import os
import resource
import sys
import time
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_expert110_worker as w
from .dream_match import need

base = w.base
clock = base.clock
MIX = (26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55)
LENGTHS = (
    (55, 55),
    (26, 26),
    (55, 26),
    (26, 55),
    (37, 37),
    (55, 26, 55, 26),
    (55, 55),
    (47, 47),
    (32, 63),
    (26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    (55, 26),
    (55, 55),
    (64, 64),
    (59, 23),
    (26, 55),
    (43, 43),
    (55, 55),
    (63, 63),
    MIX,
)
CASES = tuple((33001 + 2 * i, sizes) for i, sizes in enumerate(LENGTHS))
CHUNK = 5
ROUNDS = 3


def modes(stage, i, cycle):
    if stage != "timed":
        return {"stock": (0,), "checked": (1,), "exact": (5, 2, 3)}[stage]
    result = []
    for a in (5, 2) if (cycle + i) % 2 == 0 else (2, 5):
        result.extend((a, 3, a, 3, a, a))
    return tuple(result)


def prompts(tok, seed, sizes):
    strategy = base.prior.panel.strategy_probe
    ids = []
    for i, n in enumerate(sizes):
        if seed in (33009, 33017, 33029, 33033, 33037):
            text = " ".join(
                f"Station {seed}/{i} meldet im Abschnitt {k} einen Pegel von "
                f"{(seed + i + 19 * k) % 103} cm bei wechselndem Wind."
                for k in range(6)
            )
            tokens = tok.encode(text, add_special_tokens=False)
        else:
            tokens = strategy._specimen(tok, seed, i)
        ids.append(tokens[:n])
    need(
        tuple(map(len, ids)) == sizes and len(set(map(tuple, ids))) == len(sizes),
        "repeated prompt or truncation",
    )
    return ids


def harvest(lib):
    buf = (C.c_int64 * (2 * 6 * 2 * 13))()
    need(lib.im110_close(buf) == 8, "pruned or missing expert")
    nodes = []
    for node in range(6):
        workers = []
        for ith in range(2):
            pos = (ith * 6 + node) * 26
            runs = [list(buf[pos : pos + 13])]
            if any(buf[pos + 13 : pos + 26]):
                runs.append(list(buf[pos + 13 : pos + 26]))
            workers.append(runs)
        nodes.append(workers)
    return nodes


def probe(e, ids, lib, mode):
    e._clear()
    jobs = [base.trace.gg.Job(x.copy(), 2) for x in ids]
    decode = e._decode_batch
    calls, scores, events = [], [], []
    n = len(ids)
    # Cold admission is stable shortest-first. Keep delivery clocks in caller order.
    order = sorted(range(n), key=lambda i: len(ids[i]))
    assigned = [ids[i] for i in order]

    def invoke(batch, outputs, **options):
        begin = clock()
        need(options.get("notify") is None, "early delivery")
        rows = int(batch.n_tokens)
        indices = list(outputs)
        slots = [int(batch.seq_id[i][0]) for i in indices]
        need(
            len(set(slots)) == len(indices) and all(0 <= j < n for j in slots),
            "slot mismatch",
        )
        prefill = batch.pos[0] == 0
        if prefill:
            need(1 <= len(slots) <= 2 and 4 <= rows <= 128, "prefill size")
            expected = [(s, k, v) for s in slots for k, v in enumerate(assigned[s])]
            if lib:
                need(lib.im110_open(mode, rows, len(slots)) == 1, "stale gate")
        else:
            need(sorted(slots) == list(range(n)), "partial decode")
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
        start = clock()
        picks = decode(batch, outputs, **options)
        stop = clock()
        ops = harvest(lib) if prefill and lib else []
        check = clock()
        scores.extend(w.head.trial.logits(e, indices, picks))
        end = clock()
        events.append([prefill, rows, slots, list(picks)])
        calls.append(
            {
                "prefill": prefill,
                "rows": rows,
                "slots": slots,
                "marks": [begin, start, stop, check, end],
                "ops": ops,
            }
        )
        return picks

    with patch.object(e, "_decode_batch", invoke):
        cpu = time.process_time_ns()
        start = clock()
        served = e.run(jobs, admit=None)
        stop = clock()
        retired = time.process_time_ns()
    need(
        len(served) == n
        and len(scores) == 2 * n
        and sorted(s for c in calls[:-1] for s in c["slots"]) == list(range(n))
        and all(c["prefill"] for c in calls[:-1])
        and not calls[-1]["prefill"]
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
        "mode": mode,
        "logits": sha(encode(scores)),
        "events": sha(encode(events)),
        "tokens": sha(encode([j.tokens for j in jobs])),
        "calls": calls,
        "order": order,
        "run": [start, stop],
        "process": [cpu, retired],
        "first": [j.first_ns for j in jobs],
        "finish": [j.finished_ns for j in jobs],
    }


def run(binary, stage, index):
    need(0 <= index < len(CASES) // CHUNK * (ROUNDS if stage == "timed" else 1), "part")
    cycle, chunk = divmod(index, len(CASES) // CHUNK)
    model, identity = base.setup(binary)
    if stage == "stock":
        need(binary == base.build.LIBS["ggml-cpu"], "wrong stock")
    lib = None if stage == "stock" else w.library()
    if lib:
        lib.im110_open.argtypes = [C.c_int, C.c_int, C.c_int]
        need(
            all(
                lib.im110_open(*x) == 0
                for x in ((4, 55, 1), (2, 129, 1), (3, 55, 2), (3, 12, 3))
            ),
            "invalid mode or shape admitted",
        )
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
        for offset in range(CHUNK):
            i = CHUNK * chunk + ((offset + 2 * cycle) % CHUNK)
            seed, sizes = CASES[i]
            start = clock()
            ids = prompts(tok, seed, sizes)
            end = clock()
            rows = [probe(e, ids, lib, mode) for mode in modes(stage, i, cycle)]
            groups.append(
                {
                    "seed": seed,
                    "sizes": list(sizes),
                    "inputs": base.prior.panel.receipt(ids),
                    "preparation": [start, end],
                    "records": rows,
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
    print(encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))).decode())
