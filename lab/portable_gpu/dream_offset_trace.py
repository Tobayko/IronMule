"""Observe a real cold run with a second cohort released by the host clock.

Prompt IDs and model initialization precede the clock. Arrivals use a
fixed deadline relative to wave entry. Admission uses GgmlEngine's real
callback. The timer never sleeps or inserts jobs into a running kernel.
"""

import time
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_census336_worker as old
from .dream_match import need

clock = time.monotonic_ns
base = old.base
previous = old.previous


def exercise(e, ids, lib, initial, lag):
    n = len(ids)
    need(
        type(initial) is type(lag) is int
        and 2 <= initial <= n <= 16
        and (
            (initial == n and lag == 0) or (n - initial >= 2 and 0 < lag < 200_000_000)
        ),
        "unknown arrival pattern",
    )
    e._clear()
    jobs = [base.trace.gg.Job(x.copy(), 2) for x in ids]
    order = []
    for group in (range(initial), range(initial, n)):
        order.extend(sorted(group, key=lambda i: len(ids[i])))
    assigned = [ids[i] for i in order]
    decode, inner = e._decode_batch, e.L.llama_decode
    calls, scores, events, windows = [], [], [], []
    polls = []
    returns = []
    joined = False

    def admit(room):
        nonlocal joined
        now = clock()
        ready = now >= start + lag and not joined
        delta = n - initial if ready else 0
        early = sum(bool(j.first_ns) for j in jobs)
        need(len(polls) < 32 and 0 <= delta <= room <= 16, "invalid admission")
        polls.append([now, room, delta, early])
        if not ready:
            returns.append(clock())
            return []
        need(
            early == initial
            and all(j.first_ns and not j.finished_ns for j in jobs[:initial]),
            "unmatched arrival opportunity",
        )
        joined = True
        batch = jobs[initial:]
        returns.append(clock())
        return batch

    def native(*args):
        thread = time.thread_time_ns()
        begin = clock()
        rc = inner(*args)
        end = clock()
        retired = time.thread_time_ns()
        need(rc == 0, "native error")
        windows.append([begin, end, thread, retired])
        return rc

    def step(batch, outputs, **options):
        enter = clock()
        indices = list(outputs)
        rows = int(batch.n_tokens)
        slots = [int(batch.seq_id[i][0]) for i in indices]
        need(
            options.get("notify") is None
            and len(set(slots)) == len(indices)
            and all(0 <= j < (n if joined else initial) for j in slots),
            "invalid slot",
        )
        prefill = batch.pos[0] == 0
        if prefill:
            need(1 <= len(slots) <= 2 and 4 <= rows <= 320, "shape")
            expected = [(s, k, v) for s in slots for k, v in enumerate(assigned[s])]
        else:
            need(all(len(jobs[order[s]].tokens) == 1 for s in slots), "partial decode")
            expected = [(s, len(assigned[s]), jobs[order[s]].tokens[0]) for s in slots]
        need(
            len(expected) == rows
            and all(
                batch.n_seq_id[i] == 1
                and batch.seq_id[i][0] == s
                and batch.pos[i] == k
                and batch.token[i] == value
                and bool(batch.logits[i]) == (i in indices)
                and (i in indices) == (not prefill or k + 1 == len(assigned[s]))
                for i, (s, k, value) in enumerate(expected)
            ),
            "changed batch",
        )
        grouped = lib is not None and prefill and rows <= 128
        if grouped:
            need(lib.im110_open(2, rows, len(slots)) == 1, "stale grouped gate")
        begin = clock()
        picks = decode(batch, outputs, **options)
        end = clock()
        need(len(windows) == 1, "missing native receipt")
        window = windows.pop()
        ops = previous.harvest(lib) if grouped else []
        check = clock()
        scores.extend(previous.w.head.trial.logits(e, indices, picks))
        stop = clock()
        events.append([prefill, rows, slots, list(picks)])
        calls.append(
            {
                "prefill": prefill,
                "rows": rows,
                "slots": slots,
                "marks": [enter, begin, end, check, stop],
                "window": window,
                "ops": ops,
            }
        )
        return picks

    submitted = jobs[:initial]
    with (
        patch.object(e, "_decode_batch", step),
        patch.object(e.L, "llama_decode", native),
    ):
        cpu = time.process_time_ns()
        start = clock()
        served = e.run(submitted, admit=admit if lag else None)
        stop = clock()
        retired = time.process_time_ns()

    need(
        len(served) == n
        and len(scores) == 2 * n
        and not windows
        and joined == bool(lag)
        and all(
            sorted(s for c in calls if c["prefill"] is flag for s in c["slots"])
            == list(range(n))
            for flag in (True, False)
        )
        and all(
            j is served[i]
            and j.ids == ids[i]
            and j.reason == "length"
            and len(j.tokens) == 2
            and not j.reused
            for i, j in enumerate(jobs)
        ),
        "unmatched deliveries",
    )
    return {
        "logits": sha(encode(scores)),
        "events": sha(encode(events)),
        "tokens": sha(encode([j.tokens for j in jobs])),
        "calls": calls,
        "order": order,
        "run": [start, stop],
        "process": [cpu, retired],
        "first": [j.first_ns for j in jobs],
        "finish": [j.finished_ns for j in jobs],
        "polls": polls,
        "returns": returns,
        "by_client": [sha(encode(j.tokens)) for j in jobs],
        "answers": [j.tokens for j in jobs],
        "distributions": scores,
        "arrivals": [start] * initial + [start + lag] * (n - initial),
    }
