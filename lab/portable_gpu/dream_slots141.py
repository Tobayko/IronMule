"""Private host observation of cold split-stream requests. No service hooks.

The outer probe executes outside V131's timed markers. The per-request
tokens are compared in memory. Emit only call digests, IDs and positions.
These are sequence IDs submitted by the host, never physical KV addresses.
"""

import contextlib
import threading
import time

from ironmule._experience_store import encode, sha

from . import dream_decode139 as check
from .dream_match import need

device = check.bias.device


def layout(lengths, counts, first):
    """Cold rectangular pairs only. Replay completed requests, never predict EOS."""
    n = len(lengths)
    need(
        type(first) is int
        and 1 <= first <= n <= 16
        and len(counts) == n
        and all(type(x) is int and 2 <= x <= 256 for x in lengths)
        and all(type(x) is int and 1 <= x <= 256 for x in counts)
        and (first == n or min(counts[:first]) >= 2),
        "ambiguous admission",
    )
    jobs, calls = [], []
    for left, right in ((0, first), (first, n)):
        jobs.extend(sorted(range(left, right), key=lengths.__getitem__))
        singletons = []
        i = left
        while i < right:
            size = lengths[jobs[i]]
            if i + 1 < right and lengths[jobs[i + 1]] == size:
                calls.append([(i, 0, size), (i + 1, 0, size)])
                i += 2
            else:
                singletons.append([(i, 0, size)])
                i += 1
        # The first solitary prompt occupies the initially empty decode batch.
        if left == 0:
            singletons = singletons[1:] + singletons[:1]
        calls.extend(singletons)
    for step in range(1, max(counts) + 1):
        active = []
        for slot, job in enumerate(jobs):
            age = step - int(slot >= first)
            if 1 <= age < counts[job]:
                active.append((slot, lengths[job] + age - 1, 1))
        if active:
            calls.append(active)
    return jobs, calls


def shape(runs):
    total = sum(size for _, _, size in runs)
    prompt = runs[0][1] == 0
    return {
        "prompt": total if prompt else 0,
        "decode": 0 if prompt else total,
        "logits": len(runs),
    }


def snapshot(batch, outputs, runs, cap):
    """Read no row beyond the predeclared batch size. Never retain ctypes pointers."""
    n = sum(size for _, _, size in runs)
    need(
        type(batch.n_tokens) is int and batch.n_tokens == n <= cap,
        "unexpected batch size",
    )
    cursor = 0
    for slot, pos, size in runs:
        for j in range(size):
            i = cursor + j
            need(
                batch.n_seq_id[i] == 1
                and type(batch.seq_id[i][0]) is int
                and batch.seq_id[i][0] == slot
                and type(batch.pos[i]) is int
                and batch.pos[i] == pos + j
                and batch.logits[i] == int(j == size - 1),
                "slot, position or terminal row changed",
            )
        cursor += size
    return device.fingerprint(batch, outputs)


def cold(engine):
    need(
        engine.seqs == 16
        and engine._free == list(range(16))
        and not engine._kept
        and engine.pool is None
        and not engine.prefix_reuse
        and engine.settings.get("kv_unified") is False
        and engine.recurrent
        and engine._argmax_only is not None
        and not engine.full_fallback_rows,
        "expected idle cold split streams",
    )


@contextlib.contextmanager
def install(engine, name, fn):
    """Restore inherited methods as inherited, even when the run aborts."""
    absent = object()
    original = vars(engine).get(name, absent)
    setattr(engine, name, fn)
    try:
        yield
        need(vars(engine).get(name) is fn, "observer replaced")
    finally:
        if original is absent:
            vars(engine).pop(name, None)
        else:
            setattr(engine, name, original)


def observe_run(engine, run, args, kwargs, ref, first, *, clock=time.perf_counter_ns):
    """Wrap one call *inside* the V127 and kernel.observe contexts, above both."""
    cold(engine)
    owner = threading.get_ident()
    jobs, calls = layout(ref["lengths"], [r["tokens"] for r in ref["reference"]], first)
    need(
        [shape(c) for c in calls] == ref["full_shapes"], "unexplained scheduler layout"
    )
    native = engine._decode_batch
    cap = getattr(engine, "batch_cap", engine.seq_ctx)
    am = engine._argmax_only
    start_rows = engine.compact_rows
    history, times = [], []
    prompts = [None] * len(jobs)
    answers = [[] for _ in jobs]
    inflight = False

    def wrapped(batch, outputs, **options):
        nonlocal inflight
        need(
            not inflight
            and threading.get_ident() == owner
            and len(history) < len(calls)
            and options.get("notify") is None
            and engine.pool is None
            and engine._argmax_only is am,
            "ambiguous native call",
        )
        inflight = True
        runs = calls[len(history)]
        digest = snapshot(batch, outputs, runs, cap)
        cursor = 0
        for slot, pos, size in runs:
            j = jobs[slot]
            if not pos:
                need(prompts[j] is None and not answers[j], "reused slot")
                prompts[j] = [batch.token[cursor + k] for k in range(size)]
            else:
                need(
                    answers[j] and batch.token[cursor] == answers[j][-1],
                    "feedback mismatch",
                )
            cursor += size
        rows = engine.compact_rows
        begin = clock()
        picks = native(batch, outputs, **options)
        end = clock()
        need(
            snapshot(batch, outputs, runs, cap) == digest
            and engine._argmax_only is am
            and not engine.full_fallback_rows
            and engine.compact_rows == rows + len(runs)
            and len(picks) == len(runs)
            and all(type(x) is int and 0 <= x < engine.n_vocab for x in picks),
            "native input mutation or AM1 failure",
        )
        need(
            0 < begin < end and (not times or times[-1][1] < begin),
            "unordered host calls",
        )
        for (slot, _, _), pick in zip(runs, picks, strict=True):
            answers[jobs[slot]].append(pick)
        history.append([digest, runs])
        times.append([begin, end])
        inflight = False
        return picks

    try:
        with install(engine, "_decode_batch", wrapped):
            served = run(*args, **kwargs)
        cold(engine)
        need(
            len(history) == len(calls)
            and not inflight
            and len(served) == len(jobs)
            and sha(encode(prompts)) == ref["prompt_sha256"]
            and engine.compact_rows == start_rows + sum(map(len, answers)),
            "missing call, changed prompt identity or incomplete AM1",
        )
        for j, (job, expected) in enumerate(zip(served, ref["reference"], strict=True)):
            need(
                prompts[j] == job.ids
                and not job.reused
                and job.tokens == answers[j]
                and job.reason == expected["reason"]
                and expected["correct"] is True
                and sha(encode([answers[j], job.reason])) == expected["digest"],
                "output identity mismatch",
            )
        return served, {"calls": history, "host_ns": times}
    finally:
        prompts.clear()
        answers.clear()
