"""Isolated split-KV scheduling experiment. No registration in serving or promotion.

The first available native pair can overlap ingress. At the next scheduler
admission, re-sort the untouched jobs with any new arrivals. No live KV move,
extra sleep, or lookup of future requests. The caller supplies a nonblocking
admission callback and an otherwise idle, privately owned engine.
"""
from __future__ import annotations

import os
from collections import Counter


def first_pair(lengths):
    """Choose the shortest pair only if another, unmatched length could benefit."""
    if (not 3 <= len(lengths) < 16
            or any(type(n) is not int or not 2 <= n <= 64 for n in lengths)):
        return ()
    counts = Counter(lengths)
    if len(counts) < 2 or all(n % 2 == 0 for n in counts.values()):
        return ()
    size = min((length for length, count in counts.items() if count >= 2), default=None)
    return tuple(i for i, length in enumerate(lengths) if length == size)[:2]


def _compatible(engine):
    from ironmule import ggml_engine

    return (engine.seqs == 16 and engine.recurrent and engine.prefill_batch and not engine.prefill_batch_long
            and engine.settings.get("kv_unified") is False and not engine.prefix_reuse and not engine.pack
            and not engine._kept and engine._free == list(range(16))
            and engine.pool is None and engine.pilot is None and engine.policy is None and engine.drafter is None
            and not ggml_engine.PROMPT_BUDGET and not getattr(engine, "admission_budgets", None)
            and not any((engine._moe_triple, engine._moe_odd, engine._moe_bins, engine._moe_cohort,
                         engine._moe_join, engine._moe_late_pair, engine._moe_lead,
                         engine._moe_short, engine._moe_ordered))
            and os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1")


def _cold(job):
    return (not job.hardware_probe and not job.reused and not job.tokens and not job.first_ns
            and not job.finished_ns and job.reason is None and not job.passed_over and job.early_token is None)


def run(engine, jobs, admit):
    """Return jobs in original arrival order, with separate selection and execution evidence."""
    if not _compatible(engine) or not callable(admit) or not 1 <= len(jobs) <= 16:
        raise ValueError("expected a private cold paired engine and nonblocking admissions")
    ordered = []
    seen = set()

    def add(batch, room):
        batch = list(batch)
        ids = {id(job) for job in batch}
        if (len(batch) > room or len(ids) != len(batch) or seen & ids or
                any(not _cold(job) or not job.ids or type(job.limit) is not int or job.limit < 1
                    or len(job.ids) + job.limit > engine.seq_ctx for job in batch)):
            raise ValueError("invalid admission in pair-first experiment")
        ordered.extend(batch)
        seen.update(ids)
        return batch

    add(jobs, 16)
    available = 16 - len(ordered)
    if available:
        add(admit(available), available)
    lengths = [len(job.ids) for job in ordered]
    chosen = first_pair(lengths)
    if chosen and (sum(lengths) > engine.seq_ctx
                   or 2 * max(lengths) > min(engine.seq_ctx, engine.admission_ubatch)):
        chosen = ()
    start = [ordered[i] for i in chosen] if chosen else ordered.copy()
    waiting = [job for i, job in enumerate(ordered) if i not in chosen] if chosen else []
    receipt = {"selected": bool(chosen), "first_indices": list(chosen), "released": 0, "joined": 0,
               "first_pair_executed": False, "serving_authorized": False, "performance_evidence": False}
    initial = True
    calls, rows = engine.prefill_batch_calls, engine.prefill_batch_rows

    def poll(room):
        nonlocal initial
        if initial:
            # This poll was consumed before selection. Never give a second
            # chance to one variant before any prefill has run.
            initial = False
            return []
        if room < len(waiting):
            raise RuntimeError("deferred jobs lost their reservation")
        previous = waiting.copy()
        if previous:
            receipt["first_pair_executed"] = (
                all(job.first_ns and job.reason != "cancelled" for job in start)
                and engine.prefill_batch_calls == calls + 1
                and engine.prefill_batch_rows == rows + sum(len(job.ids) for job in start))
        free = room - len(previous)
        additional = add(admit(free), free) if free else []
        if previous:
            receipt.update(released=len(previous), joined=len(additional))
            waiting.clear()
        return previous + additional

    actual = engine.run(start, admit=poll)
    if (waiting or len(actual) != len(ordered) or set(map(id, actual)) != seen
            or any(job.reason not in ("length", "eos", "cancelled") for job in actual)
            or engine._free != list(range(16)) or engine._kept):
        raise RuntimeError("incomplete pair-first run")
    return ordered, receipt
