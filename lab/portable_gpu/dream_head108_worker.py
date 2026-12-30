"""Fresh excerpt workloads for the single eligible regime of the V107 experiment."""

import resource
import sys
import time
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_head107_worker as head
from . import dream_pack106 as previous
from . import dream_pack106_worker as stagger
from .dream_match import need

base = head.base
CASES = (
    (10811, 55, 0, 2),
    (10813, 49, 0, 4),
    (10817, 51, 0, 8),
    (10819, 55, 10, 16),
    (10823, 55, 7, 16),
    (10829, 58, 2, 16),
)
EXTRA = {7: {8: 34, 9: 48}, 2: {2: 29, 13: 58, 15: 58}}
WIDTHS = (2, 3, 4, 5, 6, 7)
ORDERS = {
    "stock": ("stock",),
    "checked": ("verify",),
    "exact": ("A", "B"),
    "timed": ("A", "B", "AA", "B", "A", "AA"),
}


def inputs(tok, case):
    seed, length, initial, total = case
    if initial:
        with patch.object(previous, "EXTRA", EXTRA):
            return stagger.inputs(tok, case[:3])
    return head.prompts(tok, (seed, total, length))


def wave(e, ids, test, arm, lib, quality):
    _, length, initial, total = test
    e._clear()
    base.prior.old.check(e)
    jobs = [base.trace.gg.Job(x.copy(), 12) for x in ids]
    target = [14, 15] if initial else [0, 1]
    original = e._decode_batch
    release = None
    observed = []
    events = []
    scores = []
    calls = []

    def admit(room):
        nonlocal release
        if release is not None or not any(j.first_ns for j in jobs[:initial]):
            return []
        need(
            room >= total - initial
            and all(j.first_ns and len(j.tokens) == 1 for j in jobs[:initial]),
            "wrong join",
        )
        release = base.clock()
        return jobs[initial:]

    def invoke(b, outputs, **options):
        indices = list(outputs)
        slots = [int(b.seq_id[i][0]) for i in indices]
        prefill = b.pos[0] == 0
        active = prefill and slots == target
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
        n = len(slots)
        enabled = lib is not None and n in WIDTHS
        if enabled:
            mode = 1 if arm == "verify" else 2 if arm == "B" else 4
            need(lib.im107_open(mode, n) == 1, "stale gate")
        if active:
            cpu = time.process_time_ns()
        before = base.clock()
        picks = original(b, outputs, **options)
        elapsed = base.clock() - before
        if active:
            observed.append(
                {
                    "ns": elapsed,
                    "process_ns": time.process_time_ns() - cpu,
                    "ordinal": len(calls),
                    "workers": [],
                }
            )
        receipt = head.finish(lib, 1)[0] if enabled else []
        calls.append([prefill, n, elapsed, receipt])
        if quality:
            scores.extend(head.trial.logits(e, indices, picks))
        events.append([int(b.n_tokens), slots, list(picks)])
        return picks

    with patch.object(e, "_decode_batch", invoke):
        start = base.clock()
        served = e.run(
            jobs[:initial] if initial else jobs, admit=admit if initial else None
        )
        stop = base.clock()
    base.prior.old.check(e)
    need(
        len(observed) == 1
        and (release is not None) == bool(initial)
        and len(served) == total
        and len(scores) == (total * 12 if quality else 0),
        "incomplete panel",
    )
    clocks = []
    for i, job in enumerate(jobs):
        origin = release if initial and i >= initial else start
        need(
            job is served[i]
            and job.ids == ids[i]
            and not job.reused
            and job.reason == "length"
            and len(job.tokens) == 12
            and origin < job.first_ns < job.finished_ns < stop,
            "job mismatch",
        )
        clocks.append([job.first_ns - origin, job.finished_ns - origin])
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
        "requests": clocks,
        "calls": calls,
    }


def run(binary, stage):
    model, identity = base.setup(binary)
    if stage == "stock":
        need(binary == base.build.LIBS["ggml-cpu"], "wrong reference")
    lib = None if stage == "stock" else head.control()
    records = []
    table = []
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        need(
            e.n_vocab == 248320 and not e._moe_ordered and e.settings["flash_attn"],
            "backend mismatch",
        )
        e.prefill_batch = True
        for test in CASES:
            ids = inputs(tok, test)
            table.append(base.prior.panel.receipt(ids))
            for arm in ORDERS[stage]:
                records.append(wave(e, ids, test, arm, lib, stage != "timed"))
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    return {
        "identity": identity,
        "stage": stage,
        "inputs": table,
        "records": records,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2])).decode())
