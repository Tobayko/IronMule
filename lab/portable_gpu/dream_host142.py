"""Model-free schedule replay. Only synthetic requests, tokens and AM1 responses.

Exercise GgmlEngine.run, its actual request ordering and _decode_batch. The
native call here is a stand-in. The independent stock allocator replays the
resulting positions, IDs and outputs, without any inputs from a language model.
"""

import contextlib
import os
import threading
from types import SimpleNamespace

from ironmule import ggml_engine as gg
from ironmule._experience_store import encode, sha

from . import dream_slots141 as slots
from .dream_match import need

device = slots.device
check = slots.check
HOLD = {
    "3+5": [47, 21, 47, 53, 12, 12, 36, 12],
    "10+6": [63, 94, 13, 63, 17, 52, 94, 94, 52, 10, 125, 19, 84, 19, 15, 19],
    "4+7": [201, 202, 202, 200, 8, 63, 7, 63, 99, 22, 98],
    "8": [89, 11, 117, 11, 89, 89, 15, 89],
    "13+3": [19, 18, 19, 17, 16, 15, 16, 18, 22, 17, 14, 14, 14, 97, 96, 95],
}


def fixture(lengths, counts, first):
    prompts = [[1000 * (i + 1) + j for j in range(n)] for i, n in enumerate(lengths)]
    _, calls = slots.layout(lengths, counts, first)
    answers = []
    for ids, count in zip(prompts, counts, strict=True):
        tokens = [ids[-1] + i + 1 for i in range(count)]
        answers.append(
            {
                "tokens": count,
                "correct": True,
                "reason": "length",
                "digest": sha(encode([tokens, "length"])),
            }
        )
    ref = {
        "lengths": lengths,
        "prompt_sha256": sha(encode(prompts)),
        "reference": answers,
        "full_shapes": [slots.shape(c) for c in calls],
    }
    return prompts, ref


def cases(reference):
    for name, ref in check.cov.routes._reference(reference)["waves"].items():
        first = check.decode.FIRST[name.split("-")[-1]]
        prompts, clone = fixture(
            ref["lengths"], [r["tokens"] for r in ref["reference"]], first
        )
        need(ref["full_shapes"] == clone["full_shapes"], "different request geometry")
        yield name, first, prompts, clone
    for name, lengths in HOLD.items():
        first = int(name.split("+")[0])
        counts = [2 + (7 * i + n) % 13 for i, n in enumerate(lengths)]
        yield name, first, *fixture(lengths, counts, first)


def engine():
    need(
        os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1" and not gg.TRACE,
        "private pair fixture only",
    )
    e = gg.GgmlEngine.__new__(gg.GgmlEngine)
    e.ctx = e.memory = e.vocab = None
    e.n_vocab = 32000
    e.seqs, e.seq_ctx, e.admission_ubatch = 16, 512, 512
    e.batch = SimpleNamespace(
        n_tokens=0,
        seq_id=[[0] for _ in range(512)],
        token=[0] * 512,
        pos=[0] * 512,
        n_seq_id=[0] * 512,
        logits=[0] * 512,
    )
    e._free, e._kept = list(range(16)), {}
    e.settings = {"kv_unified": False}
    e._lock, e.threads = threading.Lock(), 1
    e.policy, e.prefix_reuse, e.speculate = None, False, False
    e._moe_burst = e.prefill_batch = e.recurrent = True
    e.prompt_tokens = e.reused_tokens = e.steps = 0
    e.boundary = []

    def submit(ctx, b):
        e.boundary.append(
            [[b.seq_id[i][0], b.pos[i], b.logits[i]] for i in range(b.n_tokens)]
        )
        return 0

    e.L = SimpleNamespace(
        llama_decode=submit,
        llama_vocab_is_eog=lambda ctx, i: False,
        llama_memory_seq_rm=lambda *args: True,
    )
    e._argmax_only = SimpleNamespace(
        decode=lambda fn, ctx, b, notify: fn(ctx, b),
        token=lambda ctx, i: e.batch.token[i] + 1,
    )
    return e


def serve(e, first, prompts, ref):
    jobs = [
        gg.Job(list(p), r["tokens"])
        for p, r in zip(prompts, ref["reference"], strict=True)
    ]
    suffix = jobs[first:]

    def admit(room):
        if not suffix or not any(j.first_ns for j in jobs[:first]):
            return []
        need(room >= len(suffix), "partial suffix")
        sent = suffix.copy()
        suffix.clear()
        return sent

    served = e.run(jobs[:first], admit=admit if suffix else None)
    need(
        not suffix and all(a is b for a, b in zip(served, jobs, strict=True)),
        "incomplete service",
    )


def _case(first, prompts, ref):
    e = engine()
    with (
        device.kernel.observe(
            e, lambda: None, lambda _: contextlib.nullcontext(), lambda: None
        ) as (calls, shapes),
        device.observe_inputs(e) as inputs,
    ):
        observed = []

        def run(*args, **kwargs):
            result, history = slots.observe_run(e, original, args, kwargs, ref, first)
            observed.append(history["calls"])
            return result

        original = e.run
        with slots.install(e, "run", run):
            serve(e, first, prompts, ref)
    need(
        shapes == ref["full_shapes"]
        and calls == check.cov.trace.calls(ref)
        and len(observed) == 1
        and inputs == [d for d, _ in observed[0]],
        "missing boundary",
    )
    return {
        "calls": len(shapes),
        "marked": len(calls),
        "boundary": e.boundary,
        "history": sha(encode(observed[0])),
    }


def exercise(reference):
    return {
        name: _case(first, prompts, ref)
        for name, first, prompts, ref in cases(reference)
    }


def schedule(data):
    import struct

    def values():
        yield len(data)
        for _, item in sorted(data.items()):
            yield len(item["boundary"])
            for call in item["boundary"]:
                yield len(call)
                for row in call:
                    yield from row

    return b"".join(struct.pack("<H", v) for v in values())


def audit(reference, archive, data, splits):
    """Match the stock allocator output to every submitted row and archived prefix."""
    import struct

    seen = set()
    rows = {(r["label"], r["marker"]): r for r in archive["rows"]}
    need(
        len(rows) == len(archive["rows"]) == 76 and not archive["slot_ids_recorded"],
        "ambiguous archive",
    )
    trials = {
        name: (first, prompts, ref) for name, first, prompts, ref in cases(reference)
    }
    need(
        set(data) == set(trials) and type(splits) is bytes and len(splits) % 2 == 0,
        "missing schedules",
    )
    native = iter(struct.iter_unpack("<H", splits))
    counts = {}
    for name in sorted(data):
        first, prompts, ref = trials[name]
        jobs, calls = slots.layout(
            ref["lengths"], [r["tokens"] for r in ref["reference"]], first
        )
        item = data[name]
        marked = len(check.cov.trace.calls(ref))
        need(
            item["calls"] == len(calls) and item["marked"] == marked,
            "different marker boundary",
        )
        fragments = segments = total = outputs = 0
        history = []
        for i, (runs, submit) in enumerate(zip(calls, item["boundary"], strict=True)):
            expected = []
            for slot, pos, size in runs:
                ids = prompts[jobs[slot]]
                for k in range(size):
                    value = ids[k] if not pos else ids[-1] + pos - len(ids) + 1
                    expected.append([value, pos + k, slot, int(k + 1 == size)])
            need(
                encode(submit) == encode([[s, p, o] for _, p, s, o in expected]),
                "different submitted row",
            )
            history.append([sha(encode(expected)), runs])
            total += len(expected)
            outputs += len(runs)
            live = [s for s, _, _ in runs]
            widths = check.decode.groups(live)
            for width in widths:
                need(
                    next(native, None) == (width * runs[0][2],),
                    "allocator split mismatch",
                )
            need(next(native, None) == (0,), "unterminated split")
            segments += len(widths)
            fragments += len(widths) > 1
            if name not in HOLD and i < marked and runs[0][1]:
                key = (name, i)
                need(
                    key in rows
                    and live == rows[key]["inferred_slots"]
                    and widths == rows[key]["widths"],
                    "unexplained archive",
                )
                seen.add(key)
        need(item["history"] == sha(encode(history)), "different host inputs")
        counts[name] = {
            "calls": len(calls),
            "marked": marked,
            "segments": segments,
            "split_calls": fragments,
            "rows": total,
            "outputs": outputs,
        }
    need(next(native, None) is None and seen == set(rows), "unmatched witness")

    def add(hold):
        return {
            k: sum(item[k] for label, item in counts.items() if (label in HOLD) == hold)
            for k in counts["8"]
        }

    return {
        "kind": "synthetic_scheduler_and_cpu_allocator",
        "cases": counts,
        "reference_shapes": add(False),
        "other_shapes": add(True),
        "matched_archived_decode": len(seen),
        "schedule": sha(schedule(data)),
        "allocator": sha(splits),
        "performance_evidence": False,
        "device_execution": False,
        "physical_kv_confirmed": False,
        "next": "pause",
    }
