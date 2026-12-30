"""One private CPU study. No serving changes or synthetic timing inputs."""

import os
import sys
import time
from contextlib import closing
from pathlib import Path
from statistics import median
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_order104_panel as panel
from . import dream_wave_worker as old
from .dream_match import need

trace = panel.trace
INPUTS = "f6916395adecdbc9a736691621062abe97494fd3d2bd15c9c80bedba5b44be12"
READER = "4812df2d827defb2280390349c7d0b895bd09a7b5226493990b463679d4f42df"


def estimate(rows):
    need(
        len(rows) == 8 and all(x["arm"] == "A" for x in rows),
        "forecast needs placebo only",
    )
    pair = []
    singles = []
    for row in rows:
        calls = [
            c for c in row["calls"] if c["kind"] == "P" and c["start"] > row["release"]
        ]
        need(
            [c["slots"] for c in calls] == [[14, 15], [10], [11], [12], [13]],
            "unexpected prefill order",
        )
        spans = [c["stop"] - c["start"] for c in calls]
        pair.append(spans[0])
        singles.append(sum(spans[1:]))
    return {
        "controls": sha(encode(rows)),
        "late26": -median(pair),
        "late55": median(singles),
        "late": 0,
        "wave_end": 0,
        "adopt": False,
    }


def compress(record, start):
    begin, end, rows, slots, picks = record
    prompt = rows[0][1] == 0
    inputs = []
    for slot in slots:
        part = [(t, j, emit) for t, j, s, emit in rows if s == slot]
        need(part and part[-1][-1] and sum(q[-1] for q in part) == 1, "missing output")
        tokens = [x[0] for x in part]
        if prompt:
            need([x[1] for x in part] == list(range(len(part))), "wrong prefill")
        else:
            need(len(tokens) == 1, "decode changed")
        inputs.append(
            [len(tokens), part[0][1], sha(encode(tokens if prompt else tokens[0]))]
        )
    need(
        len(slots) == len(set(slots)) == len(picks)
        and sum(x[0] for x in inputs) == len(rows)
        and [s for _, _, s, _ in rows]
        == [s for s, v in zip(slots, inputs, strict=True) for _ in range(v[0])],
        "wrong slot map",
    )
    return {
        "kind": "P" if prompt else "D",
        "start": begin - start,
        "stop": end - start,
        "slots": slots,
        "inputs": inputs,
        "out": [sha(encode(x)) for x in picks],
    }


def wave(e, ids, index):
    from ironmule.ggml_engine import Job

    e._clear()
    old.check(e)
    arm = panel.ARMS[index]
    need(
        e.prefill_batch and not e._moe_ordered and e._moe_prompt_batch is None,
        "dirty order",
    )
    jobs = [Job(tokens.copy(), 12) for tokens in ids]
    before = e.moe_ordered_steps
    calls = []
    original = e._decode_batch
    release = None

    def admit(room):
        nonlocal release
        if release is not None or not any(job.first_ns for job in jobs[:10]):
            return []
        need(
            room >= 6
            and all(job.first_ns and len(job.tokens) == 1 for job in jobs[:10]),
            "early or partial admission",
        )
        e._moe_ordered = arm == "B"
        release = time.monotonic_ns()
        return jobs[10:]

    def observe(batch, outputs, **options):
        begin = time.monotonic_ns()
        picks = original(batch, outputs, **options)
        stop = time.monotonic_ns()
        rows = [
            (
                int(batch.token[i]),
                int(batch.pos[i]),
                int(batch.seq_id[i][0]),
                bool(batch.logits[i]),
            )
            for i in range(batch.n_tokens)
        ]
        need(
            all(batch.n_seq_id[i] == 1 for i in range(batch.n_tokens))
            and list(outputs) == [i for i, r in enumerate(rows) if r[3]],
            "native layout",
        )
        calls.append((begin, stop, rows, [rows[i][2] for i in outputs], list(picks)))
        return picks

    try:
        with patch.object(e, "_decode_batch", observe):
            start = time.monotonic_ns()
            served = e.run(jobs[:10], admit=admit)
            end = time.monotonic_ns()
    finally:
        e._moe_ordered = False
    old.check(e)
    need(
        release is not None
        and len(served) == 16
        and all(
            j is done and j.ids == tokens and not j.reused
            for j, done, tokens in zip(jobs, served, ids, strict=True)
        ),
        "identity or reuse",
    )
    return {
        "i": index,
        "arm": arm,
        "release": release - start,
        "end": end - start,
        "jobs": [
            [
                job.first_ns - start,
                job.finished_ns - start,
                [sha(encode(t)) for t in job.tokens],
                len(job.ids),
            ]
            for job in jobs
        ],
        "reasons": [job.reason for job in jobs],
        "ordered": e.moe_ordered_steps - before,
        "calls": [compress(record, start) for record in calls],
    }


def worker(model):
    need(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
        and not any(
            k.startswith(("GGML_CPU_TILED_", "IRONMULE_MOE_")) for k in os.environ
        )
        and sha(encode(panel.identity()) + b"\n") == READER,
        "CPU environment",
    )
    trace.data.validate(model)
    lib = trace.gg.bindings()
    trace.loaded(lib)
    with closing(trace.GgufTokenizer(str(model))) as tok:
        ids = panel.inputs(tok)
        need(sha(encode(panel.receipt(ids)) + b"\n") == INPUTS, "wrong inputs")
    with closing(
        trace.gg.GgmlEngine(
            str(model),
            seqs=16,
            seq_ctx=1024,
            threads=2,
            speculate=False,
            kv_unified=False,
            flash_attn=True,
            kernel_mask=False,
        )
    ) as e:
        e.prefill_batch = True
        old.check(e)
        need(
            lib.llama_model_n_layer(e.model) == 4
            and e.settings["flash_attn"]
            and e.n_vocab == 248320,
            "wrong model settings",
        )
        rows = []
        for i in range(16):
            if i == 8:
                prediction = estimate(rows)
                with open("prediction.json", "xb") as f:
                    f.write(encode(prediction) + b"\n")
                    f.flush()
                    os.fsync(f.fileno())
                print("forecast", sha(encode(prediction)), flush=True)
            row = wave(e, ids, i)
            with open(f"wave-{i:02}.json", "xb") as f:
                f.write(encode(row) + b"\n")
            rows.append(row)
            print(i, row["arm"], len(row["calls"]), row["ordered"], flush=True)
            need(
                row["reasons"] == ["length"] * 16
                and all(len(job[2]) == 12 for job in row["jobs"]),
                "unexpected stop",
            )
            need(
                [j[2] for j in row["jobs"]] == [j[2] for j in rows[0]["jobs"]],
                "different continuation",
            )
        trace.loaded(lib)
        need(sha(encode(panel.identity()) + b"\n") == READER, "changed CPU")


if __name__ == "__main__":
    need(len(sys.argv) == 2, "model path")
    worker(Path(sys.argv[1]))
