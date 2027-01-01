"""Run one bounded CPU study in a disposable, offline worker directory.

Call from the isolated study coordinator. Do not select prompts from outcomes.
Every arm starts with a new engine. Record each wave before starting the next.
"""

from __future__ import annotations

import os
import resource
import sys
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha
from ironmule.ggml_engine import GgmlEngine, Job
from ironmule.ggml_recurrent import RecurrentPlan
from ironmule.gguf_tokenizer import GgufTokenizer

from . import recurrent_panel as p

require = p.require
COUNTERS = ("steps", "proposed", "accepted", "rollbacks", "paused")


def health(e, design, depth):
    slots = design["slots"]
    require(
        e.seqs == slots and e.recurrent and not e.prefix_reuse and e.pool is None and not e.speculate
        and e._free == list(range(slots)) and not e._kept and not e.gpu_layers and e.pilot is None
        and not e.pack and e.prefill_batch and not e.prefill_batch_long and not e.settings["kv_unified"]
        and e.settings["flash_attn"] and e.L.llama_n_rs_seq(e.ctx) == depth
        and (e._verification is None if depth == 0 else not e._verification.failed)
        and e.L.llama_n_threads(e.ctx) == e.L.llama_n_threads_batch(e.ctx) == design["threads"]
        and all(e.L.llama_memory_seq_pos_max(e.memory, i) == -1 for i in range(slots)), "engine state"
    )


def counters(e):
    return {k: getattr(e._verification, k, 0) for k in COUNTERS}


def wave(e, tok, tasks, lead):
    emitted = [[] for _ in tasks]
    inputs = [p.trace.render(tok, task) for task in tasks]
    jobs = [Job(ids, t.limit, emit=out.append) for t, ids, out in zip(tasks, inputs, emitted, strict=True)]
    suffix = jobs[lead:] if lead else []
    prefix = jobs[:lead] if lead else jobs
    released = 0

    def admit(room):
        nonlocal released
        if not suffix or not all(j.tokens for j in prefix):
            return []
        require(room >= len(suffix) and not released, "suffix capacity")
        released = time.monotonic_ns() - start
        more = list(suffix)
        suffix.clear()
        return more

    native = e._decode_batch
    calls = []

    def observe(batch, outputs, **kwargs):
        now = time.monotonic_ns()
        out = native(batch, outputs, **kwargs)
        calls.append([now - start, time.monotonic_ns() - start, int(batch.n_tokens), len(outputs)])
        return out

    serial = e.steps
    groups = e.prefill_batch_calls
    first = counters(e)
    with patch.object(e, "_decode_batch", observe):
        start = time.monotonic_ns()
        served = e.run(prefix, admit=admit if lead else None)
        elapsed = time.monotonic_ns() - start
    require(not suffix and all(a is b for a, b in zip(jobs, served, strict=True)), "service order")
    rows = []
    for i, (job, t, seen) in enumerate(zip(jobs, tasks, emitted, strict=True)):
        require(job.tokens == seen and not job.reused and job.reason in ("length", "eos"), "delivery")
        terminal = job.reason == "eos"
        answer = tok.decode(job.tokens[:-1] if terminal else job.tokens)
        rows.append({
            "key": t.key, "prompt": sha(encode(job.ids)), "length": len(job.ids),
            "arrival": released if lead and i >= lead else 0,
            "first": job.first_ns - start, "stop": job.finished_ns - start,
            "tokens": job.tokens, "reason": job.reason,
            "answer": answer, "correct": terminal and t.grade(answer),
        })
    return {
        "elapsed": elapsed, "calls": calls, "engine_steps": e.steps - serial,
        "groups": e.prefill_batch_calls - groups, "rows": rows,
        "verification": {k: v - first[k] for k, v in counters(e).items()},
    }


def collect(model, target, stage, depth=2, match=4):
    require(os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
            and os.environ.get("IRONMULE_PILOT") == "0"
            and not any(k.startswith("IRONMULE_MOE_") for k in os.environ), "isolation")
    transfer = stage == "transfer"
    if transfer:
        from . import recurrent_followup as study

        design = study.design()
        require((depth, match) == (design["depth"], design["match"]), "transfer parameters")
    else:
        study = p
        design = p.design(stage, depth, match)
    slots = design["slots"]
    scope = p.trace.cpu(model, p.trace.build.LIBS["ggml-cpu"])
    source = study.sources()
    # A partial directory is a spent attempt. Never append to an old study.
    target.mkdir(mode=0o700)

    def commit(file, value):
        with (target / file).open("xb") as f:
            f.write(encode(value))
            f.flush()
            os.fsync(f.fileno())

    stamp = {"plan": design, "source": source, "hardware": scope, "time_ns": time.time_ns()}
    commit("start.json", stamp)
    tip = sha(encode(stamp))
    with closing(GgufTokenizer(str(model))) as tok:
        for i, order in enumerate(study.ORDERS):
            for label in order:
                snapshots = 0 if label in ("A", "AA") else depth
                if transfer:
                    panel = study.cases(i, label)
                    instance = study.engine(model, design, label)
                else:
                    panel = p.cases(stage, i)
                    plan = RecurrentPlan(depth, slots, match) if snapshots else None
                    instance = GgmlEngine(
                        str(model), threads=design["threads"], seqs=slots, seq_ctx=design["seq_ctx"],
                        max_rows=design["max_rows"], speculate=False, flash_attn=True, _recurrent_plan=plan,
                    )
                with closing(instance) as e:
                    # Pair adjacent equal cold prompts on CPU to exercise G1's geometry.
                    e.prefill_batch = True
                    health(e, design, snapshots)
                    state = e.kv_cell_bytes() * e.seq_ctx * e.seqs
                    for name, tasks, lead in panel:
                        result = wave(e, tok, tasks, lead)
                        health(e, design, snapshots)
                        data = {"order": i, "arm": label, "load": name, "parent": tip,
                                "state_bound": state, "observed": result}
                        if transfer:
                            data["prefix"] = list(e.events)
                            data["resident_kib"] = next(int(line.split()[1]) for line in
                                Path("/proc/self/status").read_text().splitlines() if line.startswith("VmRSS:"))
                        commit(f"{i}-{label}-{name}.json", data)
                        tip = sha(encode(data))
                        print(i, label, name, len(result["calls"]), result["verification"],
                              round(result["elapsed"] / 1e9, 3), sum(r["correct"] for r in result["rows"]),
                              len(tasks), flush=True)
    require(source == study.sources(), "source drift")
    commit("end.json", {"tip": tip, "time_ns": time.time_ns(),
                        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], match=int(sys.argv[4]) if len(sys.argv) > 4 else 4)
