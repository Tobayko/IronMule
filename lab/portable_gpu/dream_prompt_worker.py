"""Cold fixed-slot controls and separate operator probes, with one claim per mode."""

import argparse
import fcntl
import os
import signal
import sys
import time
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_prompt as plan
from . import dream_prompt_forecast as model
from . import dream_prompt_profile as profile
from . import dream_ready_trial as trial
from .dream_cross_trial import checkpoint

need, p = plan.need, plan.p


def measure(e, inputs, tasks, arm):
    from ironmule.ggml_engine import Job

    trial.prev.check(e)
    before = p.trace.probe._counts(e)
    observed = arm in ("P", "R")
    joined = arm in ("P", "J")
    slots = []
    markers = []
    jobs = []
    streams = []
    order = [t.key for t in tasks]
    for t in tasks:
        events = []
        streams.append(events)
        jobs.append(
            Job(
                inputs[t.key].copy(),
                t.limit,
                emit=lambda token, stream=events: stream.append(
                    (token, time.monotonic_ns())
                ),
            )
        )
    groups = e._prefill_groups

    def layout(fresh):
        blocks = list(groups(fresh))
        flat = [item for block in blocks for item in block]
        need(
            [len(g) for g in blocks] == [2, 2, 2, 2]
            and all(
                j is job and i == slot and keep == 0
                for i, ((slot, j, keep), job) in enumerate(zip(flat, jobs, strict=True))
            ),
            "slot layout",
        )
        slots.extend(seq for seq, _, _ in flat)
        yield from blocks[:3]
        # All six preceding jobs have emitted. The time before this point
        # stays in the global metrics, even in the stock control arms.
        markers.append(time.monotonic_ns())
        if joined:
            yield blocks[3]
        else:
            # run() holds the first singleton until the final call of the
            # step. Visit it last in execution, preserving 6 then 7.
            yield blocks[3][1:]
            yield blocks[3][:1]

    with ExitStack() as stack:
        stack.enter_context(patch.object(e, "_prefill_groups", layout))
        if observed:
            trace = profile.Trace(joined, order, 0)
            stack.enter_context(
                patch.object(e, "_decode_batch", trace.wrap(e._decode_batch))
            )
        start = time.monotonic_ns()
        if observed:
            trace.start = start
        served = e.run(jobs, admit=None)
        elapsed = time.monotonic_ns() - start
    trial.prev.check(e)
    need(slots == list(range(8)) and len(markers) == 1, "wrong boundary")
    records = {}
    for t, slot, j, out, events in zip(
        tasks, slots, jobs, served, streams, strict=True
    ):
        need(
            out is j
            and not j.reused
            and j.ids == inputs[t.key]
            and j.tokens == [v for v, _ in events],
            "delivery",
        )
        records[t.key] = {
            "batch": 0,
            "slot": slot,
            "admit": 0,
            "first": j.first_ns - start,
            "finished": j.finished_ns - start,
            "ticks": [n - start for _, n in events],
            "reason": j.reason,
            "tokens": j.tokens,
        }
    return {
        "arm": arm,
        "elapsed": elapsed,
        "order": order,
        "boundary": markers[0] - start,
        "jobs": records,
        "calls": trace.calls if observed else [],
        "profile": trace.profile if observed else [],
        "counts": {k: x - before[k] for k, x in p.trace.probe._counts(e).items()},
    }


def waves(e, tok, mode, design, folder):
    rows = trial.reference(e, tok, plan.tasks())
    checkpoint(folder, "reference.json", rows)
    raw = {"reference": rows, "waves": [], "forecast": None, "stopped": None}
    if not all(row[-1] == "correct" for row in rows):
        raw["stopped"] = "reference"
        return raw
    ref = {row[0]: row[2] for row in rows}
    e.prefill_batch = True
    for index, width, d, arms, receipt in design["schedule"][mode]:
        if mode == "stock" and index == 1 and raw["forecast"] is None:
            raw["forecast"] = model.fit(raw["waves"], design)
            checkpoint(folder, "forecast.json", raw["forecast"])
        tasks = plan.panel(index, width, d)
        need(p.identity(tasks) == receipt, "enrollment")
        ids = {t.key: p.render(tok, t) for t in tasks}
        for arm in arms:
            print(mode, index, width, d, arm, file=sys.stderr, flush=True)
            row = measure(e, ids, tasks, arm)
            row.update(index=index, width=width, direction=d)
            raw["waves"].append(row)
            checkpoint(folder, f"wave-{len(raw['waves']):02}.json", row)
            need(row["elapsed"] <= design["deadline_ns"], "budget")
            if any(
                j["tokens"] != ref[k] or j["reason"] != "eos"
                for k, j in row["jobs"].items()
            ):
                raw["stopped"] = "quality"
                return raw
    return raw


def execute(gguf, mode, design, folder):
    digest = plan.STOCK if mode == "stock" else plan.PROFILER
    header = plan.trace.cpu(gguf, digest)
    from ironmule.ggml_engine import GgmlEngine
    from ironmule.gguf_tokenizer import GgufTokenizer

    with (
        closing(GgufTokenizer(str(gguf))) as tok,
        closing(
            GgmlEngine(
                str(gguf),
                seqs=16,
                seq_ctx=1024,
                threads=2,
                speculate=False,
                kv_unified=False,
                flash_attn=True,
            )
        ) as e,
    ):
        need(
            not e.prefill_batch
            and not e.policy
            and not e._moe_ordered
            and os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
            and not any(k.startswith("IRONMULE_MOE_") for k in os.environ),
            "fixture",
        )
        result = waves(e, tok, mode, design, folder)
    need(plan.trace.cpu(gguf, digest) == header, "changed machine")
    return {**header, "plan": sha(encode(design)), "mode": mode, **result}


def collect(gguf, store, mode):
    need(mode in ("stock", "profile"), "worker mode")
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        parents, design = plan.design(db)
        need(not plan.record(db, mode + "_claim"), "consumed claim")
        if mode == "profile":
            stock = plan.record(db, "stock_claim")
            need(
                stock
                and stock["payload"] == design
                and (store / "stock" / "complete.json").is_file(),
                "missing stock run",
            )
            parents = [stock["id"]]
        plan.save(db, mode + "_claim", design["trial"], design, parents)
        folder = store / mode
        folder.mkdir(mode=0o700)
        raw = execute(gguf, mode, design, folder)
        need(plan.design(db)[1] == design, "changed code")
        if raw["stopped"] is None:
            checkpoint(folder, "complete.json", {"raw": sha(encode(raw))})
        return raw
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--mode", choices=("stock", "profile"), required=True)
    args = parser.parse_args()
    signal.alarm(900)
    print(encode(collect(args.model, args.store, args.mode)).decode())
