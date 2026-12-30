"""Collect one CPU-only GDN trace. The claim outlives a failed worker."""

import argparse
import fcntl
import os
import signal
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_delta as plan
from . import dream_prompt_worker as base

p, need, checkpoint = plan.p, plan.need, base.checkpoint


def waves(e, tok, design, folder):
    rows = base.trial.reference(e, tok, plan.tasks())
    checkpoint(folder, "reference.json", rows)
    need(
        len(rows) == 30 and all(row[-1] == "correct" for row in rows),
        "serial reference",
    )
    refs = {row[0]: row[2] for row in rows}
    e.prefill_batch = True
    data = []
    forecast = None
    for i, w, d, arms, receipt in design["schedule"]:
        if i == 1 and forecast is None:
            forecast = plan.fit(data, design)
            checkpoint(folder, "forecast.json", forecast)
        tasks = plan.panel(i, w, d)
        need(p.identity(tasks) == receipt, "enrollment")
        ids = {t.key: p.render(tok, t) for t in tasks}
        for a in arms:
            with patch.object(base.profile, "Trace", plan.trace.Trace):
                row = base.measure(e, ids, tasks, a)
            row.update(index=i, width=w, direction=d)
            data.append(row)
            checkpoint(folder, f"wave-{len(data):02}.json", row)
            need(
                row["elapsed"] <= design["deadline_ns"]
                and all(
                    j["tokens"] == refs[k] and j["reason"] == "eos"
                    for k, j in row["jobs"].items()
                ),
                "quality or deadline",
            )
            plan.calls(row)
    return {"reference": rows, "waves": data, "forecast": forecast}


def execute(gguf, design, folder):
    header = p.trace.cpu(gguf, plan.trace.BINARY)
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
        result = waves(e, tok, design, folder)
    need(p.trace.cpu(gguf, plan.trace.BINARY) == header, "changed machine")
    return {**header, "plan": sha(encode(design)), **result}


def collect(gguf, store):
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        parents, design = plan.design(db)
        need(not plan.record(db, "claim"), "consumed claim")
        plan.save(db, "claim", design["trial"], design, parents)
        folder = store / "delta"
        folder.mkdir(mode=0o700)
        raw = execute(gguf, design, folder)
        need(plan.design(db)[1] == design, "changed code")
        checkpoint(folder, "complete.json", {"raw": sha(encode(raw))})
        return raw
    finally:
        os.close(fd)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--store", type=Path, required=True)
    args = cli.parse_args()
    signal.alarm(480)
    print(encode(collect(args.model, args.store)).decode())
