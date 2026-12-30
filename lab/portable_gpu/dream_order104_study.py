"""Consume exactly one order-control proposal in a CPU-only process."""

import os
import subprocess
import sys
from pathlib import Path

from ironmule import order_control
from ironmule._experience_store import encode, sha

from . import dream_order104_worker as worker
from . import dream_switch103_memory as parent
from .dream_match import need

p = parent.p
PARSE = parent.PARSE
PARENT = "7e9f60983f927324024eeaaf68f282352d414a3cc9e1a74dab62b5699e1020ba"
PINS = {
    "protocol.md": "033f646913077a313402943025b7bce846282ba88b631e4a5443bfc73abb6962",
    "independent.py": "a835438fe3f0b95c2c2888a3c3cc94083ceecce80b4379f6da7c05093a844792",
    "reader.json": worker.READER,
    "inputs.json": worker.INPUTS,
}
pinned = parent.study.inputs.u._pinned


def deps(db):
    last = p.plan.record(db, "switch103_lesson")
    need(
        last
        and sha(encode(last["payload"])) == PARENT
        and last["payload"]["regret_audit"]["next"]
        == "separate_order_drift_from_candidate_effect"
        and last["payload"]["regret_audit"]["most_frequent_blocker"] == [11, 1]
        and last["payload"]["proposed_counterexperiment"] == order_control.design()
        and last["payload"]["retire"] is True
        and not any(last["payload"][k] for k in p.plan.DENY),
        "missing order diagnosis",
    )
    return [last["id"]]


def plan(folder):
    blobs = {k: pinned(folder / k, digest) for k, digest in PINS.items()}
    scope = p.scope(
        "order104_panel",
        "order104_worker",
        "order104_study",
        "wave_worker",
        "switch103_memory",
        "route_trace",
        "route_data",
    )
    for mod in (order_control, worker.panel.strategy_probe, worker.old.probe):
        f = Path(mod.__file__)
        scope[str(f.relative_to(p.ROOT.parent.parent))] = sha(f.read_bytes())
    design = order_control.design()
    return {
        "scope": scope,
        "reader": PARSE(blobs["reader.json"]),
        "design": design,
        "inputs": PINS,
        "prior": PARENT,
        "initial": 10,
        "late": 6,
        "answer_limit": 12,
        "exercise": "group_order_after_release",
        "model_forecast": [
            "late26_earlier",
            "late55_later",
            "late_last_first_neutral",
            "wave_end_neutral",
        ],
        "only_cpu": True,
        "paid_run": False,
        **p.plan.DENY,
    }, blobs


def collect(store, folder, model):
    need(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and not os.getenv("RUNPOD_API_KEY"),
        "CPU only",
    )
    fixed, blobs = plan(folder)
    need(
        sha(encode(worker.panel.identity()) + b"\n") == worker.READER,
        "foreign processor",
    )
    worker.trace.data.validate(model)
    target = store / "order104"
    need(not target.exists(), "study already started")
    with p.locked(store) as db:
        links = deps(db)
        need(list(db.entries())[-1]["id"] == links[0], "parent no longer current")
        p.claim(db, "order104_claim", fixed["scope"], fixed, links)
    target.mkdir(mode=0o700)
    with (target / "plan.json").open("xb") as f:
        f.write(encode(fixed) + b"\n")
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "TMPDIR",
            "IRONMULE_GGML_BINDINGS",
            "LD_LIBRARY_PATH",
            "LLAMA_CPP_LIB_PATH",
        )
    }
    env.update(
        PYTHONPATH=str(p.ROOT.parent.parent),
        HOME=str(target),
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONNOUSERSITE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        IRONMULE_GGML_GPU_LAYERS="0",
        IRONMULE_GGML_PACK="0",
        IRONMULE_PILOT="0",
        IRONMULE_W4="0",
        IRONMULE_KG="0",
        IRONMULE_GGML_REDUCTION_TRIAL="1",
        IRONMULE_GGML_THREADS="2",
        IRONMULE_GGML_SEQS="16",
        IRONMULE_GGML_SEQ_CTX="1024",
    )
    subprocess.run(
        [sys.executable, "-B", "-m", worker.__name__, str(model)],
        cwd=target,
        env=env,
        timeout=600,
        check=True,
    )
    again, files = plan(folder)
    need(blobs == files and encode(fixed) == encode(again), "changed experiment")
