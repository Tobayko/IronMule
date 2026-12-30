"""Consume the single CPU-only companion follow-up proposed by Dream."""

import os
import subprocess
import sys

from ironmule._experience_store import encode, sha

from . import dream_prefill_build as build
from . import dream_prefill_worker as worker
from . import dream_route_lesson as prior
from .dream_match import need

p, c = prior.p, prior.c
PARENT = "794c3ae4d351ddffd3d008130432c32f6aac0fd6c849b681799a0ae93d322c7d"
PINS = {
    "forecast.md": "3fc28ed4acf78b47f45ad9a4af7c2a36d88679f65d58e9cad7ed6ba907d74d8d",
    "build.json": "22b55632fd8d7d344485fa38a57bc5e16587647822ced2c790ecd4ced10ba3a7",
}
MODES = ("stock", "reader")


def plan():
    return {
        "scope": {
            **p.scope(
                "prefill_build",
                "prefill_trace",
                "prefill_worker",
                "prefill_collect",
                "route_trace",
                "route_data",
                "route_lesson",
            ),
            "cpp": c.data.digest(build.SOURCE),
        },
        "parent": PARENT,
        "protocol": PINS,
        "models": [c.data.FULL, c.data.EXCERPT],
        "panel": c.trace.PANEL,
        "original": prior.PINS["flash.json"],
        "jobs": {k: list(worker.panels(k == "reader")) for k in MODES},
        "max_processes": 2,
        "repeat_reversed_once": True,
        "forecast": {
            "threshold": 8,
            "threshold_controls": [7, 9],
            "null": "constant_zero",
            "positive": "first_input_matched_down_rank_changes",
            "serial_invariance": True,
            "fallback_invariance": True,
            "copy_cache_and_both_logits": True,
        },
        "gpu": False,
        "service_change": False,
        "time_comparison": False,
        **p.plan.DENY,
    }


def parent(db):
    row = p.plan.record(db, "companion_lesson")
    need(
        row
        and sha(encode(row["payload"])) == PARENT
        and row["payload"]["followup"]["max_plans"] == 1
        and row["payload"]["followup"]["target"]
        == "separate_joint_prefill_from_the_first_attention_cache"
        and sha(db.read_artifact(row["id"], "flash.json")) == prior.PINS["flash.json"],
        "missing companion lesson",
    )
    return row["id"]


def run(folder, model, profile, library, mode):
    need(mode in MODES, "job not planned")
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
        HOME=str(folder),
        CUDA_VISIBLE_DEVICES="-1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONNOUSERSITE="1",
        IRONMULE_GGML_GPU_LAYERS="0",
        IRONMULE_GGML_PACK="0",
        IRONMULE_PILOT="0",
        IRONMULE_W4="0",
        IRONMULE_KG="0",
        IRONMULE_GGML_REDUCTION_TRIAL="1",
    )
    if mode == "reader":
        need(
            library.is_absolute()
            and not library.is_symlink()
            and ":" not in str(library)
            and {v.name for v in library.iterdir()}
            == {"control.so", "read.o", build.LIB}
            and c.data.digest(library / build.LIB) == worker.observe.READER,
            "unrecognized reader",
        )
        env["LD_LIBRARY_PATH"] = str(library) + ":" + env["LD_LIBRARY_PATH"]
    job = subprocess.run(
        [sys.executable, "-B", "-m", worker.__name__, str(model), str(profile), mode],
        env=env,
        cwd=folder,
        timeout=420,
        check=True,
        stdout=subprocess.PIPE,
    )
    need(0 < len(job.stdout) < 4 << 20, "unexpected record size")
    return job.stdout


def collect(store, model, profile, root):
    for k, d in PINS.items():
        c.host.old.prior.artifact(root / k, d)
    fixed = plan()
    with p.locked(store) as db:
        deps = [parent(db)]
        need(not p.plan.record(db, "prefill_claim"), "consumed")
        folder = store / "prefill"
        folder.mkdir(mode=0o700)
        c.save(folder / "plan.json", encode(fixed) + b"\n")
        p.claim(db, "prefill_claim", fixed["scope"], fixed, deps)
        for k in MODES:
            c.save(
                folder / (k + ".json"), run(folder, model, profile, root / "reader", k)
            )
