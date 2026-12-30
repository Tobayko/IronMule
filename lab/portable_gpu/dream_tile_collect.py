"""One private CPU diagnostic, with the forecast sealed before either process."""

import os
import subprocess
import sys

from ironmule._experience_store import encode

from . import dream_router_collect as router
from . import dream_tile_predict as predict
from . import dream_tile_worker as worker
from .dream_match import need

panel = worker.panel
memory = predict.branch.memory
p = predict.p
private = router.private
PINS = {
    "forecast.md": "6f6863da25bf8ba34bcd6256e4af81a8b46e7e589da10c7ebc6e8148e0bf0ff8",
    "build.json": "3213effdf4226aaa302213518403818fc66b3521a1d36f28ed8b4f092b486403",
    "inputs.json": worker.INPUTS,
}


def plan(forecast):
    base = memory.study.plan({})
    return {
        "scope": {
            **base["scope"],
            **p.scope(
                "segment_memory",
                "segment_review",
                "segment_audit",
                "segment_branch",
                "tile_collect",
                "tile_worker",
                "tile_predict",
                "tile_panel",
                "tile_codegen",
                "tile_build",
            ),
        },
        "parent": predict.PARENT,
        "forecast": forecast,
        "protocol": PINS,
        "models": base["models"],
        "libraries": worker.trace.PRIVATE,
        "jobs": list(panel.jobs(True)),
        "max_workers": 2,
        "requests_per_search": 6,
        "timing": False,
        "gpu": False,
        "service_change": False,
        **p.plan.DENY,
    }


def launch(path, folder, model, job):
    need(job in ("reader", "stock"), "unknown job")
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
    if job == "reader":
        private(path)
        env.update(LD_LIBRARY_PATH=str(path), LLAMA_CPP_LIB_PATH=str(path))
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
    proc = subprocess.run(
        [sys.executable, "-B", "-m", worker.__name__, str(model), job],
        cwd=folder,
        env=env,
        check=True,
        timeout=540,
        stdout=subprocess.PIPE,
    )
    need(0 < len(proc.stdout) < 8 << 20, "unexpected record size")
    return proc.stdout


def collect(store, root, path, model):
    for k, h in PINS.items():
        memory.read(root / k, h)
    private(path)
    with p.locked(store) as db:
        deps, forecast = predict.proposal(db)
        need(
            forecast["try_width"] and not p.plan.record(db, "tile_claim"),
            "consumed or ineligible",
        )
        fixed = plan(forecast)
        folder = store / "tile"
        folder.mkdir(mode=0o700)
        save = memory.study.io.save
        save(folder / "plan.json", encode(fixed) + b"\n")
        p.claim(db, "tile_claim", fixed["scope"], fixed, deps)
        for k in ("stock", "reader"):
            save(folder / (k + ".json"), launch(path, folder, model, k))
        private(path)
        need(encode(plan(forecast)) == encode(fixed), "modified worker")
