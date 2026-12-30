"""One private CPU study. No future prompt or reference data enter a split call."""

import os
import subprocess
import sys

from ironmule._experience_store import encode, sha

from . import dream_expert_collect as io
from . import dream_prefill_build as build
from . import dream_segment_predict as predict
from . import dream_segment_worker as worker
from .dream_match import need

panel = worker.panel
p = predict.memory.p
prev = predict.memory.study
PINS = {
    "forecast.md": "7df778dad24e482f4c8bc68ee0dc72cea3873a32269dd49370f1449f272cb341",
    "inputs.json": worker.INPUTS,
    "build.json": "22b55632fd8d7d344485fa38a57bc5e16587647822ced2c790ecd4ced10ba3a7",
}


def proposal(db):
    records = [
        p.plan.record(db, "router_" + k) for k in ("lesson", "evidence", "claim")
    ]
    lesson, proof, claim = records
    need(
        all(records)
        and lesson["dependencies"] == [proof["id"], claim["id"], *claim["dependencies"]]
        and proof["dependencies"] == [claim["id"], *claim["dependencies"]]
        and sha(encode(claim["payload"]))
        == "0f84e78ad1560f179dfeb21e119cd819a6427b255ec19f8cf188c526f0a65953",
        "unlinked router diagnosis",
    )
    return [r["id"] for r in records], predict.predict(
        lesson["payload"],
        proof["payload"],
        db.read_artifact(proof["id"], "reader.json"),
    )


def plan(forecast):
    base = prev.plan({})
    code = {
        **base["scope"],
        **p.scope(
            "router_audit",
            "router_review",
            "router_memory",
            "segment_predict",
            "segment_trace",
            "segment_worker",
            "segment_panel",
            "segment_collect",
        ),
    }
    code["segment_probe"] = sha(build.SOURCE.read_bytes())
    return {
        "scope": code,
        "parent": predict.PARENT,
        "forecast": forecast,
        "protocol": PINS,
        "models": base["models"],
        "libraries": worker.trace.PRIVATE,
        "jobs": {k: list(panel.jobs(k == "reader")) for k in ("stock", "reader")},
        "max_workers": 2,
        "requests_per_search": 3,
        "timing": False,
        "gpu": False,
        "service_change": False,
        **p.plan.DENY,
    }


def private(path):
    need(
        path.is_absolute()
        and not path.is_symlink()
        and ":" not in str(path)
        and {q.name for q in path.iterdir()}
        == {k + s for k in worker.trace.PRIVATE for s in (".so", ".so.1")},
        "library layout",
    )
    for k, d in worker.trace.PRIVATE.items():
        lib = path / (k + ".so.1")
        need(
            not lib.is_symlink()
            and (path / (k + ".so")).resolve() == lib
            and worker.t.data.digest(lib) == d,
            "unverified library",
        )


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
    need(0 < len(proc.stdout) < 16 << 20, "unexpected record size")
    return proc.stdout


def collect(store, root, path, model):
    for k, h in PINS.items():
        prev.memory.read(root / k, h)
    private(path)
    with p.locked(store) as db:
        deps, forecast = proposal(db)
        fixed = plan(forecast)
        need(not p.plan.record(db, "segment_claim"), "consumed")
        folder = store / "segment"
        folder.mkdir(mode=0o700)
        io.save(folder / "plan.json", encode(fixed) + b"\n")
        p.claim(db, "segment_claim", fixed["scope"], fixed, deps)
        io.save(folder / "stock.json", launch(path, folder, model, "stock"))
        io.save(folder / "reader.z", launch(path, folder, model, "reader"))
        private(path)
        need(encode(plan(forecast)) == encode(fixed), "modified worker")
