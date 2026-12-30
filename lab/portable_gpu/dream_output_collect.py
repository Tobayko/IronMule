"""One private CPU plan bound to the previous falsified prediction."""

import os
import subprocess
import sys

from ironmule._experience_store import encode, sha

from . import dream_output_prior as prior
from . import dream_output_worker as worker
from . import dream_sequence_frontier as frontier
from .dream_match import need

panel = worker.panel
prev = frontier.memory.study
p = prev.p
PARENT = "de4018e879075e1ae7c369e11ad68e96996bb5ebb936d0e60db560c4ae96809b"
PINS = {
    "forecast.md": "084ce48724d18a3350a3d0533707fb3200fb165b51988cfc17932441ffd33df4",
    "inputs.json": worker.INPUTS,
}


def predict(edge, lesson, raw):
    need(
        sha(encode(edge)) == PARENT
        and edge == frontier.localize(lesson, raw)
        and edge["interval_only"]
        and not edge["known_cause"]
        and edge["next"]["target"] == "compare_attention_and_output_head"
        and edge["next"]["max_plans"] == 1
        and not edge["next"]["execute"]
        and not edge["next"]["allow_payment"],
        "wrong frontier",
    )
    return prior.learn(edge["differences"])


def proposal(db):
    records = [
        p.plan.record(db, "sequence_" + name)
        for name in ("frontier", "lesson", "evidence")
    ]
    edge, lesson, proof = records
    need(
        all(records)
        and edge["dependencies"] == [lesson["id"], proof["id"]]
        and lesson["dependencies"][0] == proof["id"]
        and lesson["payload"]["evidence"] == sha(encode(proof["payload"])),
        "broken parent",
    )
    return [r["id"] for r in records], predict(
        edge["payload"], lesson["payload"], db.read_artifact(proof["id"], "reader.json")
    )


def plan(forecast):
    base = prev.plan({})
    code = {
        **base["scope"],
        **p.scope(
            "sequence_frontier",
            "sequence_memory",
            "sequence_search",
            "sequence_audit",
            "output_prior",
            "output_panel",
            "output_trace",
            "output_worker",
            "output_collect",
        ),
    }
    return {
        "scope": code,
        "parent": PARENT,
        "forecast": forecast,
        "protocol": PINS,
        "models": base["models"],
        "libraries": base["libraries"],
        "jobs": {k: list(panel.jobs(k == "reader")) for k in ("stock", "reader")},
        "max_workers": 2,
        "requests_per_search": 2,
        "width_transfer": True,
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
        prev.private(path)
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
        prev.memory.read(root / k, h)
    prev.private(path)
    with p.locked(store) as db:
        deps, forecast = proposal(db)
        fixed = plan(forecast)
        need(not p.plan.record(db, "output_claim"), "consumed")
        folder = store / "output"
        folder.mkdir(mode=0o700)
        prev.save(folder / "plan.json", encode(fixed) + b"\n")
        p.claim(db, "output_claim", fixed["scope"], fixed, deps)
        for k in ("stock", "reader"):
            prev.save(folder / (k + ".json"), launch(path, folder, model, k))
        prev.private(path)
        need(encode(plan(forecast)) == encode(fixed), "changed worker")
