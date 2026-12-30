"""Rank expert grouping from a rejected companion study and issue one bounded CPU test."""

import json
import os
import subprocess
import sys
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_sequence_build as build
from . import dream_sequence_worker as worker
from .dream_match import need

panel = worker.panel
p = panel.p
PARENT = "6dc8c3bf17f3a36d00c4ed9172e35f9b629d00e150f74ae986fc909c4defda1e"
PINS = {
    "forecast.md": "093223207e39f761fdfbe1dce9d40efcf4ff314a6ac7584bf9371948c797fb11",
    "build.json": "19837134dd181e42b68be3eddae7ccfc59be213966d24592abb38ad4d8ee6ec9",
    "inputs.json": worker.INPUTS,
}
memory = panel.guard.memory
save = memory.study.c.save


def rank(rows, threshold):
    need(type(threshold) is int and 2 <= threshold <= 17, "unidentified prior")
    scores = {k: [0, 0] for k in panel.ARMS}
    panels = []
    for row in rows:
        seed, mode, kind, mask = row["key"]
        if row["reverse"] or kind != "joint" or mask != 7:
            continue
        panels.append([seed, mode])
        for condition in row["states"]:
            for block in condition["layers"]:
                ids = bytes.fromhex(block["ids"])
                mid = len(ids) // 2
                need(mid == 8 * (149 if mode == "copy2" else 26), "bad parent geometry")
                x, y = Counter(ids[:mid]), Counter(ids[mid:])
                for expert in x.keys() & y.keys():
                    a, b = x[expert], y[expert]
                    if a + b >= threshold:
                        scores["joint"][0] += sum(n for n in (a, b) if n < threshold)
                    if min(a, b) < threshold <= max(a, b):
                        scores["minimum"][0] += max(a, b)
                        scores["adaptive"][1] += 1
                    if max(a, b) >= threshold:
                        scores["split"][1] += 1
    need(
        panels == [[s, w] for s in worker.t.data.SEEDS for w in ("copy2", "tail2")],
        "wrong prior",
    )
    order = sorted(panel.ARMS, key=scores.get)
    return {
        "threshold": threshold,
        "scores": scores,
        "order": order,
        "anchor": "joint",
        "query": next(a for a in order if a != "joint"),
    }


def decision(guard, proof, raw):
    need(
        sha(encode(guard)) == PARENT
        and guard["invariance_implies_fidelity_falsified"]
        and guard["followup"]["test"] == "per_sequence_expert_counts"
        and guard["followup"]["reject_same_fixture"]
        and guard["followup"]["max_plans"] == 1
        and not guard["followup"]["execute"]
        and sha(encode(proof)) == guard["parent"]
        and sha(raw) == memory.PINS["reader.json"],
        "different or missing guard",
    )
    learned = proof["report"]["book"]["count_model"]
    need(learned["unique"] and len(learned["optima"]) == 1, "ambiguous transfer")
    return rank(json.loads(raw), learned["optima"][0])


def proposal(db):
    guard = p.plan.record(db, "prefill_guard")
    evidence = p.plan.record(db, "prefill_evidence")
    need(
        guard and evidence and guard["dependencies"][1] == evidence["id"],
        "missing linked evidence",
    )
    raw = db.read_artifact(evidence["id"], "reader.json")
    return [guard["id"], evidence["id"]], decision(
        guard["payload"], evidence["payload"], raw
    )


def plan(forecast):
    code = p.scope(
        "sequence_build",
        "sequence_panel",
        "sequence_trace",
        "sequence_worker",
        "sequence_collect",
        "prefill_trace",
        "prefill_worker",
        "prefill_build",
        "prefill_guard",
        "route_trace",
        "route_data",
    )
    code["probe"] = worker.t.data.digest(build.SOURCE)
    code["tokenizer"] = worker.t.data.digest(
        p.ROOT.parent.parent / "ironmule/gguf_tokenizer.py"
    )
    code["factual"] = worker.t.data.digest(
        p.ROOT.parent.parent / "ironmule/factual_gate.py"
    )
    return {
        "scope": code,
        "parent": PARENT,
        "forecast": forecast,
        "protocol": PINS,
        "models": [worker.t.data.FULL, worker.t.data.EXCERPT],
        "libraries": worker.trace.PRIVATE,
        "jobs": {k: list(panel.jobs(k == "reader")) for k in ("stock", "reader")},
        "max_workers": 2,
        "budget": 2,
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
    need(0 < len(proc.stdout) < 4 << 20, "unexpected record size")
    return proc.stdout


def collect(store, root, path, model):
    for k, h in PINS.items():
        memory.read(root / k, h)
    private(path)
    with p.locked(store) as db:
        deps, forecast = proposal(db)
        fixed = plan(forecast)
        need(not p.plan.record(db, "sequence_claim"), "consumed")
        folder = store / "sequence"
        folder.mkdir(mode=0o700)
        save(folder / "plan.json", encode(fixed) + b"\n")
        p.claim(db, "sequence_claim", fixed["scope"], fixed, deps)
        for k in ("stock", "reader"):
            save(folder / (k + ".json"), launch(path, folder, model, k))
        private(path)
