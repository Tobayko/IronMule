"""Form a factorized prior from the preceding width ablation. One CPU claim only."""

import json
import os
import subprocess
import sys
from fractions import Fraction

from ironmule._experience_store import encode, sha

from . import dream_output_branch as branch
from . import dream_router_build as build
from . import dream_router_worker as worker
from .dream_match import need

panel = worker.panel
memory = branch.memory
prev = memory.study
p = memory.p
PARENT = "adfcfaf9b5d9603453c53e73244b27dfe0d4e5e4b5f8bc9e6a76fbd4984d2036"
PINS = {
    "forecast.md": "c45067b96188a0b85f54d1217579a6b17e0217e7278c3983c07f669b05beda90",
    "build.json": "e95dda15a29b6c67e2afaa2e7fae3b278ef03367595d4a748722cb22bdb8dcf3",
    "inputs.json": worker.INPUTS,
}


def estimate(counts, n, exact):
    need(
        type(n) is int
        and n > 0
        and len(counts) == 4
        and all(type(x) is int and 0 <= x <= n for x in [exact, *counts]),
        "invalid training totals",
    )
    old, new, wide, single = [Fraction(1 + x, 2 + n) for x in counts]
    values = [old * wide, new * wide, old * single, new * single]
    scores = dict(zip(panel.ARMS, values, strict=True))
    return {
        "pairs": n,
        "matches": counts,
        "exact": exact,
        "constant": str(Fraction(1 + exact, 2 + n)),
        "scores": {k: str(v) for k, v in scores.items()},
        "query": max(panel.ARMS[1:], key=scores.get),
        "single_is_proxy": True,
    }


def predict(edge, lesson, evidence, raw):
    need(
        sha(encode(edge)) == PARENT
        and edge == branch.derive(lesson, evidence)
        and edge["risk_grouping_retired"]
        and edge["next"]["mixed_pair_size"] == 55
        and tuple(edge["next"]["controls"]) == panel.ARMS
        and edge["next"]["max_plans"] == 1
        and not edge["next"]["execute"]
        and not edge["next"]["allow_payment"]
        and sha(raw) == memory.PINS["reader.json"],
        "unauthorized prior",
    )
    keys = memory.study.prior.KEYS
    table = {tuple(r["key"]): r["streams"] for r in json.loads(raw)}
    counts = [0] * 4
    exact = 0
    for key in keys:

        def get(arm, key=key):
            return table[(*key, arm, 0)]

        ref = get(panel.reference(key[0]))
        for i, arm in enumerate(("joint", "adaptive")):
            counts[i] += all(
                memory.audit.prefix(x["calls"][0]["trace"])
                == memory.audit.prefix(y["calls"][0]["trace"])
                for x, y in zip(get(arm), ref, strict=True)
            )
        for i, arms in enumerate((("adaptive", "adaptive"), panel.before.NARROW)):
            counts[2 + i] += all(
                get(arm)[s]["calls"][0]["trace"]["head"]
                == ref[s]["calls"][0]["trace"]["head"]
                for s, arm in enumerate(arms)
            )
        exact += all(
            memory.audit.path(x) == memory.audit.path(y)
            for x, y in zip(get("adaptive"), ref, strict=True)
        )
    return estimate(counts, len(keys), exact)


def proposal(db):
    records = [
        p.plan.record(db, "output_" + name) for name in ("branch", "lesson", "evidence")
    ]
    edge, lesson, proof = records
    need(
        all(records)
        and edge["dependencies"] == [lesson["id"], proof["id"]]
        and lesson["dependencies"][0] == proof["id"],
        "invalid descent",
    )
    return [r["id"] for r in records], predict(
        edge["payload"],
        lesson["payload"],
        proof["payload"],
        db.read_artifact(proof["id"], "reader.json"),
    )


def plan(forecast):
    base = prev.plan({})
    code = {
        **base["scope"],
        **p.scope(
            "output_memory",
            "output_branch",
            "output_scope",
            "output_review",
            "output_audit",
            "router_build",
            "router_trace",
            "router_panel",
            "router_worker",
            "router_collect",
        ),
    }
    code["router_probe"] = sha(build.SOURCE.read_bytes())
    return {
        "scope": code,
        "parent": PARENT,
        "forecast": forecast,
        "protocol": PINS,
        "models": base["models"],
        "libraries": worker.trace.PRIVATE,
        "jobs": {k: list(panel.jobs(k == "reader")) for k in ("stock", "reader")},
        "max_workers": 2,
        "requests_per_search": 2,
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
    need(0 < len(proc.stdout) < 8 << 20, "unexpected record size")
    return proc.stdout


def collect(store, root, path, model):
    for k, h in PINS.items():
        memory.read(root / k, h)
    private(path)
    with p.locked(store) as db:
        deps, forecast = proposal(db)
        fixed = plan(forecast)
        need(not p.plan.record(db, "router_claim"), "consumed")
        folder = store / "router"
        folder.mkdir(mode=0o700)
        prev.prev.save(folder / "plan.json", encode(fixed) + b"\n")
        p.claim(db, "router_claim", fixed["scope"], fixed, deps)
        for k in ("stock", "reader"):
            prev.prev.save(folder / (k + ".json"), launch(path, folder, model, k))
        private(path)
        need(encode(plan(forecast)) == encode(fixed), "modified worker")
