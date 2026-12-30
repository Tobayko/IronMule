"""Opt-in lab measurement. Require the previous diagnosis and spend one claim."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_ready as plan
from . import dream_wave_study as parent

need = plan.need


def worker(model, design):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "plan.json"
        path.write_bytes(encode(design))
        env = {
            k: os.environ[k] for k in ("IRONMULE_GGML_BINDINGS", "LLAMA_CPP_LIB_PATH")
        }
        env.update(
            HOME=work,
            TMPDIR=work,
            PATH=os.defpath,
            PYTHONNOUSERSITE="1",
            PYTHONPATH=str(plan.wave.prior.trial.native.ROOT),
            LD_LIBRARY_PATH=env["LLAMA_CPP_LIB_PATH"],
            CUDA_VISIBLE_DEVICES="-1",
            IRONMULE_GGML_GPU_LAYERS="0",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            IRONMULE_GGML_THREADS="2",
            IRONMULE_GGML_REDUCTION_TRIAL="1",
            IRONMULE_GGML_PACK="0",
            IRONMULE_PILOT="0",
            IRONMULE_W4="0",
            IRONMULE_KG="0",
        )
        for k, digest in plan.trace.build.LIBS.items():
            for suffix in (".so", ".so.1"):
                need(
                    sha(
                        (
                            Path(env["LLAMA_CPP_LIB_PATH"]) / ("lib" + k + suffix)
                        ).read_bytes()
                    )
                    == digest,
                    "native library",
                )
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "lab.portable_gpu.dream_ready_probe",
                str(model),
                str(path),
            ],
            env=env,
            cwd=plan.wave.prior.trial.native.ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            timeout=120,
            check=True,
        ).stdout


def execute(db, run):
    db.verify()
    anchor, design = plan.design(db)
    scope = plan.scope("probe", "collect")
    need(
        not any(plan.record(db, k) for k in ("claim", "result")), "spent control sweep"
    )
    db.append("ready.claim", scope, design, dependencies=[anchor])
    raw = run(design)
    need(
        encode(json.loads(raw)) + b"\n" == raw
        and plan.scope("probe", "collect") == scope,
        "measurement source drift",
    )
    return raw


def collect(model, store):
    parent.review(model, store)
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        return execute(db, lambda design: worker(model.resolve(strict=True), design))
    finally:
        os.close(fd)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--store", required=True, type=Path)
    p.add_argument("--collect", action="store_true", required=True)
    opt = p.parse_args()
    sys.stdout.buffer.write(collect(opt.model, opt.store))
