"""Bounded offline campaign. One isolated library per process, no retries."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import recurrent_native as n
from . import recurrent_native_review as audit

need = n.need


def run(model, libraries, folder, compiler_pin, plan_pin):
    """Call only inside a dedicated offline worker with an external wall cap."""
    settings = n.manifest()
    build, digest = audit.load(libraries, "build.json")
    need(compiler_pin == digest and sha(encode(settings)) == plan_pin
         and libraries.is_absolute() and libraries.resolve() == libraries
         and folder.is_absolute() and folder.resolve() == folder
         and model.resolve() == model, "launch pins")
    folder.mkdir(mode=0o700)

    def commit(file, data):
        with (folder / file).open("xb") as f:
            f.write(encode(data))
            f.flush()
            os.fsync(f.fileno())
        return sha(encode(data))

    start = time.time_ns()
    print("start", commit("start.json", {"plan": settings, "build": build, "created": start}), flush=True)
    records = {}
    previous = start

    def execute(step, label):
        nonlocal previous
        dest = folder / f"{step}-{label}.json"
        name = n.VARIANTS[label]
        location = libraries / name
        need(location.resolve() == location and not dest.exists() and not dest.is_symlink()
             and all(sha((location / f"lib{k}.so.1").read_bytes()) == v for k, v in {
                 **n.build.native.LIBS, "llama": build["arms"][name]["llama"],
                 "ggml-cpu": build["observer"]["binary"]}.items()), "library identity")
        env = {
            "PATH": os.defpath, "HOME": str(folder), "LC_ALL": "C.UTF-8", "PYTHONNOUSERSITE": "1",
            "LD_LIBRARY_PATH": str(location), "LLAMA_CPP_LIB_PATH": str(location),
            "IRONMULE_GGML_BINDINGS": os.environ["IRONMULE_GGML_BINDINGS"],
            "IRONMULE_PILOT": "0", "IRONMULE_GGML_REDUCTION_TRIAL": "1",
            "IRONMULE_GGML_GPU_LAYERS": "0", "IRONMULE_GGML_THREADS": "2",
            "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        }
        subprocess.run(
            [sys.executable, "-B", "-m", "lab.portable_gpu.recurrent_native", str(model), str(libraries),
             compiler_pin, str(dest), str(step), label],
            env=env, stdin=subprocess.DEVNULL, check=True, timeout=165,
        )
        doc, records[dest.name] = audit.load(folder, dest.name)
        audit.envelope(doc, plan_pin, build, digest, step, label, previous)
        previous = doc["ended"]
        print("checked", step, label, flush=True)
        return doc

    print(audit.probes({k: execute(-1, k) for k in audit.PREFLIGHT}), flush=True)
    for i, order in enumerate(n.ORDERS):
        for label in order:
            execute(i, label)
    need(settings == n.manifest() and audit.load(libraries, "build.json")[1] == digest, "source drift")
    print("end", commit("end.json", {"ended": time.time_ns(), "records": records}), flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), *sys.argv[4:])
