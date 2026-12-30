"""Trusted controller for the fixed, CPU-only 55/55 study."""

import json
import sys
import time
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_inner105_profile as profile
from . import dream_inner105_sandbox as box
from .dream_match import need

ENV = {
    "PYTHONPATH": "/src",
    "PYTHONNOUSERSITE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "CUDA_VISIBLE_DEVICES": "-1",
    "IRONMULE_GGML_GPU_LAYERS": "0",
    "IRONMULE_GGML_BINDINGS": "/bindings",
    "LLAMA_CPP_LIB_PATH": "/libexec",
    "LD_LIBRARY_PATH": "/libexec",
    "IRONMULE_GGML_REDUCTION_TRIAL": "1",
    "IRONMULE_GGML_PACK": "0",
    "IRONMULE_PILOT": "0",
    "IRONMULE_W4": "0",
    "IRONMULE_KG": "0",
    "IRONMULE_GGML_SEQS": "16",
    "IRONMULE_GGML_SEQ_CTX": "1024",
    "IRONMULE_GGML_THREADS": "2",
}


def execute(src, paths, args, output=None, timeout=120):
    runtime = Path(sys.base_prefix)
    mounts = {str(runtime): runtime, "/src": src, "/venv": Path(sys.prefix), **paths}
    return box.run(
        ["/venv/bin/python", "-B", *args], mounts, output, env=ENV, timeout=timeout
    )


def compile_native(src, native, stock, out, unit, data):
    need(unit in ("ggml-cpu.c", "repack.cpp"), "unsupported unit")
    input_file = out.with_suffix(".source")
    with input_file.open("xb") as f:
        f.write(data)
    out.mkdir(mode=0o700)
    program = """from pathlib import Path
import json,sys,subprocess
original=subprocess.run
# The isolated filesystem has no /etc/alternatives.
def compiler(args, **kwargs):
    tools={"/usr/bin/cc":"/usr/bin/gcc","/usr/bin/c++":"/usr/bin/g++"}
    return original([tools[args[0]], *args[1:]], **kwargs)
from lab.portable_gpu.dream_native_cpu import _compile
subprocess.run=compiler
print(json.dumps(_compile(Path('/native'),Path('/build'),Path('/out'),sys.argv[1],Path('/input').read_bytes())))"""
    before = time.monotonic_ns()
    run = execute(
        src,
        {"/native": native, "/build": stock, "/input": input_file},
        ["-c", program, unit],
        out,
    )
    elapsed = time.monotonic_ns() - before
    info = json.loads(run.stdout)
    need(
        info["source"] == sha(data)
        and info["unit"] == unit
        and info["objects"] == profile.build.OBJ_HASH,
        "build receipt",
    )
    binary = out / "bin" / "libggml-cpu.so.1"
    need(
        not binary.is_symlink()
        and binary.resolve() == binary
        and sha(binary.read_bytes()) == info["binary"],
        "compiled digest",
    )
    return {**info, "elapsed_ns": elapsed}


def worker(src, bindings, model, folder, info, module, *extra, timeout=120):
    need(module in ("profile", "trial"), "unknown study")
    result = execute(
        src,
        {"/bindings": bindings, "/model": model, "/libexec": folder},
        ["-m", "lab.portable_gpu.dream_inner105_" + module, info["binary"], *extra],
        timeout=timeout,
    )
    payload = json.loads(result.stdout)
    need(
        result.stdout == encode(payload) + b"\n"
        and payload["identity"]["native"]["libggml-cpu"] == info["binary"],
        "inconsistent worker output",
    )
    return payload
