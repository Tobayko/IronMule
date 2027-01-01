"""Bounded offline build and sanitizer replay. Run in an isolated worker only."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import expert_order_cuda as code
from . import expert_order_study as study
from .dream_match import need

TOOLS = {
    "include/cuda_runtime.h": "1aaa84ed2ac4086acdf908390e4f742d28ecfb1bca94766944b9691fb2d47a13",
    "bin/nvcc": "59e4e55f9a38b78c590df1e28a69dad91052958f18a03868ca4a547c043fbba7",
    "bin/ptxas": "c960a4f238b17d5c5d3c01ad2bbc1ebd2c5aecc459cb4d223bff10b45f9b8fca",
    "bin/cudafe++": "55e0cf419d081730daf98bc94d8d32513fd8be78c5fb3adb0677c9bed1940a1e",
    "nvvm/bin/cicc": "411f568b8acb34a4d03285b554fa6c839956c47eba182290914c8576fa9eef66",
}
CXX = "6b3696e4dcb85e1c949c732a02befa50e3983ecf94ce7e8e58d9d503b954b79d"
HARNESS = "6850f3f53b3de4a05acda1e52999b91ed1007aa565f25b7789fdec4e5f315f29"
GROUPS = "82bc482f0e274afdb0599a0aa63d43bbaaff3f2f280ddba20b2d1d051c867192"
CASES = "9f4525333b441c4cae9795bd3ff7a71e4da623e8b5f06cb14c828574ea3d25cb"


def cpu_source(producer):
    harness = Path(__file__).with_name("expert_order.cpp").read_bytes()
    need(sha(harness) == HARNESS, "scalar harness")
    text = harness.decode()
    for arm in code.ARMS:
        text = code._once(text, "    // " + arm.upper() + "_LOOP", code.loop(producer, arm))
    return text.encode()


def workspace(tree, destination):
    """Prepare a fresh build directory inside the caller's offline sandbox."""
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" and destination.is_absolute()
         and destination == destination.resolve(), "offline workspace")
    nvcc = Path(shutil.which("nvcc")).resolve()
    for name, pin in TOOLS.items():
        need(sha((nvcc.parent.parent / name).read_bytes()) == pin, "CUDA compiler")
    cxx = Path("/usr/bin/g++")
    need(sha(cxx.read_bytes()) == CXX, "CPU compiler")
    files = code.sources(tree)
    destination.mkdir(mode=0o700)
    for name, data in files.items():
        target = destination / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)
    env = {"HOME": str(destination), "PATH": os.defpath, "LC_ALL": "C", "TMPDIR": str(destination),
           "CUDA_VISIBLE_DEVICES": "-1", "ASAN_OPTIONS": "halt_on_error=1:detect_leaks=1",
           "UBSAN_OPTIONS": "halt_on_error=1"}

    def run(args, data=b""):
        start = time.monotonic_ns()
        out = subprocess.run(args, cwd=destination, env=env, input=data, capture_output=True, timeout=180, check=False)
        if out.returncode:
            print(out.stderr.decode(errors="replace")[-1800:], file=sys.stderr)
        need(out.returncode == 0, "offline tool failed")
        return out, time.monotonic_ns() - start

    return files, nvcc, cxx, run


def sanitize(destination, cxx, run, program, replay, fields):
    (destination / "check.cpp").write_bytes(program)
    _, host_build = run([cxx, "-std=c++20", "-O1", "-fno-omit-frame-pointer", "-fno-pie", "-no-pie",
                         "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "check.cpp", "-o", "check"])
    executed, host_test = run(["./check"], replay)
    need(not executed.stderr and re.fullmatch(rb"\d+( \d+)*\n", executed.stdout), "sanitizer output")
    counts = dict(zip(fields, map(int, executed.stdout.split()), strict=True))
    return counts, host_build, host_test


def compile_flags(macro, path, name):
    return [*code.layout_lab.SERVICE_FLAGS, "-D" + macro, "-I/cuda/include",
            "-isystem", "/sysroot/include/x86_64-linux-gnu", "-isystem", "/sysroot/include",
            "-I/cuda/targets/x86_64-linux/include", "-Xptxas=-v", "-c", path, "-o", name]


def build(tree, inputs, destination, *, trained=False):
    need(type(trained) is bool, "study mode")
    groups = study.collect(inputs)
    replay = study.cases(groups)
    need(sha(encode(groups)) == GROUPS and sha(replay) == CASES, "study inputs")
    files, nvcc, cxx, run = workspace(tree, destination)
    parent = files[code.PRODUCER]
    program = cpu_source(parent)
    if trained:
        from . import expert_order_emit as emit

        rule = emit.select(groups)
        program = emit.harness(program, rule)
        replay += emit.cases()
    fields = ("assignments", "descriptors", "columns", "empty")
    counts, host_build, host_test = sanitize(destination, cxx, run, program, replay, fields)
    need(counts["assignments"] == 2 * 6 * 511 + sum(study.COUNTS.values()) + 144 * trained, "truncated replay")
    result = {
        "compiler": TOOLS, "cxx": CXX, "groups": GROUPS, "inputs": sha(replay), "program": sha(program),
        "check": counts, "host_build_ns": host_build, "host_test_ns": host_test,
        "arms": {}, "linked": False, "invoked": False, **study.DENY,
    }
    print("sanitizers", counts, flush=True)
    if trained:
        result["training"] = emit.PLAN
    arms = ("trained",) if trained else code.ARMS
    for arm in arms:
        source = (emit.cuda(parent, files[code.DISPATCH], rule) if trained
                  else code.generate(parent, files[code.DISPATCH], arm))
        path = "src/ggml-cuda/order.cu"
        (destination / path).write_bytes(source)
        name = arm + ".o"
        flags = compile_flags(code.MACRO, path, name)
        completed, duration = run([nvcc, *flags])
        image = (destination / name).read_bytes()
        log = completed.stderr.decode()
        (destination / (arm + ".log")).write_text(log)
        need(image.startswith(b"\x7fELF") and "sm_86" in log and "mm_ids_helper" in log
             and "im_order" in log and not completed.stdout, "missing producer")
        record = {"source": sha(source), "object": sha(image), "compile_ns": duration,
                  "bytes": len(image), "log": sha(completed.stderr), "flags": flags}
        result["arms"][arm] = record
        print(arm, record["object"], flush=True)
    need(len({x["object"] for x in result["arms"].values()}) == len(arms), "aliased build")
    with (destination / "build.json").open("xb") as file:
        file.write(encode(result))
    return result


if __name__ == "__main__":
    need(len(sys.argv) == 4 or len(sys.argv) == 5 and sys.argv[4] == "--trained", "build arguments")
    build(*map(Path, sys.argv[1:4]), trained=len(sys.argv) == 5)
