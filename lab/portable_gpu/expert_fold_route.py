"""Compile and run the actual SM86 host guard with synthetic metadata only."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import expert_fold_subset_review as review
from .dream_match import need

base = review.base
code = review.subset.code
PIN = "5ff0ba7fcb524caab1a907613328fec098a159660033b53f76070cf6b0ad8650"
RUNTIME = "548012438f65d00ecc28c30bd4a11ca6b090cc8773a990174ccc33e0b81aa966"
SOURCE = "src/ggml-cuda/route.cu"


def render(files):
    probe = Path(__file__).with_suffix(".cu").read_bytes()
    need(sha(probe) == PIN, "guard fixture")
    data = review.previous.read(review.DATA, review.PIN)
    arm = review.subset.ARM
    raw = review.subset.source(files, arm, None)
    need(sha(raw) == data["build"]["record"]["arms"][arm]["source"], "different SM86 source")
    unit = raw.decode()

    def between(start, stop):
        need(unit.count(start) == 1, "ambiguous predicate")
        offset = unit.index(start)
        return unit[offset:unit.index(stop, offset)]

    fields = {
        "PREDICATE": between("static inline bool im_fold_rows(", "\ntemplate <ggml_type"),
        "CONFIGURATION": between("static int ggml_cuda_mmq_get_J_best(", "\nvoid ggml_cuda_mul_mat_q("),
        "STRIDES": between("    const int64_t ne10_padded = GGML_PAD(ne10,", "    // With fusion dst"),
        "WIDTH": between("    int J_best        = 0;\n    int nthreads_best", "    // A tile of size J"),
        "CHOOSE": between("    const bool im_fold = [&]()", "    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec>"),
        "ACTIVATION": between("    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded", "    // Note that ne02"),
        "FINAL": between("        GGML_ASSERT(args.y && reinterpret_cast", "        im_expert_fold<16><<<"),
    }
    text = probe.decode()
    for name, body in fields.items():
        text = code._once(text, "// " + name, body.rstrip())
    need("<<<" not in text and "im_expert_fold" not in text and "cudaMalloc" not in text, "unexpected device statement")
    return text.encode(), {k: sha(v.encode()) for k, v in fields.items()}


def build(tree, folder):
    files, nvcc, cxx, run = base.tools.workspace(tree, folder)
    runtime = nvcc.parent.parent / "lib/libcudart_static.a"
    need(sha(runtime.read_bytes()) == RUNTIME, "wrong CUDA runtime")
    program, spans = render(files)
    (folder / SOURCE).write_bytes(program)
    hardening = ["-ffunction-sections", "-fdata-sections", "-fno-omit-frame-pointer",
                 "-fsanitize=address", "-fsanitize=undefined", "-fno-sanitize-recover=all"]
    flags = base.tools.compile_flags(base.gen.MACRO, SOURCE, "route.o")
    flags = ["-Xcompiler=" + arg for arg in hardening] + flags
    compiled, elapsed = run([nvcc, *flags])
    need(b"Compiling entry function" not in compiled.stderr, "unexpected device entry")
    # NVCC emits registration of constants from the original MMQ headers
    # even though this unit contains no device entry or launch.
    link = ["-Wl,--gc-sections", "-no-pie", *hardening, "route.o", str(runtime),
            "-lrt", "-pthread", "-ldl", "-o", "route"]
    _, linked = run([cxx, *link])
    result, duration = run(["./route"])
    need(not result.stderr and result.stdout == b"248 264 10416\n", "unexpected guard observations")
    faults = {}
    for arg in range(43, 49):
        p = subprocess.run(["./route", str(arg)], capture_output=True, timeout=20, cwd=folder,
                           env={"HOME": str(folder), "PATH": os.defpath, "LC_ALL": "C", "TMPDIR": str(folder)})
        need(p.returncode == -signal.SIGABRT and p.stderr == b"dispatch assertion\n" and not p.stdout,
             "expected rejection before dispatch")
        faults[str(arg)] = "assertion"
    output = {"subset": review.PIN, "program": sha(program), "spans": spans, "compiler": base.tools.TOOLS,
              "linker_driver": base.tools.CXX, "runtime": RUNTIME, "compile": flags, "link": link,
              "object": sha((folder / "route.o").read_bytes()), "host": sha((folder / "route").read_bytes()),
              "compile_ns": elapsed, "link_ns": linked, "check_ns": duration, "faults": faults,
              "counts": dict(zip(("selected", "ordinary", "rejected"), map(int, result.stdout.split()), strict=True)),
              "synthetic_metadata": True, "gpu_execution": False, **base.maps.study.DENY}
    with (folder / "route.json").open("xb") as file:
        file.write(encode(output))
    print(json.dumps(output["counts"]), sha(encode(output)), flush=True)


if __name__ == "__main__":
    need(len(sys.argv) == 3, "guard arguments")
    build(*map(Path, sys.argv[1:]))
