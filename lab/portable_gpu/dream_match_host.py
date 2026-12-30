"""Check the exact generated Q4 arithmetic under a signed host DP4A emulation."""

import shutil
import tempfile
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_match_cuda as cuda
from .dream_match import need

FIXTURE = "24845edb92d0529e7b4b6b790166cc23695491c56e6e1e75b174726178587051"


def source(stock, vec):
    unit = cuda.generate(stock, vec, "reuse").decode()
    helpers = unit[
        unit.index(
            "static __device__ __forceinline__ float im_fold_impl("
        ) : unit.index('extern "C" __global__ __launch_bounds__')
    ]
    begin = unit.index("    int    u[2*QR4_K];", unit.index("void im_probe("))
    end = unit.index(
        "#pragma unroll\n        for (int i = 0; i < c_rows_per_block;", begin
    )
    names = ["vec_dot_q4_K_q8_1_impl_vmmq", "vec_dot_q4_K_q8_1"]
    ref = "\n".join(cuda.dot(vec.decode(), name) for name in names)
    template = Path(__file__).with_suffix(".cpp").read_bytes()
    need(sha(template) == FIXTURE, "host fixture changed")
    both = cuda.sub(template.decode(), "// INSERT_FUNCTIONS", ref + "\n" + helpers)
    return cuda.sub(both, "// INSERT_LOAD", unit[begin:end]).encode()


def verify(tree):
    compiler = shutil.which("g++")
    need(compiler, "missing C++ compiler")
    folder = tree / "ggml/src/ggml-cuda"
    stock, vec = [folder / name for name in ("mmvq.cu", "vecdotq.cuh")]
    need(
        all(
            not f.is_symlink() and f.is_file() and f.stat().st_size <= 1 << 20
            for f in (stock, vec)
        ),
        "inputs",
    )
    raw = source(stock.read_bytes(), vec.read_bytes())
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        (root / "check.cpp").write_bytes(raw)
        run = cuda.layout_lab._run
        flags = [
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-fno-strict-aliasing",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
        ]
        run([compiler, *flags, "check.cpp", "-o", "check"], root)
        out = run(["./check"], root, timeout=10)
        need(out == b"131072\n", "missing host comparisons")
        return {
            "fixture": FIXTURE,
            "host_code": sha(raw),
            "checks": int(out),
            "flags": flags,
            "tool": run([compiler, "-dumpfullversion"], root).decode().strip(),
            "gpu": False,
            "service": False,
        }
