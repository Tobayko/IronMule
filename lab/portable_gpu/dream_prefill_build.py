"""Re-link the pinned CPU objects privately. No service or vendor edits."""

import subprocess
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_route_trace as trace
from .dream_match import need

SOURCE = Path(__file__).with_name("dream_prefill_probe.cpp")
OBJECTS = [
    "ggml-cpu.c",
    "ggml-cpu.cpp",
    "repack.cpp",
    "hbm.cpp",
    "quants.c",
    "traits.cpp",
    "amx/amx.cpp",
    "amx/mmq.cpp",
    "tiled/tiled.cpp",
    "tiled/tiled-kernel.cpp",
    "binary-ops.cpp",
    "unary-ops.cpp",
    "vec.cpp",
    "ops.cpp",
    "llamafile/sgemm.cpp",
    "arch/x86/quants.c",
    "arch/x86/repack.cpp",
]
SYMBOL = "ggml_compute_forward_mul_mat_id_tiled"
LIB = "libggml-cpu.so.1"


def build(native, stock, dest):
    src = native / "ggml/src"
    base = stock / "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu"
    objects = [base / (key + ".o") for key in OBJECTS]
    deps = [
        stock / "bin/libggml-base.so.1.0.0",
        Path("/usr/lib/gcc/x86_64-linux-gnu/14/libgomp.so"),
        Path("/usr/lib/x86_64-linux-gnu/libpthread.a"),
    ]
    dig = trace.data.digest
    inputs = {k: dig(v) for k, v in zip(OBJECTS, objects, strict=True)}
    inputs.update({d.name: dig(d) for d in deps})
    inputs["probe"] = dig(SOURCE)
    key = sha(encode(inputs))
    need(
        key == "7175abcbf90ecdff957af9f659d1b9d4b06bc4e5ab71fc95124e47ba28166135",
        "changed build inputs " + key,
    )
    dest.mkdir(mode=0o700)

    def run(*args):
        subprocess.run(
            ["/usr/bin/c++", *args],
            check=True,
            timeout=45,
            cwd=dest,
            env={"PATH": "/usr/bin:/bin", "TMPDIR": str(dest)},
        )

    def link(name, *extra):
        run(
            "-fPIC",
            "-O3",
            "-DNDEBUG",
            "-shared",
            "-Wl,-soname," + LIB,
            "-o",
            name,
            *objects,
            *extra,
            "-Wl,-rpath," + str(stock / "bin") + ":",
            *deps,
        )
        return dig(dest / name)

    original = link("control.so")
    need(original == trace.LIBS["libggml-cpu"], "stock link changed " + original)
    run(
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        "-O2",
        "-isystem",
        src,
        "-isystem",
        src / "ggml-cpu",
        "-isystem",
        native / "ggml/include",
        "-c",
        SOURCE,
        "-o",
        "read.o",
    )
    reader = link(LIB, "read.o", "-Wl,--wrap=" + SYMBOL)
    return {
        "inputs": inputs,
        "object_set": key,
        "stock": original,
        "reader": reader,
        "cpu_only": True,
    }
