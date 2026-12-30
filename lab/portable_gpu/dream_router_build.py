"""Private two-factor CPU build retaining the byte-identical original baseline."""

import shutil
import subprocess
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_sequence_build as first
from .dream_match import need

SOURCE = Path(__file__).with_name("dream_router_probe.cpp")


def build(native, stock, dest):
    dest.mkdir(mode=0o700)
    original = first.build(native, stock, dest / "earlier")
    src = native / "ggml/src"
    base = stock / "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu"
    objects = [base / (k + ".o") for k in first.previous.OBJECTS]
    deps = [
        stock / "bin/libggml-base.so.1.0.0",
        Path("/usr/lib/gcc/x86_64-linux-gnu/14/libgomp.so"),
        Path("/usr/lib/x86_64-linux-gnu/libpthread.a"),
    ]
    dig = first.TRACE.data.digest

    def run(*args):
        subprocess.run(
            ["/usr/bin/c++", *args],
            check=True,
            cwd=dest,
            timeout=45,
            env={"PATH": "/usr/bin:/bin", "TMPDIR": str(dest)},
        )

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
        "router.o",
    )
    lib = first.previous.LIB
    run(
        "-fPIC",
        "-O3",
        "-DNDEBUG",
        "-shared",
        "-Wl,-soname," + lib,
        "-o",
        lib,
        *objects,
        "earlier/read.o",
        "router.o",
        "-Wl,--wrap=" + first.previous.SYMBOL,
        "-Wl,--wrap=llamafile_sgemm",
        "-Wl,-z,defs",
        "-Wl,-rpath," + str(stock / "bin") + ":",
        *deps,
    )
    reader = dig(dest / lib)
    isolated = dest / "private"
    isolated.mkdir(mode=0o700)
    for k, h in {**first.TRACE.LIBS, "libggml-cpu": reader}.items():
        name = k + ".so.1"
        shutil.copyfile(
            dest / lib if name == lib else stock / "bin" / name, isolated / name
        )
        need(dig(isolated / name) == h, "wrong reader")
        (isolated / (k + ".so")).symlink_to(name)
    return {
        "build": sha(encode(original)),
        "stock": original["stock"],
        "earlier": original["reader"],
        "probe": dig(SOURCE),
        "reader": reader,
        "cpu_only": True,
    }
