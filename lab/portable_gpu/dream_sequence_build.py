"""Private per-sequence reader linked to the identical stock CPU objects."""

import shutil
import subprocess
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_prefill_build as previous
from .dream_match import need

SOURCE = Path(__file__).with_name("dream_sequence_probe.cpp")
TRACE = previous.trace
INPUTS = "7b21fad8cc5fd7d8bcdf934fc14c59ba17054d5683b6a289181dbb59ab2779d0"


def build(native, stock, dest):
    src = native / "ggml/src"
    base = stock / "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu"
    objects = [base / (k + ".o") for k in previous.OBJECTS]
    deps = [
        stock / "bin/libggml-base.so.1.0.0",
        Path("/usr/lib/gcc/x86_64-linux-gnu/14/libgomp.so"),
        Path("/usr/lib/x86_64-linux-gnu/libpthread.a"),
    ]
    dig = TRACE.data.digest
    inputs = {k: dig(v) for k, v in zip(previous.OBJECTS, objects, strict=True)}
    inputs.update({d.name: dig(d) for d in deps})
    inputs["probe"] = dig(SOURCE)
    key = sha(encode(inputs))
    need(key == INPUTS, "unapproved objects " + key)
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
            "-Wl,-soname," + previous.LIB,
            "-o",
            name,
            *objects,
            *extra,
            "-Wl,-rpath," + str(stock / "bin") + ":",
            *deps,
        )
        return dig(dest / name)

    original = link("control.so")
    need(original == TRACE.LIBS["libggml-cpu"], "stock link changed")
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
    reader = link(
        previous.LIB, "read.o", "-Wl,--wrap=" + previous.SYMBOL, "-Wl,-z,defs"
    )
    isolated = dest / "private"
    isolated.mkdir(mode=0o700)
    for k, h in {**TRACE.LIBS, "libggml-cpu": reader}.items():
        name = k + ".so.1"
        lib = isolated / name
        shutil.copyfile(
            dest / name if k == "libggml-cpu" else stock / "bin" / name, lib
        )
        need(dig(lib) == h, "wrong private library")
        (isolated / (k + ".so")).symlink_to(name)
    return {
        "inputs": inputs,
        "object_set": key,
        "stock": original,
        "reader": reader,
        "cpu_only": True,
    }
