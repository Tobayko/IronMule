"""Compile the four research graphs in a disposable, offline CPU worker.

Inputs are the 0.3.38 source archive and pinned local link objects. Use an
empty work directory. Never replace a library from a service installation.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_native_cpu as native
from . import dream_restore146 as restore
from . import recurrent_codegen as gen

need = native.need
ARCHIVE = "0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f"
ROOT = "llama_cpp_python-0.3.38/vendor/llama.cpp/"
OBJECTS = "f8b9e80ecb82f9be054269fc3bf623d2f44d8b942aa39422b1bcd0c9bf0b19b5"
UNITY = ("clip", "clover-moe", "codeshell", "cogvlm", "cohere2", "cohere2moe", "command-r", "dbrx",
         "deci", "deepseek", "deepseek2", "deepseek2ocr", "deepseek32", "deepseek4", "deepseek41",
         "delta-net-base")
UNITS = {gen.CONV: "llama-graph.cpp.o", gen.DELTA: "Unity/unity_1_cxx.cxx.o"}
FLAGS = ("-DGGML_BACKEND_SHARED", "-DGGML_SHARED", "-DGGML_USE_CPU", "-DLLAMA_BUILD",
         "-DLLAMA_SHARED", "-Dllama_EXPORTS", "-O3", "-DNDEBUG", "-fPIC", "-std=gnu++17")


def extract(archive, dest):
    with archive.open("rb") as f:
        need(hashlib.file_digest(f, "sha256").hexdigest() == ARCHIVE, "archive")
        f.seek(0)
        dest.mkdir(mode=0o700)
        with tarfile.open(fileobj=f, mode="r:gz") as t:
            for m in t:
                if not m.name.startswith(ROOT) or not m.isfile():
                    continue
                path = Path(m.name[len(ROOT):])
                if path.parts[0] not in ("src", "ggml", "include") or path.suffix not in (
                    ".h", ".hpp", ".cpp", ".c", ".inl", ".inc"
                ):
                    continue
                need(not path.is_absolute() and ".." not in path.parts and not m.issym(), "source path")
                target = dest / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(m) as raw, target.open("xb") as out:
                    shutil.copyfileobj(raw, out)


def _objects(build):
    root = build / "src/CMakeFiles/llama.dir"
    obj = {k: root / k for k in restore.OBJECTS}
    need(sha(encode({k: sha(v.read_bytes()) for k, v in obj.items()})) == OBJECTS, "link set")
    return obj


def build(archive, parent, out):
    need(out.is_absolute() and out == out.resolve() and parent.resolve() != out, "build directory")
    out.mkdir(mode=0o700)
    original = _objects(parent)
    native.objects(parent)
    code = out / "source"
    extract(archive, code)
    sources = {k: (code / k).read_bytes() for k in gen.ORIGINAL}
    variants = {k: gen.generate(sources, k) for k in gen.ARMS}
    probe = out / "observer"
    probe.mkdir()
    report = {"proof": gen.proof(), "archive": ARCHIVE, "link_set": OBJECTS, "arms": {},
              "compiler": sha(Path("/usr/bin/c++").read_bytes()), "generated": {}}
    raw = (code / "ggml/src/ggml-cpu/ggml-cpu.c").read_bytes()
    report["observer"] = native._compile(code, parent, probe, "ggml-cpu.c", gen.instrument(raw))
    objects = {}
    env = {"HOME": str(out), "PATH": os.defpath, "LC_ALL": "C", "TMPDIR": str(out)}
    flags = ["-I" + str(code / q) for q in ("src", "src/models", "include", "ggml/include")]

    def run(args):
        start = time.monotonic_ns()
        subprocess.run(["/usr/bin/c++", *args], cwd=out, env=env, timeout=160, check=True)
        return time.monotonic_ns() - start

    for arm, replacement in variants.items():
        dest = out / arm
        dest.mkdir()
        relink = dict(original)
        for key, raw in replacement.items():
            digest = sha(raw)
            if digest not in objects:
                source = dest / Path(key).name
                source.write_bytes(raw)
                if key == gen.DELTA:
                    unit = dest / "unity_1_cxx.cxx"
                    names = [code / "src/models" / (u + ".cpp") for u in UNITY[:-1]] + [source]
                    unit.write_text("".join(f'#include "{name}"\n' for name in names))
                else:
                    unit = source
                obj = dest / Path(UNITS[key]).name
                elapsed = run([*FLAGS, *flags, "-c", str(unit), "-o", str(obj)])
                objects[digest] = obj
                report["generated"][digest] = {"unit": key, "object": sha(obj.read_bytes()), "compile_ns": elapsed}
            relink[UNITS[key]] = objects[digest]
        for name in ("ggml", "ggml-base", "ggml-cpu"):
            shutil.copyfile(probe / "bin" / f"lib{name}.so.1", dest / f"lib{name}.so.1")
        target = dest / "libllama.so.1"
        elapsed = run(["-fPIC", "-O3", "-DNDEBUG", "-shared", "-Wl,-soname,libllama.so.1", "-Wl,-z,defs",
                       "-o", str(target), *map(str, relink.values()), "-Wl,-rpath,$ORIGIN",
                       *(str(dest / f"lib{lib}.so.1") for lib in ("ggml", "ggml-cpu", "ggml-base"))])
        for lib in native.LIBS:
            (dest / f"lib{lib}.so").symlink_to(f"lib{lib}.so.1")
        report["arms"][arm] = {"llama": sha(target.read_bytes()), "link_ns": elapsed,
                               "units": {k: sha(v) for k, v in replacement.items()}}
        print(arm, report["arms"][arm]["llama"], flush=True)
    need(_objects(parent) == original and len(objects) == 4
         and len({r["llama"] for r in report["arms"].values()}) == 4, "incomplete build")
    native.objects(parent)
    with (out / "build.json").open("xb") as f:
        f.write(encode(report))
    return report


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
