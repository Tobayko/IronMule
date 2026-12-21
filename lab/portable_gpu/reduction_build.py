"""Generate and validate the CUDA backend in a private llama-cpp-python 0.3.38 tree."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from ironmule import modern_argmax
from ironmule import reduce_codegen as codegen

from . import reduce_oracle


def digest(data):
    return hashlib.sha256(data).hexdigest()


def controlled(args, *, timeout, data=None, log=None):
    """Keep native probes out of the parent. Bound compilation and its descendants."""
    env = {k: v for k, v in os.environ.items() if k in (
        "PATH", "HOME", "PYTHONPATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "CUDA_HOME",
        "LANG", "LLAMA_CPP_LIB_PATH", "IRONMULE_GGML_BINDINGS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
    with subprocess.Popen(args, env=env, stdin=subprocess.PIPE, start_new_session=True,
                          stdout=log or subprocess.PIPE, stderr=subprocess.STDOUT if log else None) as proc:
        try:
            stdout, _ = proc.communicate(data, timeout=timeout)
            if proc.returncode:
                raise RuntimeError(f"trial process exited with status {proc.returncode}")
            return stdout
        finally:
            # A compiler can exit while a descendant keeps stdout open.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def _generated(shape, *, width8=False):
    if width8 and not shape:
        raise ValueError("width8 cannot alter calibration")
    return codegen.generate([shape], default=shape, width8=width8) if shape else codegen.generate()


def _prepare(tree, shape, *, width8=False):
    """Only specialize a reproducible private trial. Reject arbitrary source edits."""
    target = tree / codegen.TARGET
    data = target.read_bytes()
    if digest(data) == codegen.PIN:
        for name in modern_argmax._SOURCE:
            path = tree / "src" / name
            path.with_suffix(path.suffix + ".stock").write_bytes(path.read_bytes())
        modern_argmax.instrument(tree)
        codegen.instrument(tree)
        reduce_oracle.instrument(tree)
        data = target.read_bytes()
    tail = reduce_oracle._TEST.encode()
    allowed = [(item, False) for item in [None, *codegen.schedules()]]
    allowed.append(((256, 64), True))
    for previous, adaptive in allowed:
        suffix = _generated(previous, width8=adaptive) + tail
        if data.endswith(suffix) and digest(data[:-len(suffix)]) == codegen.PIN:
            break
    else:
        raise ValueError("unexpected generated CUDA source")
    build = (tree / codegen.BUILD).read_bytes()
    link = b"\ntarget_link_libraries(llama PRIVATE ggml-cuda)\n"
    if not build.endswith(link) or digest(build[:-len(link)]) != codegen.CMAKE_PIN:
        raise ValueError("unexpected CUDA link configuration")
    with tempfile.TemporaryDirectory() as work:
        src = Path(work) / "src"
        src.mkdir()
        for name in modern_argmax._SOURCE:
            path = tree / "src" / name
            (src / name).write_bytes(path.with_suffix(path.suffix + ".stock").read_bytes())
        modern_argmax.instrument(src.parent)
        if any((src / n).read_bytes() != (tree / "src" / n).read_bytes() for n in modern_argmax._SOURCE):
            raise ValueError("modified AM1 hook")
    generated = _generated(shape, width8=width8)
    new = data[:-len(suffix)] + generated + tail
    if data != new:
        target.write_bytes(new)
    return generated


def build(tree, build_dir, shape, jobs, log, *, width8=False):
    """Configure an isolated build then relink only the selected schedule."""
    if type(jobs) is not int or not 1 <= jobs <= 64:
        raise ValueError("invalid parallel build size")
    tree, build_dir = Path(tree), Path(build_dir)
    source = _prepare(tree, shape, width8=width8)
    with log.open("ab") as output:
        if not (build_dir / "CMakeCache.txt").exists():
            controlled(["cmake", "-S", str(tree), "-B", str(build_dir), "-G", "Ninja",
                        "-DGGML_NATIVE=ON", "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_BUILD_TYPE=Release",
                        "-DLLAMA_BUILD_COMMON=OFF", "-DLLAMA_BUILD_TOOLS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                        "-DLLAMA_BUILD_TESTS=OFF", "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=native",
                        "-DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs"], log=output, timeout=1800)
        controlled(["cmake", "--build", str(build_dir), "--target", "llama", "-j", str(jobs)],
                   log=output, timeout=1800)
    return source


def probe(library, shape=None):
    raw = controlled([sys.executable, "-m", __spec__.name, str(library)], timeout=180,
                     data=json.dumps(shape).encode())
    return json.loads(raw)


def main():
    shape = json.load(sys.stdin)
    variants = [tuple(shape)] if shape else codegen.schedules()
    lib = ctypes.CDLL(sys.argv[1])
    verified = reduce_oracle.verify(lib, variants)
    timings = reduce_oracle.calibrate(lib, variants)
    print(json.dumps({"oracle": verified, "timings": timings}, allow_nan=False))


if __name__ == "__main__":
    main()
