"""Compile and assemble a standalone CUDA translation unit without running a GPU."""
from __future__ import annotations

import argparse
import ctypes as C
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ARCHES = (80, 86, 89, 90, 120)
DEFAULT_ARCH = 86
MAX_SOURCE = 2 * 1024 * 1024


def _toolkit():
    root = os.environ.get("IRONMULE_NVRTC_ROOT")
    if not root or not Path(root).is_absolute():
        raise ValueError("set IRONMULE_NVRTC_ROOT to the absolute root of the NVIDIA Python packages")
    return Path(root)


def _require_arch(arch):
    if type(arch) is not int or arch not in ARCHES:
        raise ValueError("unsupported CUDA architecture")


def _check_ptx(ptx, arch):
    _require_arch(arch)
    targets = re.findall(rb"^[ \t]*\.target[ \t]+([^\s,]+)", ptx, re.MULTILINE)
    if targets != [f"sm_{arch}".encode()]:
        raise ValueError("PTX target differs from the requested architecture")


def _check_cubin(cubin, arch):
    _require_arch(arch)
    # CUDA 12.8 emits a different ELF ABI for SM120. Select the layout
    # explicitly so a matching byte in the wrong format cannot pass.
    if (len(cubin) < 64 or cubin[:7] != b"\x7fELF\x02\x01\x01"
            or struct.unpack_from("<H", cubin, 18)[0] != 190):
        raise ValueError("invalid CUDA ELF header")
    abi = cubin[7:9]
    flags = struct.unpack_from("<I", cubin, 48)[0]
    if arch == 120:
        valid = abi == b"\x41\x08" and flags & 255 == 2 and (flags >> 8) & 255 == arch
    else:
        valid = abi == b"\x33\x07" and flags & 255 == arch
    if not valid:
        raise ValueError("cubin is not a CUDA ELF for the requested architecture")


def _function(lib, name, *parameters):
    fn = getattr(lib, name)
    fn.argtypes = parameters
    fn.restype = C.c_int
    return fn


def compile_ptx(source: bytes, name: str, *, arch: int = DEFAULT_ARCH) -> bytes:
    _require_arch(arch)
    if len(source) > MAX_SOURCE or b"\0" in source:
        raise ValueError("the CUDA source must be at most 2 MiB and contain no NUL bytes")
    libraries = _toolkit() / "cuda_nvrtc" / "lib"
    rtc = C.CDLL(str(libraries / "libnvrtc.so.12"))
    error_string = rtc.nvrtcGetErrorString
    error_string.argtypes, error_string.restype = (C.c_int,), C.c_char_p
    program = C.c_void_p()
    handle = C.c_void_p
    pointer = C.POINTER(handle)
    cstrs = C.POINTER(C.c_char_p)
    create = _function(rtc, "nvrtcCreateProgram", pointer, C.c_char_p, C.c_char_p, C.c_int, cstrs, cstrs)
    compile_ = _function(rtc, "nvrtcCompileProgram", handle, C.c_int, cstrs)
    destroy = _function(rtc, "nvrtcDestroyProgram", pointer)

    def check(code):
        if code:
            raise RuntimeError(error_string(code).decode("utf-8", "replace"))

    def read(label):
        size = C.c_size_t()
        check(_function(rtc, f"nvrtcGet{label}Size", handle, C.POINTER(C.c_size_t))(program, C.byref(size)))
        data = C.create_string_buffer(size.value)
        check(_function(rtc, f"nvrtcGet{label}", handle, C.c_void_p)(program, data))
        return data.raw.removesuffix(b"\0")

    check(create(C.byref(program), source, name.encode(), 0, None, None))
    try:
        options = (C.c_char_p * 2)(f"--gpu-architecture=compute_{arch}".encode(), b"--std=c++17")
        result = compile_(program, len(options), options)
        log = read("ProgramLog").decode("utf-8", "replace")
        if log.strip():
            print(log.rstrip(), file=sys.stderr)
        check(result)
        ptx = read("PTX")
        _check_ptx(ptx, arch)
        return ptx
    finally:
        destroy(C.byref(program))


def assemble(ptx: bytes, *, arch: int = DEFAULT_ARCH) -> bytes:
    _check_ptx(ptx, arch)
    ptxas = _toolkit() / "cuda_nvcc" / "bin" / "ptxas"
    with tempfile.TemporaryDirectory(prefix="assembly-") as work:
        source = Path(work) / "kernel.ptx"
        cubin = Path(work) / "kernel.cubin"
        source.write_bytes(ptx)
        run = subprocess.run([ptxas, f"--gpu-name=sm_{arch}", "-v", "-o", cubin, source],
                             capture_output=True, text=True, timeout=60, check=False)
        if run.stderr.strip():
            print(run.stderr.rstrip(), file=sys.stderr)
        if run.returncode:
            raise RuntimeError(f"ptxas rejected the PTX (exit {run.returncode})")
        targets = re.findall(r"Compiling entry function '[^']+' for '([^']+)'", run.stderr)
        if not targets or set(targets) != {f"sm_{arch}"}:
            raise RuntimeError("ptxas did not confirm the requested architecture")
        binary = cubin.read_bytes()
        _check_cubin(binary, arch)
        return binary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="path to a standalone CUDA file, or - for stdin")
    parser.add_argument("--arch", type=int, choices=ARCHES, default=DEFAULT_ARCH,
                        help="CUDA SM number for NVRTC and ptxas (default: %(default)s)")
    parser.add_argument("--ptx", type=Path, help="optionally save the compiled PTX")
    parser.add_argument("--cubin", type=Path, help="optionally save the assembled cubin")
    args = parser.parse_args(argv)
    try:
        name = "stdin.cu" if args.source == "-" else Path(args.source).name
        if args.source == "-":
            source = sys.stdin.buffer.read(MAX_SOURCE + 1)
        else:
            with Path(args.source).open("rb") as file:
                source = file.read(MAX_SOURCE + 1)
        ptx = compile_ptx(source, name, arch=args.arch)
        cubin = assemble(ptx, arch=args.arch)
        if args.ptx:
            args.ptx.write_bytes(ptx)
        if args.cubin:
            args.cubin.write_bytes(cubin)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"CUDA check failed: {exc}", file=sys.stderr)
        return 1
    print(f"SM{args.arch} CUDA check passed ({len(ptx)} PTX bytes, {len(cubin)} cubin bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
