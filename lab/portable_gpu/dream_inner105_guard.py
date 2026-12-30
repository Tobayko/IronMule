"""Language comparison only for the signed-byte eligibility scan, on fixtures."""

import ctypes as C
import itertools
import json
import os
import resource
import time
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_inner105_codegen as gen
from . import dream_inner105_run as controller
from .dream_match import need

RUST = r"""
#[no_mangle]
pub unsafe extern "C" fn eligible(ptr: *const u8, k: usize, n: usize) -> i32 {
    if n==0 {return 1;}
    if k==0 || k>128 || n>192 {return 0;}
    let data=std::slice::from_raw_parts(ptr,k*n*34);
    for block in data.chunks_exact(34) {
        if block[2..].contains(&128) {return 0;}
    }
    1
}
"""


def cpp():
    predicate = "static bool im105_supported"
    need(gen.HEADER.count(predicate) == 1, "missing candidate check")
    return (
        """
#include <immintrin.h>
#include <cstdint>
struct block_q8_0 { uint16_t scale; int8_t qs[32]; };
static_assert(sizeof(block_q8_0)==34);
"""
        + predicate
        + gen.HEADER.split(predicate)[1]
        + """
extern "C" int eligible(const block_q8_0 *p,size_t k,size_t n) {
    if(!n) return 1;
    return k && k<=128 && n<=192 && im105_supported(p,k,k,n);
}
"""
    )


def python_scan(data, k, n):
    if n == 0:
        return 1
    if not (0 < k <= 128 and 0 < n <= 192):
        return 0
    return int(
        all(
            128 not in data[start + 2 : start + 34]
            for start in range(0, n * k * 34, 34)
        )
    )


def scan():
    os.sched_setaffinity(0, {0})
    handlers = {"python": python_scan}
    for lang in ("cpp", "rust"):
        func = C.CDLL(f"/{lang}/guard.so").eligible
        func.argtypes = [C.c_char_p, C.c_size_t, C.c_size_t]
        func.restype = C.c_int
        handlers[lang] = func
    # Deliberately include -128 in the two scale bytes, which must be skipped.
    clean = b"\x80\x80" + bytes(range(32))
    for pos in range(68):
        value = bytearray(clean * 2)
        value[pos] = 128
        expected = int(pos % 34 < 2)
        need(
            all(f(bytes(value), 2, 1) == expected for f in handlers.values()),
            "guard mismatch",
        )
    # Cross product of weights and activations, including the path on which
    # the stock signed negate would wrap. Bias-corrected dots use int32.
    errors = []
    for a in range(-128, 128):
        for b in range(-128, 128):
            signed = (((-b if a < 0 else b) + 128) % 256) - 128
            if (a + 128) * b - 128 * b != abs(a) * signed:
                errors.append((a, b))
    need(errors == [(v, -128) for v in range(-128, 0)], "signed-byte edge")
    costs = {lang: [] for lang in handlers}
    # K=2048 / 32 weights per block, two 55-token prompts.
    full = clean * (64 * 110)
    for k, n, data in ((1, 0, b""), (64, 110, full), (64, 110, full[:-1] + b"\x80")):
        for lang, f in handlers.items():
            need(f(data, k, n) == int(data != full[:-1] + b"\x80"), "wrong long result")
        durations = {lang: [] for lang in handlers}
        runs = 16 if n else 2048
        for order in itertools.permutations(handlers):
            for lang in order:
                f = handlers[lang]
                start = time.monotonic_ns()
                total = sum(f(data, k, n) for _ in range(runs))
                ns = time.monotonic_ns() - start
                need(total == (0 if n and data[-1] == 128 else runs), "bad scan")
                durations[lang].append(ns / runs)
        for lang, values in durations.items():
            costs[lang].append({"ns_per_call": values, "median": median(values)})
    return {
        "costs": costs,
        "edge_cases": len(errors),
        "values": 65536,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "fixture": True,
        "adopt": False,
    }


def compare(src, root, rust):
    builds = {}
    mounts = {}
    for lang, source in (("cpp", cpp()), ("rust", RUST)):
        out = root / lang
        out.mkdir(mode=0o700)
        file = out.with_suffix(".source")
        with file.open("xb") as f:
            f.write(source.encode())
        argv = (
            [
                "/usr/bin/g++",
                "-x",
                "c++",
                "-O3",
                "-std=c++20",
                "-march=native",
                "-shared",
                "-fPIC",
            ]
            if lang == "cpp"
            else [
                "/rust/bin/rustc",
                "-O",
                "--edition=2021",
                "-C",
                "target-cpu=native",
                "-C",
                "linker=/usr/bin/gcc",
                "--crate-type=cdylib",
                "--crate-name",
                "guard",
            ]
        )
        paths = {"/input": file}
        if lang == "rust":
            paths["/rust"] = rust
        start = time.monotonic_ns()
        controller.box.run(
            [*argv, "/input", "-o", "/out/guard.so"], paths, out, timeout=60
        )
        builds[lang] = {
            "elapsed_ns": time.monotonic_ns() - start,
            "source": sha(source.encode()),
            "binary": sha((out / "guard.so").read_bytes()),
        }
        mounts["/" + lang] = out
    data = json.loads(controller.execute(src, mounts, ["-m", __name__]).stdout)
    return {"builds": builds, **data}


if __name__ == "__main__":
    print(encode(scan()).decode())
