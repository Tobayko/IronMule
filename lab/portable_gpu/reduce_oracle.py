"""Exercise generated GPU reductions directly on adversarial float rows."""
import ctypes
import math
import statistics
from pathlib import Path

import numpy as np

from ironmule.reduce_codegen import TARGET, schedules

_TEST = r"""
#include <chrono>

extern "C" __attribute__((visibility("default")))
int ironmule_reduce_measure(const float * host, int rows, int n, int32_t * tokens,
                            int repeats, double * samples) {
    if (!host || !tokens || rows < 1 || rows > 32 || n < 1 || n > (1<<20) ||
        repeats < 0 || repeats > 128 || (repeats && !samples)) return -1;
    float * src = nullptr;
    im_key * partial = nullptr;
    int32_t * out = nullptr;
    const size_t size = sizeof(float) * rows * n;
    CUDA_CHECK(cudaMalloc(&src, size));
    CUDA_CHECK(cudaMalloc(&partial, size_t(rows)*im_parts*sizeof(im_key)));
    CUDA_CHECK(cudaMalloc(&out, rows*sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(src, host, size, cudaMemcpyHostToDevice));
    bool ok = im_compact_run(src, rows, n, partial, out, tokens, nullptr);
    for (int i = 0; ok && i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        ok = im_compact_run(src, rows, n, partial, out, tokens, nullptr);
        const auto stop = std::chrono::steady_clock::now();
        samples[i] = std::chrono::duration<double, std::micro>(stop - start).count();
    }
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(partial));
    CUDA_CHECK(cudaFree(src));
    return int(ok);
}

extern "C" __attribute__((visibility("default")))
int ironmule_reduce_test(const float * host, int rows, int n, int32_t * tokens) {
    return ironmule_reduce_measure(host, rows, n, tokens, 0, nullptr);
}
"""


def instrument(tree):
    target = Path(tree) / TARGET
    source = target.read_text()
    if "static bool im_compact_run(" not in source:
        raise ValueError("missing reduction")
    if "int ironmule_reduce_test(" in source:
        raise ValueError("reduction oracle is already installed")
    with target.open("a") as out:
        out.write(_TEST)


def verify(handle, variants=None):
    setter = handle.ironmule_reduce_set
    setter.argtypes, setter.restype = [ctypes.c_int] * 2, ctypes.c_int
    fn = handle.ironmule_reduce_test
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    count = fallbacks = 0
    rng = np.random.default_rng(42)
    try:
        for t, p in schedules() if variants is None else variants:
            if setter(t, p) != 0:
                raise RuntimeError("missing CUDA specialization")
            for n in (1, 31, 128, 4099, 248320):
                x = rng.standard_normal((8, n), dtype=np.float32)
                x[0] = -1
                x[1, 0] = x[1, -1] = 100
                x[2] = -0.
                x[2, -1] = 0.
                x[3] = -np.abs(x[3])
                x[4, -1] = 1e30
                x[5] = -np.finfo(np.float32).max
                x[6] = 0.
                x[6, -1] = np.nextafter(np.float32(0.), np.float32(1.))
                out = np.empty(len(x), dtype=np.int32)
                if fn(x.ctypes.data, len(x), n, out.ctypes.data) != 1 or not np.array_equal(out, x.argmax(1)):
                    raise RuntimeError("argmax mismatch")
                count += len(x)
            for bad in (np.nan, np.inf, -np.inf):
                x[3, -1] = bad
                if fn(x.ctypes.data, len(x), n, out.ctypes.data) != 0 or np.any(out != -1):
                    raise RuntimeError("nonfinite rows must fall back")
                fallbacks += 1
        return {"matched": count, "fallback_batches": fallbacks}
    finally:
        if setter(0, 0) != 0:
            raise RuntimeError("reset failed")


def calibrate(handle, variants):
    """Measure synchronous CUDA output, including the token copy, after a warmup."""
    setter = handle.ironmule_reduce_set
    setter.argtypes, setter.restype = [ctypes.c_int] * 2, ctypes.c_int
    measure = handle.ironmule_reduce_measure
    measure.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    measure.restype = ctypes.c_int
    vocab = 248320
    rng = np.random.default_rng(42)
    reference = rng.standard_normal((16, vocab), dtype=np.float32)
    results = []
    try:
        for threads, parts in variants:
            if setter(threads, parts) != 0:
                raise RuntimeError("missing CUDA specialization")
            for rows in (1, 2, 4, 8, 16):
                source = reference[:rows]
                tokens = np.empty(rows, dtype=np.int32)
                samples = (ctypes.c_double * 21)()
                if (measure(source.ctypes.data, rows, vocab, tokens.ctypes.data, len(samples), samples) != 1
                        or not np.array_equal(tokens, source.argmax(axis=1))):
                    raise RuntimeError("calibration argmax mismatch")
                if any(not math.isfinite(sample) or sample <= 0 for sample in samples):
                    raise RuntimeError("invalid calibration timing")
                results.append({"threads": threads, "parts": parts, "rows": rows, "us": statistics.median(samples)})
        return results
    finally:
        if setter(0, 0) != 0:
            raise RuntimeError("reset failed")
