"""Generate compact greedy-output reductions for a pinned private CUDA build.

The model can propose a subset of a finite, tested launch space. No source,
compiler arguments, paths or executable expressions come from training data.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

THREADS = (128, 256, 512)
PARTS = (4, 8, 16, 32, 64, 128)
DEFAULT = (256, 32)
TARGET = Path("ggml/src/ggml-cuda/ggml-cuda.cu")
BUILD = Path("src/CMakeLists.txt")
PIN = "4c48e732193316500715ef10ef7db752367c9a9d9cbb0cd72dde1720f077c121"
CMAKE_PIN = "3ad358fcd78137c551bdcd0b79698881d1515026ff2585693e898e3b85b3bec3"


def schedules():
    return [(t, p) for t in THREADS for p in PARTS]


def generate(variants=None, *, default=DEFAULT, max_rows=32, width8=False):
    """Emit the requested specializations and the default for new decode threads."""
    if type(max_rows) is not int or not 1 <= max_rows <= 128:
        raise ValueError("invalid reduction row bound")
    if type(width8) is not bool:
        raise ValueError("invalid width8 flag")
    if width8 and (max_rows < 8 or type(variants) not in (list, tuple) or len(variants) != 1
                   or variants[0] not in ((256, 64), [256, 64]) or default not in ((256, 64), [256, 64])):
        raise ValueError("width8 requires the isolated 256x64 parent and at least eight rows")
    choices = set()
    for t, p in [*(schedules() if variants is None else variants), default]:
        if type(t) is not int or type(p) is not int or t not in THREADS or p not in PARTS:
            raise ValueError("invalid reduction shape")
        choices.add((t, p))
    if width8:
        choices.add((256, 128))
    threads, parts = default
    cases = []
    for t, p in sorted(choices):
        cases.append(f"""    if (threads == {t} && parts == {p}) {{
        if (src) im_compact_partial<{t}, {p}><<<dim3({p}, rows), {t}, 0, stream>>>(src, n, partial);
        return true;
    }}""")
    source = _width8_source() if width8 else _CUDA
    return (source.replace("// GENERATED", "\n".join(cases))
            .replace("IM_DEFAULT_THREADS", str(threads))
            .replace("IM_DEFAULT_PARTS", str(parts))
            .replace("IM_MAX_ROWS", str(max_rows))).encode()


def for_trial(scope, shape):
    """Regenerate the measured image from its archived scope, never from the environment."""
    runtime = scope.get("runtime", {})
    enabled = isinstance(runtime, dict) and "width8" in runtime
    if enabled and (runtime["width8"] != "exact-eight-v1" or tuple(shape) != (256, 64)):
        raise ValueError("width8 requires the pinned reduction parent")
    return generate([shape], default=shape, width8=enabled and bool(scope.get("strategy")))


def instrument(tree, variants=None, *, default=DEFAULT, max_rows=32, width8=False):
    """Append to ggml-cuda and link the companion AM1 hook in the private tree."""
    target = Path(tree) / TARGET
    build = Path(tree) / BUILD
    original = target.read_bytes()
    cmake = build.read_bytes()
    if hashlib.sha256(original).hexdigest() != PIN or hashlib.sha256(cmake).hexdigest() != CMAKE_PIN:
        raise ValueError("unexpected upstream CUDA backend or build file")
    code = generate(variants, default=default, max_rows=max_rows, width8=width8)
    target.write_bytes(original + code)
    build.write_bytes(cmake + b"\ntarget_link_libraries(llama PRIVATE ggml-cuda)\n")
    return hashlib.sha256(code).hexdigest()


def _width8_source():
    """Freeze the trained exact-width probe. Keep the parent and both kernels intact."""
    state = _CUDA.index("static thread_local")
    start = _CUDA.index("static bool im_compact_start(")
    setter = _CUDA.index('extern "C"', start)
    run = _CUDA.index("static bool im_compact_run(")
    api = _CUDA.index('extern "C"', run)
    body = _CUDA[run:api]
    launch = "    if (!im_compact_start("
    success = "    return true;"
    if body.count(launch) != 1 or body.count("partial, im_parts, out") != 1 or body.count(success) != 1:
        raise ValueError("changed CUDA reduction ABI")
    body = body.replace(launch, """    const bool use_probe = im_probe_selected(rows);
    const int im_threads = use_probe ? 256 : 256;
    const int im_parts = use_probe ? 128 : 64;
""" + launch)
    body = body.replace(success, """    if (use_probe) im_width8_calls.fetch_add(1, std::memory_order_relaxed);
""" + success)
    # The optional appended oracle allocates rows * im_parts entries. Define
    # its upper bound after the run function so its local selection is distinct.
    return (_CUDA[:state] + _CUDA[start:setter] + _WIDTH8 + body + _CUDA[api:]
            + "static constexpr int im_parts = 128;\n")


_WIDTH8 = r"""
#include <atomic>
#include <cstdint>
static std::atomic<uint64_t> im_width8_calls{0};
extern "C" __attribute__((visibility("default")))
uint64_t ironmule_width8_calls(void) {
    return im_width8_calls.load(std::memory_order_relaxed);
}
extern "C" __attribute__((visibility("default")))
int ironmule_reduce_set(int threads, int parts) {
    // Reset and parent selection both leave the isolated policy frozen.
    return ((!threads && !parts) || (threads == 256 && parts == 64)) ? 0 : -1;
}
static bool im_probe_selected(int rows) { return rows == 8; }
"""


_CUDA = r"""
// IronMule compact greedy results. Source and scratch stay on the backend's
// stream. A non-finite value or an unsupported tensor requests full logits.
using im_key = unsigned long long;
static __device__ __forceinline__ im_key im_compact_key(float x, unsigned i) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) >= 0x7f800000u) return ~0ull;
    if ((bits & 0x7fffffffu) == 0) bits = 0; // signed zero is a tie
    const unsigned rank = bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
    return (im_key(rank) << 32) | (~i); // lowest original token wins ties
}
static __device__ __forceinline__ im_key im_compact_warp(im_key v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        const im_key b = __shfl_down_sync(0xffffffffu, v, d);
        v = b > v ? b : v;
    }
    return v;
}
template<int Threads, int Parts>
static __global__ void im_compact_partial(const float * src, int n, im_key * partial) {
    __shared__ im_key lanes[Threads / 32];
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    const float * row = src + size_t(blockIdx.y) * n;
    im_key best = 0;
    for (unsigned i = blockIdx.x * Threads + threadIdx.x; i < unsigned(n); i += Parts * Threads) {
        const im_key key = im_compact_key(row[i], i);
        best = key > best ? key : best;
    }
    best = im_compact_warp(best);
    if (!lane) lanes[warp] = best;
    __syncthreads();
    if (warp == 0) {
        best = im_compact_warp(lane < Threads / 32 ? lanes[lane] : 0);
        if (!lane) partial[blockIdx.y * Parts + blockIdx.x] = best;
    }
}
static __global__ void im_compact_finish(const im_key * partial, int parts, int32_t * tokens) {
    im_key best = 0;
    for (int i = threadIdx.x; i < parts; i += 32) {
        const im_key v = partial[blockIdx.x * parts + i];
        best = v > best ? v : best;
    }
    best = im_compact_warp(best);
    if (threadIdx.x == 0) tokens[blockIdx.x] = (best == ~0ull || !best) ? -1 : int(~unsigned(best));
}
static thread_local int im_threads = IM_DEFAULT_THREADS, im_parts = IM_DEFAULT_PARTS;
static bool im_compact_start(int threads, int parts, const float * src, int rows, int n,
                             im_key * partial, cudaStream_t stream) {
// GENERATED
    return false;
}
extern "C" __attribute__((visibility("default")))
int ironmule_reduce_set(int threads, int parts) {
    if (!threads && !parts) { threads = IM_DEFAULT_THREADS; parts = IM_DEFAULT_PARTS; }
    if (!im_compact_start(threads, parts, nullptr, 0, 0, nullptr, nullptr)) return -1;
    im_threads = threads;
    im_parts = parts;
    return 0;
}
static bool im_compact_run(const float * src, int rows, int n, im_key * partial, int32_t * out,
                           int32_t * tokens, cudaStream_t stream) {
    if (!im_compact_start(im_threads, im_parts, src, rows, n, partial, stream)) return false;
    if (cudaGetLastError() != cudaSuccess) return false;
    im_compact_finish<<<rows, 32, 0, stream>>>(partial, im_parts, out);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(tokens, out, rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    // A poisoned stream cannot safely produce even the stock output.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < rows; ++i) {
        if (tokens[i] < 0 || tokens[i] >= n) {
            for (int j = 0; j < rows; ++j) tokens[j] = -1;
            return false;
        }
    }
    return true;
}
extern "C" __attribute__((visibility("default")))
bool ironmule_reduce_cuda(ggml_backend_t backend, const ggml_tensor * logits, int rows, int n, int32_t * tokens) {
    if (!backend || !ggml_backend_is_cuda(backend) || !logits || !tokens ||
        rows < 1 || rows > IM_MAX_ROWS || n < 1 || n > (1<<26) || logits->ne[0] != n ||
        ggml_nelements(logits) != int64_t(rows)*n || logits->type != GGML_TYPE_F32 ||
        !logits->data || !ggml_is_contiguous(logits)) return false;
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = logits->view_src ? logits->view_src->buffer : logits->buffer;
    if (ctx->device != 0 || !buf || buf->buft != ggml_backend_cuda_buffer_type(ctx->device)) return false;
    ggml_cuda_set_device(ctx->device);
    struct im_workspace {
        im_key * data = nullptr;
        ~im_workspace() {
            if (data) {
                ggml_cuda_set_device(0);
                (void) cudaFree(data);
            }
        }
    };
    static thread_local im_workspace work;
    constexpr size_t count = IM_MAX_ROWS * 128;
    if (!work.data && cudaMalloc(&work.data, count*sizeof(im_key) + IM_MAX_ROWS*sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return im_compact_run((const float *)logits->data, rows, n, work.data,
                          (int32_t *)(work.data + count), tokens, ctx->stream());
}
"""
