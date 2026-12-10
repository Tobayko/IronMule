// Q4M1 (session 23, lab prototype): MoE prompt matmuls (MUL_MAT_ID) of Q4_K / Q6_K experts on FP8 tensor cores.
//
// s22's probe: FP8 GEMMs batched over 256 experts at 238 rows run 0.91 ms a layer on an RTX PRO 6000 against MMQ's
// 3.6. Here, opt-in with IRONMULE_MOE_FP8=1, from IRONMULE_MOE_FP8_MIN rows (tokens x experts used, default 2048):
//   - each expert tensor is converted once to FP8 E4M3 with one scale per tensor (llama.cpp's to_fp16, then amax)
//     and kept in device memory beside the quantized weights;
//   - per call the rows are sorted by expert on the host (one stream sync, as llama.cpp's own fallback does), the
//     activations gathered into per-expert blocks padded to the largest count and quantized to FP8 with one scale,
//     one batched cublasLt FP8 GEMM computes every expert, and the rows are scattered back.
// Output-changing (FP8 weights and activations): it serves only through the quality gate.
#include "common.cuh"
#include "convert.cuh"

#include <cublasLt.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12000

static __global__ void q4m1_amax_f16(const half * x, int64_t n, unsigned int * out) {
    float m = 0.0f;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        m = fmaxf(m, fabsf(__half2float(x[i])));
    }
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    }
    if ((threadIdx.x & 31) == 0) {
        atomicMax(out, __float_as_uint(m));  // non-negative floats order as their bits
    }
}

static __global__ void q4m1_amax_rows(const char * x, int64_t k, int64_t rows, int64_t ne11, size_t nb11, size_t nb12,
                                      unsigned int * out) {
    float m = 0.0f;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < k * rows; i += (int64_t) blockDim.x * gridDim.x) {
        const int64_t r = i / k;
        const float * row = (const float *) (x + (r % ne11) * nb11 + (r / ne11) * nb12);
        const float v = fabsf(row[i % k]);
        m = fmaxf(m, isfinite(v) ? v : 0.0f);
    }
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    }
    if ((threadIdx.x & 31) == 0) {
        atomicMax(out, __float_as_uint(m));
    }
}

// scale = amax / 448 (at least a tiny positive value)
static __global__ void q4m1_scale(const unsigned int * amax, float * scale) {
    const float a = __uint_as_float(*amax);
    *scale = a > 0.0f ? a / 448.0f : 1.0f;
}

static __global__ void q4m1_f16_to_fp8(const half * x, __nv_fp8_e4m3 * y, int64_t n, const float * scale) {
    const float inv = 1.0f / *scale;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        y[i] = __nv_fp8_e4m3(__half2float(x[i]) * inv);
    }
}

// padded row p of the per-expert blocks takes source row src_row[p] (row r of src1: r % ne11 in dim 1, r / ne11 in
// dim 2), or zeros for -1
static __global__ void q4m1_gather(const char * x, const int32_t * src_row, __nv_fp8_e4m3 * y, int64_t k, int64_t rows,
                                   int64_t ne11, size_t nb11, size_t nb12, const float * scale) {
    const float inv = 1.0f / *scale;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < k * rows; i += (int64_t) blockDim.x * gridDim.x) {
        const int32_t r = src_row[i / k];
        float v = 0.0f;
        if (r >= 0) {
            const float * row = (const float *) (x + (r % ne11) * nb11 + (r / ne11) * nb12);
            v = row[i % k] * inv;
        }
        y[i] = __nv_fp8_e4m3(v);
    }
}

// output slot s (token s / n_used, expert slot s % n_used) takes padded row slot[s] of the GEMM result, or zeros
static __global__ void q4m1_scatter(const nv_bfloat16 * d, const int32_t * slot, char * dst, int64_t n, int64_t slots,
                                    int64_t n_used, size_t nb1, size_t nb2) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n * slots; i += (int64_t) blockDim.x * gridDim.x) {
        const int64_t s = i / n, c = i % n;
        const int32_t p = slot[s];
        float * out = (float *) (dst + (s % n_used) * nb1 + (s / n_used) * nb2);
        out[c] = p >= 0 ? __bfloat162float(d[(int64_t) p * n + c]) : 0.0f;
    }
}

// v4: one block a row, the threads walk the row (coalesced)
// src_slot[p] = token * n_used + expert slot (or -1): the row is slot % ne11 in dim 1, token in dim 2, so the same
// routing serves gate and up (ne11 1) and down (ne11 n_used)
static __global__ void q4m1_gather_rows(const char * x, const int32_t * src_slot, __nv_fp8_e4m3 * y, int64_t k,
                                        int64_t n_used, int64_t ne11, size_t nb11, size_t nb12, const float * scale) {
    const int64_t p = blockIdx.x;
    const int32_t v = src_slot[p];
    const float inv = 1.0f / *scale;
    const float * row = v >= 0 ? (const float *) (x + ((v % n_used) % ne11) * nb11 + (v / n_used) * nb12) : nullptr;
    for (int64_t c = threadIdx.x; c < k; c += blockDim.x) {
        y[p * k + c] = __nv_fp8_e4m3(row ? row[c] * inv : 0.0f);
    }
}

static __global__ void q4m1_scatter_rows(const nv_bfloat16 * d, const int32_t * slot, char * dst, int64_t n,
                                         int64_t n_used, size_t nb1, size_t nb2) {
    const int64_t s = blockIdx.x;
    const int32_t p = slot[s];
    float * out = (float *) (dst + (s % n_used) * nb1 + (s / n_used) * nb2);
    for (int64_t c = threadIdx.x; c < n; c += blockDim.x) {
        out[c] = p >= 0 ? __bfloat162float(d[(int64_t) p * n + c]) : 0.0f;
    }
}

// v4: the three MUL_MAT_IDs of a layer (gate, up, down) share their expert ids, and gate and up their input. The
// routing (stream sync, sort, index upload) is done once for consecutive calls with the same ids tensor, and the
// FP8 input once for consecutive calls with the same src1; both live in device buffers kept between calls.
struct q4m1_route {
    const ggml_tensor * ids = nullptr;
    const void * ids_data = nullptr;
    int64_t tokens = 0, rows = 0, total = 0, slots = 0;
    std::vector<std::pair<int64_t, int64_t>> extra;
    std::vector<int64_t> extra_at;
    int32_t * index = nullptr;
    size_t index_cap = 0;
    const void * x_src = nullptr;
    int64_t x_k = 0;
    __nv_fp8_e4m3 * x8 = nullptr;
    size_t x8_cap = 0;
    float * xs = nullptr;  // scale, amax bits
};
static q4m1_route q4m1_r;

template <typename T>
static T * q4m1_grow(T * p, size_t & cap, size_t need) {
    if (need <= cap) {
        return p;
    }
    if (p != nullptr) {
        CUDA_CHECK(cudaFree(p));
    }
    T * q = nullptr;
    CUDA_CHECK(cudaMalloc(&q, need * sizeof(T)));
    cap = need;
    return q;
}

struct q4m1_weights {
    __nv_fp8_e4m3 * w = nullptr;
    float * scale = nullptr;
};

static std::mutex q4m1_mutex;
static std::unordered_map<const void *, q4m1_weights> q4m1_cache;

static bool q4m1_enabled() {
    static const bool on = getenv("IRONMULE_MOE_FP8") && atoi(getenv("IRONMULE_MOE_FP8")) != 0;
    return on;
}

static int64_t q4m1_min_rows() {
    static const int64_t v = getenv("IRONMULE_MOE_FP8_MIN") ? atoll(getenv("IRONMULE_MOE_FP8_MIN")) : 2048;
    return v;
}

bool ironmule_q4m1_applies(const ggml_tensor * dst) {
    if (!q4m1_enabled()) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE &&
           (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) && ggml_is_contiguous(src0) &&
           src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) &&
           src0->ne[0] % 16 == 0 && src0->ne[1] % 16 == 0 && src1->ne[3] == 1 && dst->ne[3] == 1 &&
           ggml_get_src_scale(dst, 0) == nullptr && ids->ne[0] * src1->ne[2] >= q4m1_min_rows();
}

static const q4m1_weights * q4m1_get_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * src0) {
    std::lock_guard<std::mutex> lock(q4m1_mutex);
    auto it = q4m1_cache.find(src0->data);
    if (it != q4m1_cache.end()) {
        return &it->second;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t n = ggml_nelements(src0);
    q4m1_weights w;
    if (cudaMalloc(&w.w, n) != cudaSuccess || cudaMalloc(&w.scale, sizeof(float) * 2) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;  // out of device memory: llama.cpp's own path serves
    }
    half * tmp = nullptr;
    if (cudaMalloc(&tmp, n * sizeof(half)) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(w.w);
        cudaFree(w.scale);
        return nullptr;
    }
    ggml_get_to_fp16_cuda(src0->type)(src0->data, tmp, n, stream);
    unsigned int * amax = (unsigned int *) (w.scale + 1);
    CUDA_CHECK(cudaMemsetAsync(amax, 0, sizeof(unsigned int), stream));
    q4m1_amax_f16<<<1024, 256, 0, stream>>>(tmp, n, amax);
    q4m1_scale<<<1, 1, 0, stream>>>(amax, w.scale);
    q4m1_f16_to_fp8<<<4096, 256, 0, stream>>>(tmp, w.w, n, w.scale);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(tmp);
    return &(q4m1_cache[src0->data] = w);
}

// cublasLt's heuristic for one FP8 GEMM shape, asked once (s23: a query a call left the GPU idle after the sync)
static bool q4m1_algo(cublasLtHandle_t lt, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
                      cublasLtMatrixLayout_t ld, cublasLtMatmulPreference_t pref, int64_t K, int64_t N, int64_t rows,
                      int64_t batch, cublasLtMatmulAlgo_t * algo) {
    static std::unordered_map<uint64_t, std::pair<bool, cublasLtMatmulAlgo_t>> cache;
    const uint64_t key = (uint64_t) K << 48 ^ (uint64_t) N << 32 ^ (uint64_t) rows << 12 ^ (uint64_t) batch;
    auto it = cache.find(key);
    if (it == cache.end()) {
        cublasLtMatmulHeuristicResult_t res;
        int found = 0;
        const bool ok = cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, ld, ld, pref, 1, &res, &found) == CUBLAS_STATUS_SUCCESS && found > 0;
        it = cache.emplace(key, std::make_pair(ok, res.algo)).first;
    }
    *algo = it->second.second;
    return it->second.first;
}

#define Q4M1_LT(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    GGML_LOG_ERROR("q4m1: cublasLt %d at line %d\n", (int) s_, __LINE__); return false; } } while (0)

bool ironmule_q4m1_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ironmule_q4m1_applies(dst)) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const q4m1_weights * w = q4m1_get_weights(ctx, src0);
    if (w == nullptr) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t K = src0->ne[0], N = src0->ne[1], E = src0->ne[2];
    const int64_t n_used = ids->ne[0], tokens = src1->ne[2], ne11 = src1->ne[1];
    const int64_t slots = n_used * tokens;

    q4m1_route & R = q4m1_r;
    const bool same_route = R.ids == ids && R.ids_data == ids->data && R.tokens == tokens && R.slots == slots;
    if (!same_route) {
        std::vector<char> ids_host(ggml_nbytes(ids));
        CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> count(E, 0);
        for (int64_t t = 0; t < tokens; ++t) {
            for (int64_t j = 0; j < n_used; ++j) {
                const int32_t e = *(const int32_t *) (ids_host.data() + t * ids->nb[1] + j * ids->nb[0]);
                if (e >= 0 && e < E) {
                    count[e]++;
                }
            }
        }
        // the padded rows an expert, R: the count of the 9th busiest expert (a multiple of 16). s23: the routing is
        // very uneven (one expert can take every token of a call), so padding every expert to the largest count
        // multiplied the work up to 32x; the at most 8 busier experts get one more GEMM each for their rows beyond R
        std::vector<int32_t> sorted(count);
        std::sort(sorted.begin(), sorted.end(), std::greater<int32_t>());
        R.rows = std::max<int64_t>(16, (sorted[std::min<int64_t>(8, E - 1)] + 15) / 16 * 16);
        R.extra_at.assign(E, -1);
        R.extra.clear();
        R.total = E * R.rows;
        for (int64_t e = 0; e < E; ++e) {
            if (count[e] > R.rows) {
                const int64_t r = (count[e] - R.rows + 15) / 16 * 16;
                R.extra_at[e] = R.total;
                R.extra.push_back({e, r});
                R.total += r;
            }
        }
        if (getenv("IRONMULE_MOE_FP8_LOG")) {
            fprintf(stderr, "q4m1 K %lld N %lld tokens %lld rows %lld mean %.1f extra %zu total %lld\n", (long long) K,
                    (long long) N, (long long) tokens, (long long) R.rows, (double) slots / E, R.extra.size(), (long long) R.total);
        }
        std::vector<int32_t> host(R.total + slots, -1);  // src_row of every padded row, then the slot of every output
        std::vector<int32_t> fill(E, 0);
        for (int64_t t = 0; t < tokens; ++t) {
            for (int64_t j = 0; j < n_used; ++j) {
                const int32_t e = *(const int32_t *) (ids_host.data() + t * ids->nb[1] + j * ids->nb[0]);
                if (e < 0 || e >= E) {
                    continue;
                }
                const int64_t f = fill[e]++;
                const int64_t p = f < R.rows ? e * R.rows + f : R.extra_at[e] + (f - R.rows);
                host[p] = (int32_t) (t * n_used + j);
                host[R.total + t * n_used + j] = (int32_t) p;
            }
        }
        R.index = q4m1_grow(R.index, R.index_cap, host.size());
        CUDA_CHECK(cudaMemcpyAsync(R.index, host.data(), host.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));  // host is freed when this block ends
        R.ids = ids;
        R.ids_data = ids->data;
        R.tokens = tokens;
        R.slots = slots;
        R.x_src = nullptr;
    }
    const int64_t rows = R.rows, total = R.total;
    const auto & extra = R.extra;
    const auto & extra_at = R.extra_at;
    int32_t * index_ptr = R.index;

    if (R.x_src != src1->data || R.x_k != K) {
        R.x8 = q4m1_grow(R.x8, R.x8_cap, (size_t) total * K);
        if (R.xs == nullptr) {
            CUDA_CHECK(cudaMalloc(&R.xs, 2 * sizeof(float)));
        }
        unsigned int * amax = (unsigned int *) (R.xs + 1);
        CUDA_CHECK(cudaMemsetAsync(amax, 0, sizeof(unsigned int), stream));
        q4m1_amax_rows<<<1024, 256, 0, stream>>>((const char *) src1->data, K, ne11 * tokens, ne11, src1->nb[1], src1->nb[2], amax);
        q4m1_scale<<<1, 1, 0, stream>>>(amax, R.xs);
        q4m1_gather_rows<<<total, 256, 0, stream>>>((const char *) src1->data, index_ptr, R.x8, K, n_used, ne11,
                                                    src1->nb[1], src1->nb[2], R.xs);
        R.x_src = src1->data;
        R.x_k = K;
    }
    __nv_fp8_e4m3 * x8 = R.x8;
    ggml_cuda_pool_alloc<nv_bfloat16> d16(ctx.pool(), total * N);

    static cublasLtHandle_t lt = nullptr;
    static void * ws = nullptr;
    const size_t wsz = 64 << 20;
    if (lt == nullptr) {
        Q4M1_LT(cublasLtCreate(&lt));
        CUDA_CHECK(cudaMalloc(&ws, wsz));
    }
    cublasLtMatmulDesc_t op;
    Q4M1_LT(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    const float * sa = w->scale;
    const float * sb = R.xs;
    Q4M1_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    Q4M1_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    Q4M1_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa)));
    Q4M1_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb)));
    cublasLtMatrixLayout_t la, lb, ld;
    Q4M1_LT(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, K, N, K));
    Q4M1_LT(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, K, rows, K));
    Q4M1_LT(cublasLtMatrixLayoutCreate(&ld, CUDA_R_16BF, N, rows, N));
    const int batch = (int) E;
    const long long st_a = N * K, st_b = rows * K, st_d = rows * N;
    for (auto [l, st] : {std::pair{la, st_a}, std::pair{lb, st_b}, std::pair{ld, st_d}}) {
        Q4M1_LT(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        Q4M1_LT(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &st, sizeof(st)));
    }
    cublasLtMatmulPreference_t pref;
    Q4M1_LT(cublasLtMatmulPreferenceCreate(&pref));
    Q4M1_LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
    cublasLtMatmulAlgo_t algo;
    bool ok = q4m1_algo(lt, op, la, lb, ld, pref, K, N, rows, E, &algo);
    const float one = 1.0f, zero = 0.0f;
    if (ok) {
        Q4M1_LT(cublasLtMatmul(lt, op, &one, w->w, la, x8, lb, &zero, d16.get(), ld, d16.get(), ld, &algo, ws, wsz, stream));
    }
    // the overflow rows of the busiest experts, one GEMM each
    for (const auto & [e, r] : extra) {
        if (!ok) {
            break;
        }
        cublasLtMatrixLayout_t xa, xb, xd;
        Q4M1_LT(cublasLtMatrixLayoutCreate(&xa, CUDA_R_8F_E4M3, K, N, K));
        Q4M1_LT(cublasLtMatrixLayoutCreate(&xb, CUDA_R_8F_E4M3, K, r, K));
        Q4M1_LT(cublasLtMatrixLayoutCreate(&xd, CUDA_R_16BF, N, r, N));
        cublasLtMatmulAlgo_t xalgo;
        if (q4m1_algo(lt, op, xa, xb, xd, pref, K, N, r, 1, &xalgo)) {
            Q4M1_LT(cublasLtMatmul(lt, op, &one, w->w + e * N * K, xa, x8 + extra_at[e] * K, xb, &zero,
                                   d16.get() + extra_at[e] * N, xd, d16.get() + extra_at[e] * N, xd, &xalgo, ws, wsz, stream));
        } else {
            ok = false;
        }
        cublasLtMatrixLayoutDestroy(xd);
        cublasLtMatrixLayoutDestroy(xb);
        cublasLtMatrixLayoutDestroy(xa);
    }
    if (ok) {
        q4m1_scatter_rows<<<slots, 256, 0, stream>>>(d16.get(), index_ptr + total, (char *) dst->data, N, n_used,
                                                     dst->nb[1], dst->nb[2]);
        CUDA_CHECK(cudaGetLastError());
    } else {
        GGML_LOG_ERROR("q4m1: no cublasLt algorithm for K %lld N %lld rows %lld\n", (long long) K, (long long) N, (long long) rows);
    }
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(ld);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatmulDescDestroy(op);
    // the pool buffers are released when this returns; the stream orders their reuse after these kernels
    return ok;
}

#else

bool ironmule_q4m1_applies(const ggml_tensor *) { return false; }
bool ironmule_q4m1_mul_mat_id(ggml_backend_cuda_context &, ggml_tensor *) { return false; }

#endif
