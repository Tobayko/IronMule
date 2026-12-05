// A8 (lab, 2026-12-05): benchmark of native/kernels/a8.cuh (Q4_K in W4R tile order x q8_1 activations on int8 tensor
// cores) against dequantise + cuBLAS fp16, with float64 references. The design notes are in the header.
//
// Why: on the L40S a 32-client wave spends about 2.3 of its 3.1 s prefill in cuBLAS fp16 GEMMs (dequantised Q4_K x
// fp16 activations, fp32 accumulation), and Ada's int8 tensor cores run at twice its fp16 rate. vLLM's Marlin does
// not use them for AWQ checkpoints. The numerics here are llama.cpp's MMQ numerics, the quality gate's reference
// path: activations quantised per 32 values to q8_1 (d = amax / 127 and the sum of the 32 inputs, both rounded to
// half), weights exact (u4 quants), the sub-block scale d * sc and minimum dmin * m as half products.
//
// Weights are read in W4R's tile order (native/kernels/w4mma.cu, the IP1 in-place layout): per 16-row tile and 256-weight
// super-block, 32 lanes x 16 words, word 2j + h holding the 8 quants 8c..8c+7 of sub-block j of row g + 8h (lane = 4g +
// c; byte b: low nibble weight 8c + b, high nibble 8c + 4 + b), then the 16 rows' 16-byte GGUF headers. Those 8 quants
// are exactly an m16n8k32 int8 A-fragment's two registers once the K order inside a sub-block is permuted the same way for
// the activations, and a natural-order 8-byte load of the activations gives that order. So the weights go straight
// from global memory into mma registers, with one AND (and a shift) per register, never through shared memory.
//
// Per sub-block the int32 dot product is converted exactly (the accumulator starts at 1.5 * 2^23, so the result is a
// float after one subtraction; |dot| < 2^22) and scaled: acc += (dot) * (d*sc) * d8. The minimum term
// -sum_j (dmin*m_j) * s_j is a K = 8 fp16 mma per super-block into the same fp32 accumulators (half x half products are
// exact in fp32).
//
//   nvcc -O3 -std=c++17 -arch=sm_89 lab/a8/a8.cu -lcublas -o a8    (sm_75 for a T4: Turing's m8n8k16 int8 mma)
//   ./a8 N K B [iters]      one shape: correctness on 16 tokens, then A8 against dequantise + cuBLAS
#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../../native/kernels/a8.cuh"

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);     \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

constexpr int BS4 = 144, T4 = a8::TILE_BYTES;

// ---------------------------------------------------------------------------------------------- W4R's Q4_K repack
__global__ void repack_q4k(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst, int N, int nb) {
    const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int tiles = (N + 15) / 16;
    if (id >= (size_t)tiles * nb * 32) return;
    const int lane = (int)(id % 32), sb = (int)((id / 32) % nb), tile = (int)(id / 32 / nb);
    const int g = lane / 4, c = lane % 4;
    uint8_t *out = dst + ((size_t)tile * nb + sb) * T4;
    uint32_t words[16];
    for (int h = 0; h < 2; h++) {
        const int row = tile * 16 + g + 8 * h;
        const uint8_t *blk = src + ((size_t)row * nb + sb) * BS4;
        for (int j = 0; j < 8; j++) {
            uint32_t wd = 0;
            if (row < N) {
                for (int b = 0; b < 4; b++) {
                    const int grp = j / 2;
                    const uint8_t lo = blk[16 + 32 * grp + 8 * c + b], hi = blk[16 + 32 * grp + 8 * c + 4 + b];
                    const uint32_t qlo = (j & 1) ? lo >> 4 : lo & 0xF, qhi = (j & 1) ? hi >> 4 : hi & 0xF;
                    wd |= (qlo | (qhi << 4)) << (8 * b);
                }
            }
            words[2 * j + h] = wd;
        }
    }
    for (int i = 0; i < 4; i++)
        *reinterpret_cast<uint4 *>(out + (i * 32 + lane) * 16) =
            make_uint4(words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
    if (lane < 16) {
        const int row = tile * 16 + lane;
        uint4 hd = make_uint4(0, 0, 0, 0);
        if (row < N) memcpy(&hd, src + ((size_t)row * nb + sb) * BS4, 16);
        *reinterpret_cast<uint4 *>(out + 2048 + lane * 16) = hd;
    }
}

template <int WM, int WN, int MT, int NT, int ST>
struct A8 : a8::Cfg<WM, WN, MT, NT, ST> {
    static const char *name() {
        static char s[64];
        snprintf(s, sizeof s, "a8<%d,%d,%d,%d,%d>", WM, WN, MT, NT, ST);
        return s;
    }
};

// ------------------------------------------------------------------------------------------ cuBLAS comparison path
__global__ void dequant_q4k(const uint8_t *__restrict__ src, half *__restrict__ w, int N, int nb) {  // thread per (row, sb, j)
    const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (size_t)N * nb * 8) return;
    const int j = (int)(id % 8), sb = (int)((id / 8) % nb), row = (int)(id / 8 / nb);
    const uint8_t *blk = src + ((size_t)row * nb + sb) * BS4;
    const float d = __half2float(*reinterpret_cast<const half *>(blk)), dmin = __half2float(*reinterpret_cast<const half *>(blk + 2));
    const uint8_t *q = blk + 4;
    int sc, m;
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
    const float s = d * sc, mn = dmin * m;
    for (int l = 0; l < 32; l++) {
        const uint8_t byte = blk[16 + 32 * (j / 2) + l];
        const int v = (j & 1) ? byte >> 4 : byte & 0xF;
        w[(size_t)row * nb * 256 + sb * 256 + j * 32 + l] = __float2half(s * v - mn);
    }
}
__global__ void to_half(const float *__restrict__ x, half *__restrict__ h, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = __float2half(x[i]);
}

// --------------------------------------------------------------------------------------------------- host side
static float h2f(uint16_t h) {
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
}
static uint16_t f2h(float f) {
    __half_raw r = __half(f);
    return r.x;
}

static void scale_min(const uint8_t *q, int j, int &sc, int &m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: a8 N K B [iters]\n");
        return 2;
    }
    const int N = atoi(argv[1]), K = atoi(argv[2]), B = atoi(argv[3]), iters = argc > 4 ? atoi(argv[4]) : 10;
    const int nb = K / 256, tiles = (N + 15) / 16, Bp = (B + 127) / 128 * 128;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("# %s sm_%d%d  N=%d K=%d B=%d\n", prop.name, prop.major, prop.minor, N, K, B);

    // random Q4_K weights with plausible scales
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint8_t> hw((size_t)N * nb * BS4);
    for (size_t b = 0; b < (size_t)N * nb; b++) {
        uint8_t *blk = &hw[b * BS4];
        const uint16_t d = f2h(0.0008f + 0.0004f * (byte(rng) / 255.f)), dm = f2h(0.0006f * (byte(rng) / 255.f));
        memcpy(blk, &d, 2);
        memcpy(blk + 2, &dm, 2);
        for (int i = 4; i < BS4; i++) blk[i] = (uint8_t)byte(rng);
    }
    std::vector<float> hx((size_t)B * K);
    for (auto &v : hx) v = nrm(rng) * (byte(rng) < 3 ? 20.f : 1.f);  // a few outliers, as in real activations

    uint8_t *dw, *dwr;
    float *dx, *xd, *ya, *yc;
    int8_t *xq;
    half *xs, *wh, *xh;
    CK(cudaMalloc(&dw, hw.size()));
    CK(cudaMalloc(&dwr, (size_t)tiles * nb * T4));
    CK(cudaMalloc(&dx, hx.size() * 4));
    CK(cudaMalloc(&xq, (size_t)Bp * K));
    CK(cudaMalloc(&xd, (size_t)Bp * (K / 32) * 4));
    CK(cudaMalloc(&xs, (size_t)Bp * (K / 32) * 2));
    CK(cudaMalloc(&ya, (size_t)B * N * 4));
    CK(cudaMalloc(&yc, (size_t)B * N * 4));
    CK(cudaMalloc(&wh, (size_t)N * K * 2));
    CK(cudaMalloc(&xh, (size_t)B * K * 2));
    CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    repack_q4k<<<(unsigned)(((size_t)tiles * nb * 32 + 255) / 256), 256>>>(dw, dwr, N, nb);
    CK(cudaGetLastError());

    cudaStream_t st = 0;
    auto quant = [&] { a8::quant_q8<float><<<(unsigned)(((size_t)Bp * (K / 32) * 32 + 255) / 256), 256, 0, st>>>(dx, xq, xd, xs, B, Bp, K); };
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto timeit = [&](auto &&fn) {
        for (int i = 0; i < 3; i++) fn();
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < iters; i++) fn();
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / iters;
    };
    const double ops = 2.0 * N * (double)K * B;

    // references on the first TC tokens: exact (float64 of the format and x), and llama.cpp's q8_1 numerics in float64
    const int TC = std::min(B, 16);
    std::vector<double> yexact((size_t)TC * N), yq8((size_t)TC * N);
    {
        quant();
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> hq((size_t)TC * K);
        std::vector<float> hd((size_t)Bp * (K / 32));
        std::vector<uint16_t> hs((size_t)Bp * (K / 32));
        CK(cudaMemcpy(hq.data(), xq, hq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hd.data(), xd, hd.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs.data(), xs, hs.size() * 2, cudaMemcpyDeviceToHost));
        for (int r = 0; r < N; r++) {
            for (int t = 0; t < TC; t++) {
                double ex = 0, e8 = 0;
                for (int sb = 0; sb < nb; sb++) {
                    const uint8_t *blk = &hw[((size_t)r * nb + sb) * BS4];
                    uint16_t d16, m16;
                    memcpy(&d16, blk, 2);
                    memcpy(&m16, blk + 2, 2);
                    const float d = h2f(d16), dmin = h2f(m16);
                    for (int j = 0; j < 8; j++) {
                        int sc, m;
                        scale_min(blk + 4, j, sc, m);
                        const float dwj = h2f(f2h(d * sc)), mwj = h2f(f2h(dmin * m));  // half products, as MMQ
                        long isum = 0;
                        for (int l = 0; l < 32; l++) {
                            const uint8_t byt = blk[16 + 32 * (j / 2) + l];
                            const int v = (j & 1) ? byt >> 4 : byt & 0xF;
                            const int k = sb * 256 + j * 32 + l;
                            ex += ((double)d * sc * v - (double)dmin * m) * hx[(size_t)t * K + k];
                            isum += v * hq[(size_t)t * K + k];
                        }
                        const double d8 = hd[((size_t)sb * 8 + j) * Bp + t], s8 = h2f(hs[((size_t)sb * Bp + t) * 8 + j]);
                        e8 += (double)dwj * d8 * isum - (double)mwj * s8;
                    }
                }
                yexact[(size_t)t * N + r] = ex;
                yq8[(size_t)t * N + r] = e8;
            }
        }
    }
    auto error = [&](const float *dy, const std::vector<double> &ref, double &rms_rel, double &max_rel) {
        std::vector<float> h((size_t)TC * N);
        CK(cudaMemcpy(h.data(), dy, h.size() * 4, cudaMemcpyDeviceToHost));
        double se = 0, sr = 0, mx = 0;
        for (size_t i = 0; i < h.size(); i++) {
            const double e = h[i] - ref[i];
            se += e * e;
            sr += ref[i] * ref[i];
            mx = std::max(mx, std::fabs(e));
        }
        const double rr = std::sqrt(sr / h.size());
        rms_rel = std::sqrt(se / h.size()) / rr;
        max_rel = mx / rr;
    };

    // cuBLAS: dequantise the weights to fp16, x to fp16, fp16 x fp16 with fp32 accumulation (IP1's prompt path)
    cublasHandle_t cb;
    cublasCreate(&cb);
    cublasSetStream(cb, st);
    const float one = 1.f, zero = 0.f;
    auto deq = [&] { dequant_q4k<<<(unsigned)(((size_t)N * nb * 8 + 255) / 256), 256, 0, st>>>(dw, wh, N, nb); };
    auto cvt = [&] { to_half<<<(unsigned)(((size_t)B * K + 255) / 256), 256, 0, st>>>(dx, xh, (size_t)B * K); };
    auto gemm = [&] {
        cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K, &one, wh, CUDA_R_16F, K, xh, CUDA_R_16F, K, &zero, yc,
                     CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    };
    deq();
    cvt();
    gemm();
    CK(cudaDeviceSynchronize());
    double cr, cm;
    error(yc, yexact, cr, cm);
    const float t_gemm = timeit(gemm), t_deq = timeit(deq), t_cvt = timeit(cvt);
    printf("cublas_fp16   gemm %8.3f ms %7.1f TOPS | +dequant %7.3f +x->fp16 %7.3f | err vs exact rms %.2e max %.2e\n",
           t_gemm, ops / t_gemm / 1e9, t_deq, t_cvt, cr, cm);
    const float t_q = timeit(quant);
    printf("quant_q8      %8.3f ms\n", t_q);

    auto try_cfg = [&](auto cfg) {
        using C = decltype(cfg);
        if (!C::fits() || Bp % C::TOK) return;
        CK(cudaMemset(ya, 0, (size_t)B * N * 4));
        CK(C::run(dwr, xq, xd, xs, ya, N, K, B, Bp, st));
        CK(cudaDeviceSynchronize());
        double er, em, qr, qm;
        error(ya, yexact, er, em);
        error(ya, yq8, qr, qm);
        const float t = timeit([&] { C::run(dwr, xq, xd, xs, ya, N, K, B, Bp, st); });
        printf("%-18s gemm %8.3f ms %7.1f TOPS  x%.2f vs cublas gemm | err vs exact rms %.2e max %.2e | vs q8 numerics rms %.1e max %.1e\n",
               C::name(), t, ops / t / 1e9, t_gemm / t, er, em, qr, qm);
    };
    try_cfg(A8<4, 2, 2, 8, 2>{});
    try_cfg(A8<4, 2, 2, 8, 1>{});
    try_cfg(A8<8, 1, 2, 8, 2>{});
    try_cfg(A8<4, 1, 2, 8, 2>{});
    try_cfg(A8<4, 2, 2, 4, 2>{});
    try_cfg(A8<2, 4, 2, 4, 2>{});
    try_cfg(A8<4, 2, 1, 8, 2>{});
    try_cfg(A8<8, 2, 1, 8, 2>{});
    try_cfg(A8<4, 2, 2, 8, 3>{});
    return 0;
}
