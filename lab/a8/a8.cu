// A8 (lab, 2026-12-05): llama.cpp's Q4_K weights times int8 activations on int8 tensor cores, for prompt rows.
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

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);     \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

constexpr int BS4 = 144, T4 = 2304, XP = 288;  // XP: shared pitch of a token row (256 + 32: conflict-free 8-byte reads)
constexpr int MAGIC = 0x4B400000;
constexpr float MAGICF = 12582912.f;  // 1.5 * 2^23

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

// ---------------------------------------------------------------------------------------------- activations, q8_1
// x [B][K] f32 -> xq [Bp][K] int8, xd [K/256][8][Bp] f32 (half-rounded d), xs [K/256][Bp][8] half (sum of the 32 inputs);
// rows >= B are zero. One warp per (token, 32 values), as llama.cpp's quantize_mmq_q8_1.
__global__ void quant_q8(const float *__restrict__ x, int8_t *__restrict__ xq, float *__restrict__ xd,
                         half *__restrict__ xs, int B, int Bp, int K) {
    const size_t w = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32, nkb = K / 32;
    if (w >= (size_t)Bp * nkb) return;
    const int n = (int)(w / nkb), kb = (int)(w % nkb);
    const float v = n < B ? x[(size_t)n * K + (size_t)kb * 32 + lane] : 0.f;
    float amax = fabsf(v), sum = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d_inv = 127.f / amax;
    xq[(size_t)n * K + (size_t)kb * 32 + lane] = (int8_t)(amax == 0.f ? 0 : (int)roundf(v * d_inv));
    if (lane == 0) {
        const int sb = kb / 8, j = kb % 8;
        xd[((size_t)sb * 8 + j) * Bp + n] = __half2float(__float2half(amax == 0.f ? 0.f : 1.f / d_inv));
        xs[((size_t)sb * Bp + n) * 8 + j] = __float2half(sum);
    }
}

// -------------------------------------------------------------------------------------------------- primitives
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __forceinline__ void cp_async16(void *s, const void *g) { *reinterpret_cast<uint4 *>(s) = *reinterpret_cast<const uint4 *>(g); }
__device__ __forceinline__ void cp_commit() {}
template <int N> __device__ __forceinline__ void cp_wait() {}
#else
__device__ __forceinline__ void cp_async16(void *s, const void *g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t)__cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
#endif

// d (16x8, int32) += A (16x32, u8, row) x B (32x8, s8, col)
__device__ __forceinline__ void mma_u8s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // Turing: four m8n8k16, the same fragment layout (rows g / g + 8, k 0-15 / 16-31)
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a2), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a3), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// c (16x8, f32) += A (16x8, f16) x B (8x8, f16)
__device__ __forceinline__ void mma1688(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ uint32_t wsel(const uint4 &v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t byte_of(uint32_t w, int b) { return (w >> (8 * b)) & 0xFFu; }

// --------------------------------------------------------------------------------------------------------- kernel
// grid (token blocks, row blocks); WM x WN warps; each warp MT 16-row tiles x NT 8-token tiles; ST shared stages
template <int WM, int WN, int MT, int NT, int ST>
__global__ void __launch_bounds__(WM * WN * 32)
a8_q4k(const uint8_t *__restrict__ wr, const int8_t *__restrict__ xq, const float *__restrict__ xd,
       const half *__restrict__ xs, float *__restrict__ y, int N, int K, int B, int Bp) {
    constexpr int TOK = WN * NT * 8, NTH = WM * WN * 32;
    constexpr int XB = TOK * XP, DB = 8 * TOK * 4, SBYTES = TOK * 16, STG = XB + DB + SBYTES;
    extern __shared__ __align__(16) uint8_t sm[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, c = lane % 4;
    const int wm = warp % WM, wn = warp / WM;
    const int nb = K / 256;
    const int tok0 = blockIdx.x * TOK, tile0 = blockIdx.y * (WM * MT) + wm * MT;

    auto stage = [&](int s, int sb) {
        uint8_t *dst = sm + s * STG;
        for (int i = threadIdx.x; i < TOK * 16; i += NTH) {
            const int n = i / 16, p = i % 16;
            cp_async16(dst + n * XP + p * 16, xq + (size_t)(tok0 + n) * K + (size_t)sb * 256 + p * 16);
        }
        for (int i = threadIdx.x; i < 2 * TOK; i += NTH) {  // [8][TOK] floats: TOK / 4 pieces per sub-block
            const int j = i / (TOK / 4), p = i % (TOK / 4);
            cp_async16(dst + XB + (j * TOK + p * 4) * 4, xd + ((size_t)sb * 8 + j) * Bp + tok0 + p * 4);
        }
        for (int i = threadIdx.x; i < TOK; i += NTH)
            cp_async16(dst + XB + DB + i * 16, xs + ((size_t)sb * Bp + tok0 + i) * 8);
    };
    auto fetch = [&](int sb, uint4 (&q)[MT][4], uint4 (&hd)[MT][2]) {
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            const int tile = tile0 + mt;
            if (tile * 16 < N) {
                const uint8_t *p = wr + ((size_t)tile * nb + sb) * T4;
#pragma unroll
                for (int i = 0; i < 4; i++) q[mt][i] = __ldg(reinterpret_cast<const uint4 *>(p + (i * 32 + lane) * 16));
                hd[mt][0] = __ldg(reinterpret_cast<const uint4 *>(p + 2048 + g * 16));
                hd[mt][1] = __ldg(reinterpret_cast<const uint4 *>(p + 2048 + (g + 8) * 16));
            } else {
#pragma unroll
                for (int i = 0; i < 4; i++) q[mt][i] = make_uint4(0, 0, 0, 0);
                hd[mt][0] = hd[mt][1] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[mt][nt][i] = 0.f;

    uint4 q[MT][4], hd[MT][2];
    for (int s = 0; s < ST - 1; s++) {
        if (s < nb) stage(s, s);
        cp_commit();
    }
    fetch(0, q, hd);
    for (int sb = 0; sb < nb; sb++) {
        if (sb + ST - 1 < nb) stage((sb + ST - 1) % ST, sb + ST - 1);
        cp_commit();
        cp_wait<ST - 1>();
        __syncthreads();
        uint4 qn[MT][4], hn[MT][2];
        if (sb + 1 < nb) fetch(sb + 1, qn, hn);

        const uint8_t *xs8 = sm + (sb % ST) * STG + wn * NT * 8 * XP;
        const float *xdS = reinterpret_cast<const float *>(sm + (sb % ST) * STG + XB) + wn * NT * 8;
        const half *xsS = reinterpret_cast<const half *>(sm + (sb % ST) * STG + XB + DB) + wn * NT * 8 * 8;

        half dh[MT][2];
        uint32_t sw[MT][2][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            uint32_t am[2];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint4 hv = hd[mt][h];
                dh[mt][h] = __ushort_as_half((unsigned short)(hv.x & 0xFFFF));
                const half dmin = __ushort_as_half((unsigned short)(hv.x >> 16));
                sw[mt][h][0] = hv.y & 0x3F3F3F3Fu;
                sw[mt][h][1] = (hv.w & 0x0F0F0F0Fu) | ((hv.y >> 2) & 0x30303030u);
                const uint32_t mw0 = hv.z & 0x3F3F3F3Fu;
                const uint32_t mw1 = ((hv.w >> 4) & 0x0F0F0F0Fu) | ((hv.z >> 2) & 0x30303030u);
                const uint32_t mw = c < 2 ? mw0 : mw1;  // sub-blocks 2c, 2c + 1
                const half m0 = __hneg(__hmul(dmin, __uint2half_rn(byte_of(mw, (2 * c) & 3))));
                const half m1 = __hneg(__hmul(dmin, __uint2half_rn(byte_of(mw, (2 * c + 1) & 3))));
                const half2 mm = __halves2half2(m0, m1);
                am[h] = *reinterpret_cast<const uint32_t *>(&mm);
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const uint32_t bs = *reinterpret_cast<const uint32_t *>(xsS + (nt * 8 + g) * 8 + 2 * c);
                mma1688(acc[mt][nt], am[0], am[1], bs);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            uint32_t a[MT][4];
            float dw[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const uint32_t w0 = wsel(q[mt][j / 2], (2 * j) % 4), w1 = wsel(q[mt][j / 2], (2 * j + 1) % 4);
                a[mt][0] = w0 & 0x0F0F0F0Fu;
                a[mt][2] = (w0 >> 4) & 0x0F0F0F0Fu;
                a[mt][1] = w1 & 0x0F0F0F0Fu;
                a[mt][3] = (w1 >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                for (int h = 0; h < 2; h++)
                    dw[mt][h] = __half2float(__hmul(dh[mt][h], __uint2half_rn(byte_of(sw[mt][h][j / 4], j % 4))));
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const uint2 bx = *reinterpret_cast<const uint2 *>(xs8 + (nt * 8 + g) * XP + 32 * j + 8 * c);
                const float2 dx = *reinterpret_cast<const float2 *>(xdS + j * TOK + nt * 8 + 2 * c);
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    int d[4] = {MAGIC, MAGIC, MAGIC, MAGIC};
                    mma_u8s8(d, a[mt][0], a[mt][1], a[mt][2], a[mt][3], bx.x, bx.y);
                    acc[mt][nt][0] = fmaf(__int_as_float(d[0]) - MAGICF, dw[mt][0] * dx.x, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(__int_as_float(d[1]) - MAGICF, dw[mt][0] * dx.y, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(__int_as_float(d[2]) - MAGICF, dw[mt][1] * dx.x, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(__int_as_float(d[3]) - MAGICF, dw[mt][1] * dx.y, acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
#pragma unroll
            for (int i = 0; i < 4; i++) q[mt][i] = qn[mt][i];
            hd[mt][0] = hn[mt][0];
            hd[mt][1] = hn[mt][1];
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        const int r0 = (tile0 + mt) * 16 + g;
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int t0 = tok0 + wn * NT * 8 + nt * 8 + 2 * c;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int r = r0 + 8 * (i / 2), t = t0 + (i % 2);
                if (r < N && t < B) y[(size_t)t * N + r] = acc[mt][nt][i];
            }
        }
    }
}

template <int WM, int WN, int MT, int NT, int ST>
struct A8 {
    static constexpr int TOK = WN * NT * 8, ROWS = WM * MT * 16;
    static constexpr int SMEM = ST * (TOK * XP + 8 * TOK * 4 + TOK * 16);
    static const char *name() {
        static char s[64];
        snprintf(s, sizeof s, "a8<%d,%d,%d,%d,%d>", WM, WN, MT, NT, ST);
        return s;
    }
    static bool fits() {
        int dev, mx;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        return SMEM <= mx;
    }
    static void run(const uint8_t *wr, const int8_t *xq, const float *xd, const half *xs, float *y, int N, int K, int B,
                    int Bp, cudaStream_t s) {
        auto k = a8_q4k<WM, WN, MT, NT, ST>;
        CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        dim3 grid(Bp / TOK, (N + ROWS - 1) / ROWS);
        k<<<grid, WM * WN * 32, SMEM, s>>>(wr, xq, xd, xs, y, N, K, B, Bp);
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
    auto quant = [&] { quant_q8<<<(unsigned)(((size_t)Bp * (K / 32) * 32 + 255) / 256), 256, 0, st>>>(dx, xq, xd, xs, B, Bp, K); };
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
        C::run(dwr, xq, xd, xs, ya, N, K, B, Bp, st);
        CK(cudaGetLastError());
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
