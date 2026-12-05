// A8 (IronMule, 2026-12-05): llama.cpp's Q4_K weights in W4R's tile order times int8 activations on int8 tensor cores,
// for prompt rows. Shared by the kernel library (w4mma.cu, IRONMULE_A8=1) and the lab benchmark (lab/a8/a8.cu).
//
// Why: on the L40S a 32-client wave spends about 2.3 of its 3.1 s prefill in cuBLAS fp16 GEMMs (dequantised Q4_K x
// fp16 activations, fp32 accumulation), and Ada's int8 tensor cores run at twice its fp16 rate. The numerics are
// llama.cpp's MMQ numerics, the quality gate's reference path: activations quantised per 32 values to q8_1
// (d = amax / 127 and the sum of the 32 inputs, both rounded to half), weights exact (u4 quants), the sub-block scale
// d * sc and minimum dmin * m as half products.
//
// Weights are read in W4R's tile order (IP1's in-place layout): per 16-row tile and 256-weight super-block, 32 lanes x
// 16 words, word 2j + h holding the 8 quants 8c..8c+7 of sub-block j of row g + 8h (lane = 4g + c; byte b: low nibble
// weight 8c + b, high nibble 8c + 4 + b), then the 16 rows' 16-byte GGUF headers. Those 8 quants are exactly an
// m16n8k32 int8 A fragment's two registers once the K order inside a sub-block is permuted the same way for the
// activations, and a natural-order 8-byte load of the activations gives that order. So the weights go straight from
// global memory into mma registers, with one AND (and a shift) per register, never through shared memory.
//
// Per sub-block the int32 dot product is converted exactly (the accumulator starts at 1.5 * 2^23, so the result is a
// float after one subtraction; |dot| < 2^22) and scaled: acc += dot * (d*sc) * d8. The minimum term
// -sum_j (dmin*m_j) * s_j is a K = 8 fp16 mma per super-block into the same fp32 accumulators (half x half products are
// exact in fp32). Turing (sm_75) runs the int8 mma as four m8n8k16 and copies without cp.async.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace a8 {

constexpr int TILE_BYTES = 2304;  // W4R Q4_K: 2048 quants + 16 rows x 16-byte headers per (tile, super-block)
constexpr int XP = 288;           // shared pitch of a token row: 256 + 32 (conflict-free 8-byte reads)
constexpr int MAGIC = 0x4B400000;
constexpr float MAGICF = 12582912.f;  // 1.5 * 2^23

// x [B][K] (float or half) -> xq [Bp][K] int8, xd [K/256][8][Bp] f32 (half-rounded d), xs [K/256][Bp][8] half (sum of
// the 32 inputs); rows >= B are zero. One warp per (token, 32 values), as llama.cpp's quantize_mmq_q8_1.
template <typename T>
__global__ void quant_q8(const T *__restrict__ x, int8_t *__restrict__ xq, float *__restrict__ xd,
                         half *__restrict__ xs, int B, int Bp, int K) {
    const size_t w = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32, nkb = K / 32;
    if (w >= (size_t)Bp * nkb) return;
    const int n = (int)(w / nkb), kb = (int)(w % nkb);
    const float v = n < B ? (float)x[(size_t)n * K + (size_t)kb * 32 + lane] : 0.f;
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __forceinline__ void cp16(void *s, const void *g) { *reinterpret_cast<uint4 *>(s) = *reinterpret_cast<const uint4 *>(g); }
__device__ __forceinline__ void commit() {}
template <int N> __device__ __forceinline__ void wait() {}
#else
__device__ __forceinline__ void cp16(void *s, const void *g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t)__cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
#endif

// d (16x8, int32) += A (16x32, u8, row) x B (32x8, s8, col)
__device__ __forceinline__ void mma_u8s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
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

// grid (token blocks, row blocks); WM x WN warps; each warp MT 16-row tiles x NT 8-token tiles; ST shared stages.
// y is [B][N] (llama.cpp's dst: weight rows contiguous), float or half (OUT).
template <int WM, int WN, int MT, int NT, int ST, typename OUT>
__global__ void __launch_bounds__(WM * WN * 32)
q4k(const uint8_t *__restrict__ wr, const int8_t *__restrict__ xq, const float *__restrict__ xd,
    const half *__restrict__ xs, OUT *__restrict__ y, int N, int K, int B, int Bp) {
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
            cp16(dst + n * XP + p * 16, xq + (size_t)(tok0 + n) * K + (size_t)sb * 256 + p * 16);
        }
        for (int i = threadIdx.x; i < 2 * TOK; i += NTH) {  // [8][TOK] floats: TOK / 4 pieces per sub-block
            const int j = i / (TOK / 4), p = i % (TOK / 4);
            cp16(dst + XB + (j * TOK + p * 4) * 4, xd + ((size_t)sb * 8 + j) * Bp + tok0 + p * 4);
        }
        for (int i = threadIdx.x; i < TOK; i += NTH) cp16(dst + XB + DB + i * 16, xs + ((size_t)sb * Bp + tok0 + i) * 8);
    };
    auto fetch = [&](int sb, uint4 (&q)[MT][4], uint4 (&hd)[MT][2]) {
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            const int tile = tile0 + mt;
            if (tile * 16 < N) {
                const uint8_t *p = wr + ((size_t)tile * nb + sb) * TILE_BYTES;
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
        commit();
    }
    fetch(0, q, hd);
    for (int sb = 0; sb < nb; sb++) {
        if (sb + ST - 1 < nb) stage((sb + ST - 1) % ST, sb + ST - 1);
        commit();
        wait<ST - 1>();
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
                if (r < N && t < B) y[(size_t)t * N + r] = (OUT)acc[mt][nt][i];
            }
        }
    }
}

// one configuration: shared bytes, launch
template <int WM, int WN, int MT, int NT, int ST>
struct Cfg {
    static constexpr int TOK = WN * NT * 8, ROWS = WM * MT * 16;
    static constexpr int SMEM = ST * (TOK * XP + 8 * TOK * 4 + TOK * 16);
    static bool fits() {
        int dev, mx;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return false;
        return SMEM <= mx;
    }
    template <typename OUT>
    static cudaError_t run(const uint8_t *wr, const int8_t *xq, const float *xd, const half *xs, OUT *y, int N, int K,
                           int B, int Bp, cudaStream_t s) {
        auto k = q4k<WM, WN, MT, NT, ST, OUT>;
        cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        if (e != cudaSuccess) return e;
        dim3 grid(Bp / TOK, (N + ROWS - 1) / ROWS);
        k<<<grid, WM * WN * 32, SMEM, s>>>(wr, xq, xd, xs, y, N, K, B, Bp);
        return cudaGetLastError();
    }
};

}  // namespace a8
