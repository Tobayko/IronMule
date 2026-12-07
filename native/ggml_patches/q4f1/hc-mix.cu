#include "hc-mix.cuh"

// IronMule Q4F1, see hc-mix.cuh. Each lane takes 4 consecutive inputs of a weight row a step; the inputs of a step lie
// in one stream (n_embd % 4 == 0) and, for Q8_0, in one block of 32. Kernel 1 needs hc*n_embd % 1024 == 0 and
// n_embd % 512 == 0; kernel 2 hc*HC_MIX_NT <= 32.

static constexpr int HC_MIX_WARPS = 8;  // warps per block: one weight row (kernel 1) or one channel (kernel 2) each
static constexpr int HC_MIX_NT    = 8;  // tokens per block

template <ggml_type type>
static __device__ __forceinline__ void hc_mix_load4(const char * row, const int64_t k, float w[4]) {
    if constexpr (type == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) row + k/QK8_0;
        const float d = __half2float(b->d);
        const int j = k % QK8_0;  // even: the 4 quants are two aligned 16-bit words
        const uint16_t lo = *(const uint16_t *) (b->qs + j);
        const uint16_t hi = *(const uint16_t *) (b->qs + j + 2);
        w[0] = d * (float) (int8_t) (lo & 0xFF);
        w[1] = d * (float) (int8_t) (lo >> 8);
        w[2] = d * (float) (int8_t) (hi & 0xFF);
        w[3] = d * (float) (int8_t) (hi >> 8);
    } else if constexpr (type == GGML_TYPE_BF16) {
        const nv_bfloat16 * p = (const nv_bfloat16 *) row + k;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = __bfloat162float(p[j]);
        }
    } else if constexpr (type == GGML_TYPE_F16) {
        const half * p = (const half *) row + k;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = __half2float(p[j]);
        }
    } else {
        static_assert(type == GGML_TYPE_F32, "unsupported weight type");
        const float4 v = *(const float4 *) ((const float *) row + k);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
    }
}

// kernel 1: rinv[s][t] = 1/sqrt(mean_i x[i,s,t]^2 + eps), out[r,t] = scale * sum_k W[k,r] * x[k,t]*rinv*w_norm[k]
// A block takes R rows; its warps split K (K % (HC_MIX_WARPS*128) == 0) and add their partial sums in shared memory.
template <ggml_type type, int R>
static __global__ void hc_mix_down_kernel(
        const float * x, const int64_t sx1, const int64_t sx2,
        const float * wn,
        const char * w, const int64_t sw1,
        float * out, const int64_t so1,
        float * rinv_out,
        const int n_embd, const int hc, const int n_down, const int T, const float eps, const float scale) {
    ggml_cuda_pdl_lc();

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int t0   = blockIdx.y * HC_MIX_NT;
    const int nt   = min(HC_MIX_NT, T - t0);
    const int r0   = blockIdx.x * R;

    __shared__ float rinv_s[GGML_CUDA_HC_MIX_MAX_HC*HC_MIX_NT];
    __shared__ float part_s[HC_MIX_WARPS][R][HC_MIX_NT];

    ggml_cuda_pdl_sync();

    // the per-stream norms of this block's tokens, pair p = s + hc*t
    for (int p = warp; p < hc*nt; p += HC_MIX_WARPS) {
        const int s = p % hc;
        const int t = p / hc;
        const float4 * xs = (const float4 *) (x + s*sx1 + (t0 + t)*sx2);
        float part[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        // n_embd % 512 == 0: four independent loads in flight a lane
        for (int i = lane; i < n_embd/4; i += 4*WARP_SIZE) {
            float4 v[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                v[u] = xs[i + u*WARP_SIZE];
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                part[u] += v[u].x*v[u].x + v[u].y*v[u].y + v[u].z*v[u].z + v[u].w*v[u].w;
            }
        }
        const float sum = warp_reduce_sum(part[0] + part[1] + part[2] + part[3]);
        if (lane == 0) {
            rinv_s[p] = rsqrtf(sum / n_embd + eps);
        }
    }
    __syncthreads();

    if (blockIdx.x == 0) {
        for (int p = threadIdx.x; p < hc*nt; p += blockDim.x) {
            rinv_out[(p % hc) + (int64_t) (t0 + p/hc)*hc] = rinv_s[p];
        }
    }

    const int64_t K  = (int64_t) hc*n_embd;
    const int64_t kw = K / HC_MIX_WARPS;

    float acc[R][HC_MIX_NT];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < HC_MIX_NT; ++t) {
            acc[r][t] = 0.0f;
        }
    }

#pragma unroll 2
    for (int64_t k = warp*kw + 4*lane; k < (warp + 1)*kw; k += 4*WARP_SIZE) {
        const int s = k / n_embd;
        const int i = k % n_embd;
        const float4 g = *(const float4 *) (wn + k);

        float xv[HC_MIX_NT][4];
#pragma unroll
        for (int t = 0; t < HC_MIX_NT; ++t) {
            if (t < nt) {
                const float4 v = *(const float4 *) (x + i + s*sx1 + (t0 + t)*sx2);
                const float  f = rinv_s[s + hc*t];
                xv[t][0] = v.x*f*g.x; xv[t][1] = v.y*f*g.y; xv[t][2] = v.z*f*g.z; xv[t][3] = v.w*f*g.w;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r0 + r < n_down) {
                float wv[4];
                hc_mix_load4<type>(w + (r0 + r)*sw1, k, wv);
#pragma unroll
                for (int t = 0; t < HC_MIX_NT; ++t) {
                    if (t < nt) {
                        acc[r][t] += wv[0]*xv[t][0] + wv[1]*xv[t][1] + wv[2]*xv[t][2] + wv[3]*xv[t][3];
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < HC_MIX_NT; ++t) {
            if (t < nt) {
                const float sum = warp_reduce_sum(acc[r][t]);
                if (lane == 0) {
                    part_s[warp][r][t] = sum;
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < R*HC_MIX_NT) {
        const int r = threadIdx.x / HC_MIX_NT;
        const int t = threadIdx.x % HC_MIX_NT;
        if (t < nt && r0 + r < n_down) {
            float sum = 0.0f;
#pragma unroll
            for (int ww = 0; ww < HC_MIX_WARPS; ++ww) {
                sum += part_s[ww][r][t];
            }
            out[r0 + r + (t0 + t)*so1] = scale * sum;
        }
    }
}

// kernel 2: g[s,t] = sum_k U[k, s*n_embd + d] * silu(down[k,t]); dst[d,t] = scale * sum_s xn[d,s,t] * sigmoid(g[s,t])
template <ggml_type type>
static __global__ void hc_mix_up_kernel(
        const float * x, const int64_t sx1, const int64_t sx2,
        const float * wn,
        const float * rinv,
        const float * down, const int64_t so1, const int n_lo,
        const char * w, const int64_t sw1,
        float * dst, const int64_t sd1,
        const int n_embd, const int hc, const int T, const float scale) {
    ggml_cuda_pdl_lc();

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int t0   = blockIdx.y * HC_MIX_NT;
    const int nt   = min(HC_MIX_NT, T - t0);

    __shared__ float lo_s[HC_MIX_NT*GGML_CUDA_HC_MIX_MAX_LO];
    __shared__ float rinv_s[GGML_CUDA_HC_MIX_MAX_HC*HC_MIX_NT];

    ggml_cuda_pdl_sync();

#pragma unroll 4
    for (int idx = threadIdx.x; idx < nt*n_lo; idx += blockDim.x) {
        const int t = idx / n_lo;
        const int k = idx % n_lo;
        const float v = down[k + (t0 + t)*so1];
        lo_s[t*n_lo + k] = v / (1.0f + expf(-v));
    }
    for (int p = threadIdx.x; p < hc*nt; p += blockDim.x) {
        rinv_s[p] = rinv[(p % hc) + (int64_t) (t0 + p/hc)*hc];
    }
    __syncthreads();

    const int d = blockIdx.x*HC_MIX_WARPS + warp;
    if (d >= n_embd) {
        return;
    }

    // lane p (< hc*nt <= 32) holds xn[d, s, t] for p = s + hc*t, the others read it by shuffle
    float xn_lane = 0.0f;
    if (lane < hc*nt) {
        const int s = lane % hc;
        const int t = lane / hc;
        xn_lane = x[d + s*sx1 + (t0 + t)*sx2] * rinv_s[lane] * wn[d + s*n_embd];
    }

    float mix[HC_MIX_NT];
#pragma unroll
    for (int t = 0; t < HC_MIX_NT; ++t) {
        mix[t] = 0.0f;
    }

    for (int s = 0; s < hc; ++s) {
        const char * row = w + ((int64_t) s*n_embd + d)*sw1;

        float acc[HC_MIX_NT];
#pragma unroll
        for (int t = 0; t < HC_MIX_NT; ++t) {
            acc[t] = 0.0f;
        }
        for (int k = 4*lane; k < n_lo; k += 4*WARP_SIZE) {
            float wv[4];
            hc_mix_load4<type>(row, k, wv);
#pragma unroll
            for (int t = 0; t < HC_MIX_NT; ++t) {
                if (t < nt) {
                    const float * l = lo_s + t*n_lo + k;
                    acc[t] += wv[0]*l[0] + wv[1]*l[1] + wv[2]*l[2] + wv[3]*l[3];
                }
            }
        }

#pragma unroll
        for (int t = 0; t < HC_MIX_NT; ++t) {
            if (t < nt) {
                const float gate = warp_reduce_sum(acc[t]);
                const float xn = __shfl_sync(0xffffffff, xn_lane, s + hc*t);
                mix[t] += xn * (1.0f / (1.0f + expf(-gate)));
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < HC_MIX_NT; ++t) {
            if (t < nt) {
                dst[d + (t0 + t)*sd1] = scale * mix[t];
            }
        }
    }
}

bool ggml_cuda_hc_mix_type_supported(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32;
}

template <ggml_type type, int R>
static void hc_mix_down_rows(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_args & a, float * rinv) {
    const ggml_tensor * x = a.x;
    const int n_embd = x->ne[0];
    const int hc     = x->ne[1];
    const int T      = x->ne[2];
    const int n_down = a.w_down->ne[1];

    const dim3 grid((n_down + R - 1)/R, (T + HC_MIX_NT - 1)/HC_MIX_NT, 1);
    const dim3 block(HC_MIX_WARPS*WARP_SIZE, 1, 1);
    ggml_cuda_kernel_launch(hc_mix_down_kernel<type, R>, ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream()),
            (const float *) x->data, (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (x->nb[2]/sizeof(float)),
            (const float *) a.w_norm->data,
            (const char *) a.w_down->data, (int64_t) a.w_down->nb[1],
            (float *) a.down_out->data, (int64_t) (a.down_out->nb[1]/sizeof(float)),
            rinv,
            n_embd, hc, n_down, T, a.eps, a.scale_down);
}

// a block re-reads x for every token it holds: more rows a block where there are more tokens
template <ggml_type type>
static void hc_mix_down(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_args & a, float * rinv) {
    if (a.x->ne[2] <= 2) {
        hc_mix_down_rows<type, 2>(ctx, a, rinv);
    } else {
        hc_mix_down_rows<type, 4>(ctx, a, rinv);
    }
}

template <ggml_type type>
static void hc_mix_up(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_args & a, const float * rinv) {
    const ggml_tensor * x = a.x;
    const int n_embd = x->ne[0];
    const int hc     = x->ne[1];
    const int T      = x->ne[2];

    const dim3 grid((n_embd + HC_MIX_WARPS - 1)/HC_MIX_WARPS, (T + HC_MIX_NT - 1)/HC_MIX_NT, 1);
    const dim3 block(HC_MIX_WARPS*WARP_SIZE, 1, 1);
    ggml_cuda_kernel_launch(hc_mix_up_kernel<type>, ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream()),
            (const float *) x->data, (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (x->nb[2]/sizeof(float)),
            (const float *) a.w_norm->data,
            rinv,
            (const float *) a.down_out->data, (int64_t) (a.down_out->nb[1]/sizeof(float)), (int) a.n_lo,
            (const char *) a.w_up->data, (int64_t) a.w_up->nb[1],
            (float *) a.dst->data, (int64_t) (a.dst->nb[1]/sizeof(float)),
            n_embd, hc, T, a.scale_pre);
}

void ggml_cuda_op_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_args & a) {
    const int64_t hc = a.x->ne[1];
    const int64_t T  = a.x->ne[2];

    ggml_cuda_pool_alloc<float> rinv(ctx.pool(), hc*T);

    switch (a.w_down->type) {
        case GGML_TYPE_Q8_0: hc_mix_down<GGML_TYPE_Q8_0>(ctx, a, rinv.get()); break;
        case GGML_TYPE_BF16: hc_mix_down<GGML_TYPE_BF16>(ctx, a, rinv.get()); break;
        case GGML_TYPE_F16:  hc_mix_down<GGML_TYPE_F16> (ctx, a, rinv.get()); break;
        case GGML_TYPE_F32:  hc_mix_down<GGML_TYPE_F32> (ctx, a, rinv.get()); break;
        default: GGML_ABORT("hc_mix: unsupported down weight type");
    }
    switch (a.w_up->type) {
        case GGML_TYPE_Q8_0: hc_mix_up<GGML_TYPE_Q8_0>(ctx, a, rinv.get()); break;
        case GGML_TYPE_BF16: hc_mix_up<GGML_TYPE_BF16>(ctx, a, rinv.get()); break;
        case GGML_TYPE_F16:  hc_mix_up<GGML_TYPE_F16> (ctx, a, rinv.get()); break;
        case GGML_TYPE_F32:  hc_mix_up<GGML_TYPE_F32> (ctx, a, rinv.get()); break;
        default: GGML_ABORT("hc_mix: unsupported up weight type");
    }
}
