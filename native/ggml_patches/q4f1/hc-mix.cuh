#pragma once

#include "common.cuh"

// IronMule Q4F1: the hyper-connection mix of qwen4exp (build_hc_mix) for a few tokens in two kernels:
//   RMS_NORM -> MUL(w_norm) -> MUL_MAT(w_down) -> SCALE -> VIEW -> SILU -> MUL_MAT(w_up) -> DSV4_HC_PRE (gated)
// kernel 1: the per-stream RMS norm and the down matvec (its SCALE output is written, the inject view reads it later)
// kernel 2: SiLU of the low-rank rows, the up matvec, the sigmoid gate and the stream mean
// The normalized streams are recomputed from x where they are needed and never stored; sums are f32.

#define GGML_CUDA_HC_MIX_MAX_HC     4
#define GGML_CUDA_HC_MIX_MAX_TOKENS 64
#define GGML_CUDA_HC_MIX_MAX_LO     512

struct ggml_cuda_hc_mix_args {
    const ggml_tensor * x;          // [n_embd, hc, T] f32, the residual streams
    const ggml_tensor * w_norm;     // [n_embd, hc] f32
    float               eps;
    const ggml_tensor * w_down;     // [hc*n_embd, n_down]
    float               scale_down; // SCALE after the down matmul
    ggml_tensor *       down_out;   // the SCALE node, [n_down, T] f32
    int64_t             n_lo;       // leading rows of down_out that go through SILU into the up matmul
    const ggml_tensor * w_up;       // [n_lo, hc*n_embd]
    float               scale_pre;  // DSV4_HC_PRE's scale
    ggml_tensor *       dst;        // the DSV4_HC_PRE node, [n_embd, T] f32
};

bool ggml_cuda_hc_mix_type_supported(ggml_type type);

void ggml_cuda_op_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_args & args);
