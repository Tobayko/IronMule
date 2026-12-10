// Q4 session 22: how fast tensor-core GEMMs run at Qwen4-35B-A3B's MoE prompt shape on this GPU.
//
// The 32-request prompt pass (7,632 tokens x 8 experts over 256 experts, about 238 rows an expert) spends 144 ms in
// llama.cpp's MMQ for the expert matmuls (s13), about 3.6 ms a layer for gate, up and down. This times the same work
// as 256 equal batches (rows padded to the mean) in BF16 (cublasGemmStridedBatchedEx) and FP8 E4M3 (cublasLtMatmul,
// batched, per-tensor scales, BF16 out): an upper bound of what a grouped MoE GEMM could reach, without the
// dequantization, sorting and scatter a real one needs.
//
//   nvcc -O2 -arch=sm_120 lab/q4/moe_gemm_probe.cu -lcublas -lcublasLt -o moe_gemm_probe && ./moe_gemm_probe
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { printf("cuBLAS %d at %d\n", (int) s, __LINE__); return -1.0f; } } while (0)

static const int E = 256;  // experts

// one GEMM per expert: out[e] (rows x n) = in[e] (rows x k) * W[e]^T (n x k); column-major as cuBLAS sees it:
// D (n x rows) = W (k x n)^T * X (k x rows)
static float bf16_ms(cublasHandle_t h, int rows, int n, int k, int iters) {
    __nv_bfloat16 *w, *x, *d;
    CK(cudaMalloc(&w, (size_t) E * n * k * 2));
    CK(cudaMalloc(&x, (size_t) E * rows * k * 2));
    CK(cudaMalloc(&d, (size_t) E * rows * n * 2));
    CK(cudaMemset(w, 0, (size_t) E * n * k * 2));
    CK(cudaMemset(x, 0, (size_t) E * rows * k * 2));
    float one = 1.0f, zero = 0.0f;
    auto run = [&]() {
        return cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one,
            w, CUDA_R_16BF, k, (long long) n * k, x, CUDA_R_16BF, k, (long long) rows * k, &zero,
            d, CUDA_R_16BF, n, (long long) rows * n, E, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    };
    CB(run());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) CB(run());
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    cudaFree(w); cudaFree(x); cudaFree(d);
    return ms / iters;
}

static float fp8_ms(cublasLtHandle_t lt, int rows, int n, int k, int iters) {
    __nv_fp8_e4m3 *w, *x; __nv_bfloat16 *d; float *sa, *sb; void *ws;
    const size_t wsz = 64 << 20;
    CK(cudaMalloc(&w, (size_t) E * n * k));
    CK(cudaMalloc(&x, (size_t) E * rows * k));
    CK(cudaMalloc(&d, (size_t) E * rows * n * 2));
    CK(cudaMalloc(&sa, 4)); CK(cudaMalloc(&sb, 4)); CK(cudaMalloc(&ws, wsz));
    CK(cudaMemset(w, 0, (size_t) E * n * k)); CK(cudaMemset(x, 0, (size_t) E * rows * k));
    float h1 = 1.0f; CK(cudaMemcpy(sa, &h1, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sb, &h1, 4, cudaMemcpyHostToDevice));

    cublasLtMatmulDesc_t op; CB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn)));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa)));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb)));
    cublasLtMatrixLayout_t la, lb, ld;
    CB(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, k, n, k));
    CB(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, k, rows, k));
    CB(cublasLtMatrixLayoutCreate(&ld, CUDA_R_16BF, n, rows, n));
    int batch = E; long long sa_ = (long long) n * k, sb_ = (long long) rows * k, sd_ = (long long) rows * n;
    CB(cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
    CB(cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
    CB(cublasLtMatrixLayoutSetAttribute(ld, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
    CB(cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa_, sizeof(sa_)));
    CB(cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb_, sizeof(sb_)));
    CB(cublasLtMatrixLayoutSetAttribute(ld, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sd_, sizeof(sd_)));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
    cublasLtMatmulHeuristicResult_t res; int found = 0;
    CB(cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, ld, ld, pref, 1, &res, &found));
    if (!found) { printf("fp8: no algorithm\n"); return -1.0f; }
    float one = 1.0f, zero = 0.0f;
    auto run = [&]() { return cublasLtMatmul(lt, op, &one, w, la, x, lb, &zero, d, ld, d, ld, &res.algo, ws, wsz, 0); };
    CB(run());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) CB(run());
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    cudaFree(w); cudaFree(x); cudaFree(d); cudaFree(ws);
    return ms / iters;
}

int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("%s, cc %d.%d, %d SMs\n", p.name, p.major, p.minor, p.multiProcessorCount);
    cublasHandle_t h; cublasCreate(&h);
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    // gate and up: 2048 -> 512 each (as one 2048 -> 1024 GEMM), down: 512 -> 2048
    const int iters = 20;
    for (int rows : {30, 64, 128, 238, 256}) {
        const float b1 = bf16_ms(h, rows, 1024, 2048, iters), b2 = bf16_ms(h, rows, 2048, 512, iters);
        const float f1 = fp8_ms(lt, rows, 1024, 2048, iters), f2 = fp8_ms(lt, rows, 2048, 512, iters);
        const double flop = 2.0 * E * rows * (1024.0 * 2048 + 2048.0 * 512);
        printf("rows/expert %3d: bf16 %.3f + %.3f ms = %.3f ms a layer (%.0f TFLOPS) | fp8 %.3f + %.3f ms = %.3f ms (%.0f TFLOPS)\n",
               rows, b1, b2, b1 + b2, flop / ((b1 + b2) * 1e9), f1, f2, f1 + f2, f1 + f2 > 0 ? flop / ((f1 + f2) * 1e9) : 0.0);
    }
    printf("reference: llama.cpp MMQ (Q4_K) at 238 rows/expert, s13: 144 ms / 40 layers = 3.6 ms a layer\n");
    return 0;
}
