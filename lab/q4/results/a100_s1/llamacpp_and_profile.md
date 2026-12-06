# A100 80GB PCIe, llama.cpp 2ed8d09 (no IronMule patches), ggml-org Qwen4-35B-A3B Q4_K_M (merged)

## llama-batched-bench -npp 250 -ntg 32 -npl 1,8,32 -ngl 99 -fa on -c 16384 -b 8192
| ub | npl | T_PP s | S_PP t/s | T_TG s | S_TG t/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 0.189 | 1325.5 | 0.345 | 92.9 |
| 512 | 8 | 0.633 | 3157.2 | 0.566 | 452.5 |
| 512 | 32 | 1.932 | 4141.8 | 1.149 | 891.2 |
| 2048 | 1 | 0.172 | 1450.2 | 0.342 | 93.5 |
| 2048 | 8 | 0.437 | 4572.8 | 0.573 | 446.8 |
| 2048 | 32 | 1.419 | 5637.1 | 1.124 | 911.0 |
| 8192 | 1 | 0.240 | 1041.6 | 0.350 | 91.5 |
| 8192 | 8 | 0.443 | 4516.8 | 0.569 | 449.5 |
| 8192 | 32 | 1.546 | 5173.3 | 1.127 | 908.8 |
| 2048, GDN MMA on sm80 | 1 / 8 / 32 | 0.177 / 0.431 / 1.513 | | 0.342 / 0.570 / 1.121 | 93.6 / 448.8 / 913.4 |
| 2048, -ot per_layer_token_embd=CUDA0 | 1 / 8 / 32 | 0.258 / 0.418 / 1.355 | | 0.342 / 0.568 / 1.120 | 93.6 / 451.1 / 914.3 |

## nsys (--cuda-graph-trace=node), ub 2048, npl 32: kernel ms
Prefill of 32 x 250 tokens (1,316.9 ms of kernels):
- mul_mat_q Q8_0 (dense: attn_qkv_gate, ssm_out, attn, hc, shared experts) 310.4 + 25.8 + stream-k fixup 12.7 + 3.6
- mul_mat_q Q4_K experts (ids) 231.0 + 139.4
- gated_delta_net_cuda (per-token scan; the MMA chunked kernel is not enabled for cc 8.0) 145.4
- dsv4_hc_post / hc_pre (hyper-connections) 57.1 + 31.0
- im2col 28.9, rms_norm 26.1, mm_ids_helper 25.6, quantize_mmq_q8_1 25.5, ssm_conv 18.5, concat 17.9,
  cutlass bf16 GEMM 17.7, moe_weighted_reduction 17.4, f32->bf16 14.9
Decode, 32 rows: 878.0 ms over 32 steps = 27.4 ms of kernels a step (35 ms wall unprofiled):
- Q4_K experts (mmq x=8, ids) 179.1 + 83.0 = 8.2 ms a step
- Q8_0 dense (mmq x=32) 150.4 + 11.0 + stream-k fixups 47.9 + 22.8 = 7.3 ms a step
- gated_delta_net_cuda 78.7 = 2.5 ms a step
- quantize 22.6, cpy 18.9, bf16/f32 GEMMs (cutlass, cublasLt splitK) ~48, hc_post 14.3, sigmoid 11.6, flash attn 10.7
With GDN MMA enabled for cc 8.0: 90 of 180 prefill calls on gdn_single (48.1 ms), 90 on the old kernel (36.2 ms).

## nsys, 1 sequence (-npp 250 -ntg 65 against -ntg 1): 9.4 ms of kernels a decode step (10.7 ms wall)
mul_mat_vec_q Q8_0 2.37 + 0.38 + 0.22 ms; Q4_K experts 0.64 + 0.45; quantize_q8_1 0.64; bf16 vec 0.54 + 0.45;
f32 vec 0.29; then many kernels under 0.3 ms each.
