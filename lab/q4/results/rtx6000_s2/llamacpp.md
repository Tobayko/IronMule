# RTX PRO 6000 Blackwell Server Edition, llama.cpp 2ed8d09 (no patches), Qwen4-35B-A3B Q4_K_M
llama-batched-bench -npp 250 -ntg 32 -npl 8,32 -ngl 99 -fa on -c 16384 -b 8192
| ub | npl | T_PP s | S_PP t/s | T_TG s | S_TG t/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1024 | 8 | 0.367 | 5445.1 | 0.316 | 809.8 |
| 1024 | 32 | 0.880 | 9094.2 | 0.606 | 1691.0 |
| 2048 | 8 | 0.260 | 7699.0 | 0.320 | 799.7 |
| 2048 | 32 | 0.699 | 11446.6 | 0.601 | 1704.4 |
| 4096 | 8 | 0.270 | 7406.4 | 0.317 | 806.5 |
| 4096 | 32 | 0.716 | 11168.3 | 0.600 | 1706.0 |
| 8192 | 8 | 0.322 | 6217.0 | 0.320 | 800.0 |
| 8192 | 32 | 0.681 | 11747.2 | 0.600 | 1708.1 |

## nsys (--cuda-graph-trace=node), prefill of 32 x 250 tokens, ub 2048: 533.7 ms of kernels (T_PP 0.624 s)
- mul_mat_q Q8_0 (dense matrices) 94.4 + 9.2, stream-k fixup 6.8
- mul_mat_q Q4_K experts (ids) 68.9 + 43.6
- dsv4_hc_post / hc_pre (hyper-connections) 30.2 + 20.3
- gdn_single (chunked tensor-core DeltaNet, 90 calls) 24.7; gated_delta_net_cuda (per-token, 90 calls) 14.2
- mm_ids_helper 17.8, moe_weighted_reduction 15.7, rms_norm 13.0 + 8.8 + 8.6, im2col 12.9, concat 12.2,
  quantize_mmq_q8_1 11.6, cpy 8.7, bin_bcast mul 8.7, ssm_conv 7.6, cutlass bf16 GEMM 7.5 + 7.3, sigmoid 7.1,
  f32->bf16 6.9
