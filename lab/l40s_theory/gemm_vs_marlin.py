"""Why does vLLM's prefill beat IronMule's on an L40S? (2026-11-30). Qwen3-32B matrix shapes, M prompt rows:
cuBLAS fp16 with fp32 accumulation (IronMule's PK2 path: CUBLAS_COMPUTE_32F), cuBLAS with torch's default reduced
precision reduction, and vLLM 0.11.0's AWQ-Marlin GEMM (uint4, zero points, group 128, fp32 reduce: what vLLM serves
Qwen3-32B-AWQ with). Random weights; times only. Run inside vLLM's environment:
  python lab/l40s_theory/gemm_vs_marlin.py OUT.jsonl"""
import json
import sys

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import awq_marlin_quantize
from vllm.scalar_type import scalar_types

SHAPES = {"qkv": (5120, 10240), "o": (8192, 5120), "gate_up": (5120, 51200), "down": (25600, 5120)}


def timed(fn, reps=10):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def main():
    out = open(sys.argv[1], "a")
    dev = torch.device("cuda")
    print(json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__}), flush=True)
    ws = marlin_make_workspace_new(dev, 4)
    weights = {}
    for name, (k, n) in SHAPES.items():
        w = torch.randn(k, n, device=dev, dtype=torch.float16) * 0.02
        _, q, s, zp = awq_marlin_quantize(w, scalar_types.uint4, 128)
        weights[name] = (w.t().contiguous(), q, s, zp)
        del w
    for m in (32, 448, 2048, 7168):
        tot = {"f32acc": 0.0, "f16red": 0.0, "marlin": 0.0}
        for name, (k, n) in SHAPES.items():
            wt, q, s, zp = weights[name]
            a = torch.randn(m, k, device=dev, dtype=torch.float16)
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            t32 = timed(lambda: a @ wt.t())
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
            t16 = timed(lambda: a @ wt.t())
            tm = timed(lambda: ops.gptq_marlin_gemm(a, None, q, None, s, None, zp, None, None, ws, scalar_types.uint4,
                                                    m, n, k, is_k_full=True, use_atomic_add=False,
                                                    use_fp32_reduce=True, is_zp_float=False))
            flop = 2.0 * m * k * n
            rec = {"m": m, "shape": name, "cublas_f32acc_ms": round(t32, 3), "cublas_f16red_ms": round(t16, 3),
                   "marlin_ms": round(tm, 3), "tflops": {"f32acc": round(flop / t32 / 1e9, 1),
                                                         "f16red": round(flop / t16 / 1e9, 1),
                                                         "marlin": round(flop / tm / 1e9, 1)}}
            tot["f32acc"] += t32; tot["f16red"] += t16; tot["marlin"] += tm
            print(json.dumps(rec), flush=True); out.write(json.dumps(rec) + "\n")
        rec = {"m": m, "shape": "model (64 layers)", **{k2: round(64 * v, 1) for k2, v in tot.items()}}
        print(json.dumps(rec), flush=True); out.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
