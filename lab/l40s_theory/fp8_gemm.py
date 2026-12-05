"""L40S (2026-11-29): fp16 GEMM (cuBLAS through torch.matmul) against FP8 e4m3 GEMM (torch._scaled_mm, row-wise
scales) on Qwen3-32B's matrix shapes, M prompt rows. Prints one JSON line per shape and M, plus the relative error of
FP8 against fp16 on random data. Run: python lab/l40s_theory/fp8_gemm.py OUT.jsonl"""
import json
import sys

import torch

SHAPES = {"q": (5120, 8192), "kv": (5120, 1024), "o": (8192, 5120), "gate_up": (5120, 51200), "down": (25600, 5120)}
PER_LAYER = {"q": 1, "kv": 2, "o": 1, "gate_up": 1, "down": 1}


def timed(fn, reps=20):
    for _ in range(3):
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
    for m in (448, 1792, 3584, 7168):
        layer16 = layer8 = 0.0
        for name, (k, n) in SHAPES.items():
            a = torch.randn(m, k, device=dev, dtype=torch.float16)
            w = torch.randn(n, k, device=dev, dtype=torch.float16) * 0.02
            t16 = timed(lambda: a @ w.t())
            sa = a.abs().amax(dim=1, keepdim=True).float() / 448.0
            sw = w.abs().amax(dim=1, keepdim=True).float() / 448.0
            a8 = (a.float() / sa).to(torch.float8_e4m3fn)
            w8 = (w.float() / sw).to(torch.float8_e4m3fn)
            f8 = lambda: torch._scaled_mm(a8, w8.t(), scale_a=sa, scale_b=sw.t(), out_dtype=torch.bfloat16)
            t8 = timed(f8)
            ref = (a @ w.t()).float()
            err = float((f8().float() - ref).norm() / ref.norm())
            flop = 2.0 * m * k * n
            rec = {"m": m, "shape": name, "k": k, "n": n, "fp16_ms": round(t16, 4), "fp8_ms": round(t8, 4),
                   "fp16_tflops": round(flop / t16 / 1e9, 1), "fp8_tflops": round(flop / t8 / 1e9, 1),
                   "fp8_rel_err": round(err, 5)}
            layer16 += PER_LAYER[name] * t16
            layer8 += PER_LAYER[name] * t8
            print(json.dumps(rec), flush=True)
            out.write(json.dumps(rec) + "\n")
        rec = {"m": m, "shape": "layer", "fp16_ms": round(layer16, 3), "fp8_ms": round(layer8, 3),
               "model_fp16_ms": round(64 * layer16, 1), "model_fp8_ms": round(64 * layer8, 1)}
        print(json.dumps(rec), flush=True)
        out.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
