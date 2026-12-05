"""L40S, Qwen3-32B Q4_K_M, 32 clients: where a 32-client wave goes and what would reach 1.10 x vLLM (theory, CPU only).

Inputs are the archived native traces of PR 73 (lab/autonomous/results/l40s-mixed-bottleneck/span) and the
archived vLLM 0.34.0 reference (266.55 tok/s). Hardware constants are the L40S datasheet figures. Everything else is
a stated assumption, printed beside its result. Run: python lab/l40s_theory/model.py
"""
from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "lab/autonomous/results/l40s-mixed-bottleneck"
VLLM = 266.55
TARGET = 1.10 * VLLM
TOKENS = 32 * 32  # completion tokens per 32-client wave
BW = 864e9  # L40S memory bandwidth, bytes/s
FP16 = 362e12  # L40S dense fp16 tensor throughput, FLOP/s
LAYERS = 64
PARAMS = 31.2e9  # non-embedding parameters of Qwen3-32B
Q4_BYTES = 18.5e9  # Q4_K_M weight bytes read by one full step


def waves():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "span/wave-*-32.json"))):
        d = json.loads(Path(f).read_text())
        calls = d["calls"]
        mixed = [c for c in calls if c["prompt_rows"] > 200]
        short = [c for c in calls if 0 < c["prompt_rows"] <= 200]
        dec = [c for c in calls if c["prompt_rows"] == 0]
        rows.append({"wave": Path(f).stem, "seconds": d["seconds"], "calls": len(calls),
                     "mixed_n": len(mixed), "mixed_s": sum(c["seconds"] for c in mixed),
                     "short_s": sum(c["seconds"] for c in short), "decode_n": len(dec),
                     "decode_s": sum(c["seconds"] for c in dec),
                     "prompt_rows": sum(c["prompt_rows"] for c in calls),
                     "decode32_ms": 1e3 * statistics.median(c["seconds"] for c in dec if c["decode_rows"] == 32)})
    return rows


def linear_prompt_cost(rows):
    """Seconds per prompt row from the short (about 110 rows) and document (about 433 rows) calls at the first wave's
    smallest spans, where attention is small."""
    d = json.loads((ROOT / "span/wave-180341-0-32.json").read_text())["calls"]
    a = statistics.median(c["seconds"] for c in d[:4])
    b = statistics.median(c["seconds"] for c in d[4:8])
    ra = statistics.median(c["prompt_rows"] + c["decode_rows"] for c in d[:4])
    rb = statistics.median(c["prompt_rows"] + c["decode_rows"] for c in d[4:8])
    slope = (b - a) / (rb - ra)
    return slope, a - slope * ra


def main():
    w = waves()
    print("measured waves (stock, 32 clients, native seconds)")
    for r in w:
        print(f"  {r['wave']}: {r['seconds']:.2f} s = {TOKENS / r['seconds']:.1f} tok/s; {r['mixed_n']} document calls "
              f"{r['mixed_s']:.2f} s, short {r['short_s']:.2f} s, {r['decode_n']} decode calls {r['decode_s']:.2f} s "
              f"(32-row step {r['decode32_ms']:.1f} ms), {r['prompt_rows']} prompt rows")
    slope, base = linear_prompt_cost(w)
    rows = statistics.median(r["prompt_rows"] for r in w)
    print(f"\nprompt cost (stock MMQ): {slope * 1e3:.3f} ms a row + {base * 1e3:.1f} ms a call")
    eff = 2 * PARAMS / slope
    print(f"  effective prompt throughput {eff / 1e12:.0f} TFLOP/s ({eff / FP16:.0%} of dense fp16 peak)")
    budget = TOKENS / TARGET
    print(f"\ntarget {TARGET:.1f} tok/s -> {budget:.2f} s a wave; vLLM {TOKENS / VLLM:.2f} s")
    floor_prompt = rows * slope
    print(f"  stock prompt work alone ({rows:.0f} rows): {floor_prompt:.2f} s; with 32 decode steps at the measured "
          f"{statistics.median(r['decode32_ms'] for r in w):.0f} ms: "
          f"{floor_prompt + 32 * statistics.median(r['decode32_ms'] for r in w) / 1e3:.2f} s, "
          f"i.e. at most {TOKENS / (floor_prompt + 32 * statistics.median(r['decode32_ms'] for r in w) / 1e3):.0f} tok/s "
          "with zero attention and zero overhead: the scheduler alone cannot reach the target")

    per_layer_w = PARAMS / LAYERS
    print("\nscenario: dequantise + cuBLAS (PK2, fp32 accumulation) on packed prefills, per layer")
    for eff_tc in (0.6, 0.75):
        deq = per_layer_w * (0.56 + 2 + 2) / BW  # read Q4_K, write fp16, read fp16 again
        per_row = 2 * per_layer_w / (FP16 * eff_tc)
        mmq_row = slope / LAYERS
        cross = deq / (mmq_row - per_row) if mmq_row > per_row else float("inf")
        full = LAYERS * (deq + rows * per_row)
        print(f"  tensor-core efficiency {eff_tc:.0%}: dequant {deq * 1e3:.2f} ms + {per_row * 1e6:.2f} us/row vs MMQ "
              f"{mmq_row * 1e6:.2f} us/row -> cuBLAS wins from about {cross:.0f} rows in one call; "
              f"all {rows:.0f} prompt rows in one call: {full:.2f} s (MMQ {floor_prompt:.2f} s)")
    dec_floor = Q4_BYTES / BW
    print(f"\ndecode floor at 32 rows: weights {Q4_BYTES / 1e9:.1f} GB / {BW / 1e9:.0f} GB/s = {dec_floor * 1e3:.1f} ms "
          f"a step (measured {statistics.median(r['decode32_ms'] for r in w):.1f} ms)")
    print("\nprojected wave (prompt rows packed into one or two calls with masked tiles skipped, 32 decode steps, "
          "0.15 s host and scheduling overhead):")
    for name, prompt_s, step_ms in (("stock MMQ, stock decode", floor_prompt, 53),
                                    ("cuBLAS prefill (60 %), stock decode", 1.95, 53),
                                    ("stock MMQ, decode at 30 ms", floor_prompt, 30),
                                    ("cuBLAS prefill (60 %), decode at 30 ms", 1.95, 30),
                                    ("cuBLAS prefill (75 %), decode at 27 ms", 1.65, 27)):
        wave = prompt_s + 32 * step_ms / 1e3 + 0.15
        print(f"  {name}: {wave:.2f} s -> {TOKENS / wave:.0f} tok/s = {TOKENS / wave / VLLM:.2f} x vLLM")


if __name__ == "__main__":
    main()
