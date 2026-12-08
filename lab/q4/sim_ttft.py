"""Q4 first-token simulation (2026-12-08): the median time to the first token of an HTTP wave, before any pod time.

The benchmark's wave (ironmule_product.compare.performance_prompts) is half short prompts (about 33 tokens with the
chat template) and half long ones (about 466); the client's TTFT is the median over the wave's requests, so at 32
clients the mean of the 16th and 17th first tokens.

Today a burst's prompts go in one packed native call (PK1); llama.cpp's equal split runs it as two passes (all 32
sequences x 33 rows, then the 16 long ones x 433), and no first token leaves before both have run.

TF1 (first tokens early): the burst, already admitted shortest first (GG2: the short prompts hold the lowest sequence
ids), goes in several calls, and each call's first tokens are streamed as soon as it returns:
  - "shorts": the run of shortest prompts, then the rest;
  - "median": calls in length order until n // 2 + 1 requests have their first token, then the rest.

Pass cost model, kernels only, fitted to two measured passes on the RTX PRO 6000 (Qwen4-35B-A3B Q4_K_M):
  1,056 rows (32 x 33) 78 ms (session 8 nsys), 6,576 rows (16 x 411) 369 ms (session 13 k32.txt)
  -> 22.3 ms + 52.7 us a row; 8 requests check: 264 + 1,644 rows -> 145 ms + two graph builds, against the measured
  prompt component of about 157 ms.
Each call pays HOST ms of graph build and input setup before its pass (7-13 ms, session 8). The rest of the measured
TTFT (gather, tokenizing, HTTP delivery) is OVER, calibrated so that the base reproduces the measured median.

  python lab/q4/sim_ttft.py
"""
from __future__ import annotations

import statistics

A_MS, B_MS, HOST = 22.3, 0.0527, 10.0
SHORT, LONG = 33, 466
MEASURED = {8: 163.0, 32: 515.0}  # session 13, IronMule untraced, TTFT p50
VLLM = {8: 81.0, 32: 231.0}  # session 13, vLLM FP8 + MTP, TTFT p50


def pass_ms(rows: int) -> float:
    return A_MS + B_MS * rows


def base(lengths: list[int]) -> tuple[list[float], float]:
    """One packed call: llama.cpp's equal split, every first token after the last pass."""
    rest, t = sorted(lengths), 0.0
    while rest:
        low = rest[0]
        t += HOST + pass_ms(low * len(rest))
        rest = [x - low for x in rest if x > low]
    return [t] * len(lengths), t


def tf1(lengths: list[int], mode: str) -> tuple[list[float], float]:
    order = sorted(lengths)
    n = len(order)
    calls: list[list[int]] = []
    if mode == "shorts":
        k = sum(1 for x in order if x == order[0])
        calls = [order[:k], order[k:]] if k < n else [order]
    else:  # "median": equal-length runs, one call each, until n // 2 + 1 requests are covered
        need, i = n // 2 + 1, 0
        while i < min(need, n):
            j = i
            while j < n and order[j] == order[i] and j < need:
                j += 1
            calls.append(order[i:j])
            i = j
        if i < n:
            calls.append(order[i:])
    firsts, t = [], 0.0
    for call in calls:
        _, spent = base(call)
        t += spent
        firsts += [t] * len(call)
    return firsts, t


def main() -> None:
    for width in (8, 32):
        lengths = [SHORT] * (width // 2) + [LONG] * (width // 2)
        firsts, done = base(lengths)
        over = MEASURED[width] - statistics.median(firsts)
        print(f"{width} clients: base prompt {done:.0f} ms, median first token {statistics.median(firsts) + over:.0f} "
              f"(measured {MEASURED[width]:.0f}, so {over:.0f} ms outside the passes); vLLM {VLLM[width]:.0f}")
        for mode in ("shorts", "median"):
            f, d = tf1(lengths, mode)
            med = statistics.median(f) + over
            p95 = sorted(f)[-max(1, round(0.05 * len(f)))] + over
            print(f"   TF1 {mode:6s}: median {med:5.0f} ms ({VLLM[width] / med:.2f}x vLLM's speed), p95 {p95:4.0f}, "
                  f"prompt work {d:4.0f} ms (+{d - done:3.0f} ms to the wave)")
        for slow in (1.5, 2.0):  # robustness: the small passes cost more than the model says
            global A_MS
            keep, A_MS = A_MS, A_MS * slow
            f, _ = tf1(lengths, "median")
            print(f"   TF1 median with {slow}x the fixed pass cost: median {statistics.median(f) + over:.0f} ms")
            A_MS = keep


if __name__ == "__main__":
    main()
