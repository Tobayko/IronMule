"""L40S theory check (2026-11-29): one native prefill call of t prompt rows with llama.cpp's MMQ (PK2 threshold 0)
against dequantise + cuBLAS (threshold 128), in one engine process, alternating, after one discarded call each.

  IRONMULE_GGML_UBATCH=8192 python lab/l40s_theory/gemm_rows.py MODEL.gguf OUT.jsonl

Shapes: (a) one sequence, t rows after a 64-token prefix; (b) k documents of 448 rows in k sequences (separate
KV streams, PK1/PS1 packing), one call, the packed-prefill form the theory needs; (c) a 32-row decode step over 32 sequences.
Prints one JSON line per shape and arm (median of --repeats) and the cuBLAS/MMQ ratio.
"""
import argparse
import json
import os
import statistics
import time

os.environ.setdefault("IRONMULE_GGML_UBATCH", "8192")
os.environ.setdefault("IRONMULE_GGML_PACK", "1")
os.environ.setdefault("IRONMULE_GGML_PACK_TOKENS", "8192")
from ironmule.ggml_engine import GgmlEngine, pk2_set_min_rows  # noqa: E402


def timed(e, rows, repeats, reset):
    out = []
    for k in range(repeats + 1):
        reset()
        t0 = time.perf_counter()
        e._decode(rows, evict=False)
        out.append(time.perf_counter() - t0)
    return statistics.median(out[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("out")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    out = open(a.out, "a")

    def emit(rec):
        print(json.dumps(rec), flush=True)
        out.write(json.dumps(rec) + "\n")
        out.flush()

    e = GgmlEngine(a.gguf, seqs=32, seq_ctx=1024, speculate=False, flash_attn=True)
    bos = max(0, int(e.L.llama_vocab_bos(e.vocab)))
    ids = e.tokenize("Field notes on a bridge inspection. " * 2000)
    emit({"shape": "info", "gpu_layers": e.gpu_layers, "pk2_patch": pk2_set_min_rows(0) is not None,
          "ubatch": os.environ.get("IRONMULE_GGML_UBATCH"), "pack": e.pack})

    def clear():
        e._clear()

    # (b) k documents x 448 rows, k sequences, one call
    for k in (1, 2, 4, 8, 16):
        rows = [(ids[(s * 448 + j) % len(ids)], j, s, j == 447) for s in range(k) for j in range(448)]
        res = {}
        for arm in (0, 128, 0, 128):
            pk2_set_min_rows(arm)
            res.setdefault(arm, []).append(timed(e, rows, a.repeats, clear))
        mmq, cub = statistics.median(res[0]), statistics.median(res[128])
        emit({"shape": "docs", "docs": k, "rows": len(rows), "mmq_ms": round(1e3 * mmq, 2),
              "cublas_ms": round(1e3 * cub, 2), "ratio": round(cub / mmq, 3),
              "mmq_ms_per_row": round(1e3 * mmq / len(rows), 4), "cublas_ms_per_row": round(1e3 * cub / len(rows), 4)})

    # (c) one 32-row decode step after 32 prefixes of 448 rows (stock kernels)
    pk2_set_min_rows(0)
    clear()
    for s in range(32):
        e._decode([(ids[(s * 448 + j) % len(ids)], j, s, False) for j in range(448)], evict=False)
    times = []
    for step in range(12):
        rows = [(ids[step], 448 + step, s, True) for s in range(32)]
        t0 = time.perf_counter()
        e._decode(rows, evict=False)
        times.append(time.perf_counter() - t0)
    emit({"shape": "decode32", "step_ms_median": round(1e3 * statistics.median(times[2:]), 2)})
    pk2_set_min_rows(0)


if __name__ == "__main__":
    main()
