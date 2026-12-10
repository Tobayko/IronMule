"""A8 in the engine (2026-12-05): one process per arm, 32 sequences of up to 400 prompt tokens in one packed prefill
(timed, median of three after a warm-up), then 16 greedy decode steps; the greedy tokens go to OUT.jsonl for comparison
between arms, with the kernel library's A8 and IP1 call counts.

  python lab/a8/prefill_step.py MODEL.gguf LABEL OUT.jsonl
"""
import ctypes
import json
import os
import statistics
import sys
import time

os.environ.setdefault("IRONMULE_GGML_PACK", "1")
from ironmule.ggml_engine import GgmlEngine  # noqa: E402
from ironmule_product import compare  # noqa: E402

TPL = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def counts():
    path = os.environ.get("IRONMULE_KG_LIB")
    if not path:
        return {}
    lib = ctypes.CDLL(path)
    out = {}
    for name in ("ironmule_a8_calls", "ironmule_ip_calls"):
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.restype = ctypes.c_ulonglong
            out[name] = fn()
    fn = getattr(lib, "ironmule_a8_measurements", None)
    if fn is not None:  # A8T: the library's own A8 / cuBLAS measurements per shape
        buf = ctypes.create_string_buffer(1 << 16)
        fn(buf, len(buf))
        out["a8_measured"] = [json.loads(x) for x in buf.value.decode().splitlines() if x]
    return out


def main():
    gguf, label, out = sys.argv[1:4]
    e = GgmlEngine(gguf, seqs=32, seq_ctx=512, speculate=False, flash_attn=True)
    prompts = compare.performance_prompts(4242, 32, 32)
    ids = [e.tokenize(TPL.format(p))[:400] for p in prompts]
    rows = [(t, j, s, j == len(ids[s]) - 1) for s in range(32) for j, t in enumerate(ids[s])]
    times = []
    for rep in range(4):
        e._clear()
        t0 = time.perf_counter()
        first = e._decode(rows, evict=False)
        times.append(time.perf_counter() - t0)
    nxt, pos, toks = first, [len(x) for x in ids], [list(first)]
    for _ in range(16):
        nxt = e._decode([(nxt[s], pos[s], s, True) for s in range(32)], evict=False)
        pos = [p + 1 for p in pos]
        toks.append(list(nxt))
    rec = {"label": label, "prefill_rows": len(rows), "prefill_ms": round(1e3 * statistics.median(times[1:]), 1),
           "prefill_ms_all": [round(1e3 * t, 1) for t in times], "counts": counts(), "tokens": toks}
    print(json.dumps({k: v for k, v in rec.items() if k != "tokens"}), flush=True)
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
