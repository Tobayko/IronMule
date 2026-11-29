"""L40S decode step (2026-11-29): one engine process, 32 sequences of 400 prompt tokens each (one packed prefill),
then greedy decode steps of 32, 16 and 8 rows. The kernel library comes from the environment (IRONMULE_KG_LIB,
IRONMULE_W4_TABLE), so run one process per arm; the greedy tokens are written for comparison between arms.

  python lab/l40s_theory/decode_step.py MODEL.gguf LABEL OUT.jsonl
"""
import json
import os
import statistics
import sys
import time

os.environ.setdefault("IRONMULE_GGML_PACK", "1")
from ironmule.ggml_engine import GgmlEngine  # noqa: E402
from ironmule_product import compare  # noqa: E402

TPL = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def main():
    gguf, label, out = sys.argv[1:4]
    e = GgmlEngine(gguf, seqs=32, seq_ctx=512, speculate=False, flash_attn=True)
    prompts = compare.performance_prompts(4242, 32, 32)
    ids = [e.tokenize(TPL.format(p))[:400] for p in prompts]
    rec = {"label": label, "kg_lib": os.path.basename(os.environ.get("IRONMULE_KG_LIB", "")),
           "kg": getattr(e, "kg", None), "w4": getattr(e, "w4", None)}
    for width in (32, 16, 8):
        e._clear()
        rows = [(t, j, s, j == len(ids[s]) - 1) for s in range(width) for j, t in enumerate(ids[s])]
        nxt = e._decode(rows, evict=False)
        pos = [len(ids[s]) for s in range(width)]
        times, toks = [], [list(nxt)]
        for step in range(24):
            r = [(nxt[s], pos[s], s, True) for s in range(width)]
            t0 = time.perf_counter()
            nxt = e._decode(r, evict=False)
            times.append(time.perf_counter() - t0)
            pos = [p + 1 for p in pos]
            toks.append(list(nxt))
        rec[f"step_ms_{width}"] = round(1e3 * statistics.median(times[4:]), 2)
        rec[f"tokens_{width}"] = toks
        print(json.dumps({k: v for k, v in rec.items() if not k.startswith("tokens")}, default=str), flush=True)
    with open(out, "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


if __name__ == "__main__":
    main()
