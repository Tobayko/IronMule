"""L40S (2026-11-30): where IronMule's packed 32-prompt prefill and its 32-row decode step spend GPU time, kernel by
kernel (torch.profiler / CUPTI in the engine's process), in the served IP1 + PS1 + PK6 configuration.
  python lab/l40s_theory/profile_wave.py MODEL.gguf OUT.json"""
import json
import os
import sys
import time

os.environ.setdefault("IRONMULE_GGML_PACK", "1")
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from ironmule.ggml_engine import GgmlEngine, Job  # noqa: E402
from ironmule_product import compare  # noqa: E402
from lab.pk1.native_order import activity  # noqa: E402

TPL = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def main():
    gguf, out = sys.argv[1:3]
    e = GgmlEngine(gguf, seqs=32, seq_ctx=1024, speculate=False, flash_attn=True)
    res = {}
    for rep, seed in enumerate((7001, 7002, 7003)):
        prompts = compare.performance_prompts(seed, 32, 32)
        group = sorted(((s, Job(e.tokenize(TPL.format(p)), 1), 0) for s, p in enumerate(prompts)),
                       key=lambda g: len(g[1].ids))
        group = [(s, job, k) for s, (_, job, k) in enumerate(group)]
        e._clear()
        rows = sum(len(j.ids) for _, j, _ in group)
        if rep < 2:  # warm-ups (W4R repack, cuBLAS handles, buffers)
            e._pack_prefill(group)
            continue
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t0 = time.perf_counter()
            e._pack_prefill(group)
            res["prefill_wall_s"] = time.perf_counter() - t0
        res["prefill_rows"] = rows
        res["prefill"] = activity(prof)
        pos = [len(j.ids) for _, j, _ in group]
        for step in range(4):  # warm decode steps (graphs)
            e._decode([(220, pos[s] + step, s, True) for s in range(32)], evict=False)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t0 = time.perf_counter()
            for step in range(4, 12):
                e._decode([(220, pos[s] + step, s, True) for s in range(32)], evict=False)
            res["decode8_wall_s"] = time.perf_counter() - t0
        res["decode8"] = activity(prof)
    json.dump(res, open(out, "w"), indent=1)
    for key in ("prefill", "decode8"):
        tot = sum(k["device_s"] for k in res[key])
        print(key, "wall", round(res[key + "_wall_s"], 3), "device", round(tot, 3))
        for k in res[key][:25]:
            print("  %8.1f ms %6d  %s" % (1e3 * k["device_s"], k["calls"], k["symbol"][:110]))


if __name__ == "__main__":
    main()
