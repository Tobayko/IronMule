Session 3 (2026-12-06), RunPod secure US-MO-2, RTX PRO 6000 Blackwell Server Edition (600 W, driver 595.112.07),
40.8-CPU quota. llama.cpp 0c602eb. HTTP benchmark `lab/pk1/http_bench.py`, 1/8/32 clients, 3 repeats, 32 tokens.

- `http_vllm_same_host.jsonl`: vLLM (image `vllm/vllm-openai:qwen4`, Qwen/Qwen4-35B-A3B-FP8), with MTP and without.
- `http_before_pad4.jsonl`: IronMule c2dc13b (MTP off bands), before PAD4.
- `http_ironmule_pad4.jsonl`: IronMule d7c029d (PAD4), packed prefill with and without MTP, factual check at 8.

docs/LAB.md, "Q4 session 3", has the table and the profiles.
