Session 4 (2026-12-07), RunPod secure US-MO-2, RTX PRO 6000 Blackwell Server Edition (600 W, driver 595.112.07),
40.8-CPU quota. llama.cpp 0c602eb with IronMule's Q4U1/Q4F1/Q4F2/Q4F3 patch sets (tools/build_ggml.py).
Scripts lab/q4/s4.sh (part 1) and s4b.sh to s4f.sh (parts 2-6, same pod).

- `eb_*.jsonl`: engine A/B (lab/pk1/engine_bench.py), plain and MTP, 1/8/32 requests.
- `k_*.txt`, `k32*.txt`: kernels per decode step from nsys (lab/q4/step_kernels.py, lab/q4/graph_steps.py).
- `http_*.jsonl`: HTTP benchmark (lab/pk1/http_bench.py), 1/8/32 clients, 3 repeats; `*_q.jsonl` the factual check.
- `trace_http.txt`, `timeline_http.jsonl`: part 6, the traced server (engine trace) and the clients' token times.
- `dbg*.jsonl`, `dbg2_reuse_tail.txt`: llama.cpp's graph reuse during MTP drafting (LLAMA_GRAPH_RESULT_DEBUG=2).

docs/LAB.md, "Q4 session 4", has the tables.
