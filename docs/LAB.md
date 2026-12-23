# Lab notebook

Short, dated notes on experiments that live in `lab/`. Each entry says what was tried, the measured numbers,
the machine and model, what it was compared against, and what follows. Lab code is not shipped; nothing here is
a product claim until its answers were checked against a reference engine on the same model.

## Thesis: rows are free

For a model that does not fit in cache, one decode pass is limited by how fast the weights stream from memory,
not by arithmetic. On a Sapphire-Rapids-class CPU with AMX, the int8 multiply-accumulate hardware should be able
to process many activation rows (concurrent requests, speculation positions of one request, or prompt tokens)
in nearly the time of one row, as long as the weights are read once per pass. llama.cpp pays 2.5-3x the time of
one row for 8 rows on this machine, so if a kernel makes extra rows nearly free, throughput under load, prefill
and exact speculation all rise above llama.cpp. ROW1 tests whether that holds on this VM.

## ROW1

Machine for all entries unless stated: 4 vCPU KVM guest, Intel Sapphire-Rapids-class Xeon at 2.1 GHz
(AMX int8/bf16, AVX-512 VNNI), 2 MiB L2 per core, 260 MiB L3, 15 GB RAM, THP in madvise mode. Reference engine:
llama.cpp commit 4227c9b, Release CPU build, Q8_0 GGUFs. Code: `lab/row1/`.

### 2026-11-11 E0: the machine's physics

Programs: `lab/row1/bw.c` (AVX-512 streaming read of a 2 GiB buffer, best of 5 passes), `lab/row1/peak.c`
(register/L1-resident `tdpbssd` with four independent C tiles; `vpdpbusd` with 12 independent accumulators).

| Measure | 1 thread | 2 threads | 4 threads |
| --- | --- | --- | --- |
| Streaming read, 4 KiB pages (GB/s) | 12.9 | 22.6 | 44-56 (three runs: 56.1, 44.9, 52.7, 44.3) |
| Streaming read, MADV_HUGEPAGE, 2 GiB AnonHugePages confirmed (GB/s) | 13.9 | 24.9 | 46-50 |
| AMX `tdpbssd` int8 (MAC/s) | 2.44e12 | 5.18e12 | 1.04e13 |
| AVX-512 VNNI `vpdpbusd` (MAC/s) | 2.2e11 | 5.6e11 | 1.1e12 |

One thread gets only about a quarter of the bandwidth; four threads are needed to stream. Huge pages make no
clear difference to a plain streaming read (run-to-run noise on this VM is about 10-20%). AMX works at full rate
under KVM: about 9.5x VNNI per thread, about 1,250 MACs per cycle at 2.1 GHz.

Consequence for Qwen3-1.7B Q8_0 (about 1.8 GB of weights, about 1.7e9 MACs per row and pass): a pass bound by
50 GB/s takes about 36 ms. In 36 ms four threads can do 3.7e11 AMX MACs (about 220 rows) or 4e10 VNNI MACs
(about 23 rows). On paper, rows are free up to well past 48 with AMX and up to about 20 with VNNI.

### 2026-11-11 E1: llama.cpp against the physics

`lab/row1/rows_llama.py`: one `llama_decode` call (4 threads, llama-server's polling thread pool, logits for every
row), median of 9 calls after one warm call, after a 32-token prompt in each of 32 sequences (KV 256 cells per
sequence, f16, no flash attention). "seqs" = R sequences with one new position each; "window" = R consecutive
positions of one sequence (removed again after each call). Default load (mmap on, no THP) versus `use_mmap=False`
with `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` (AnonHugePages 3.3 GB on 1.7B and 1.9 GB on 0.6B confirmed in
smaps_rollup; the default load had 0).

Qwen3-1.7B Q8_0, ms per call (default / huge pages):

| R | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| seqs | 48.0 / 44.8 | 86.1 / 67.8 | 96.3 / 73.9 | 109.6 / 90.5 | 158.1 / 122.2 | 268.2 / 233.0 |
| window | 76.7* / 47.2 | 81.5 / 71.6 | 86.6 / 77.4 | 96.9 / 105.2 | 129.4 / 124.0 | 238.3 / 248.2 |

Qwen3-0.6B Q8_0, ms per call (default / huge pages):

| R | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| seqs | 19.8 / 18.8 | 34.8 / 29.9 | 39.1 / 33.9 | 47.9 / 43.1 | 67.7 / 65.9 | 135.6 / 111.0 |
| window | 27.5* / 18.2 | 35.3 / 31.1 | 39.9 / 35.1 | 47.1 / 40.9 | 66.7 / 62.9 | 109.2 / 109.1 |

(*) outliers of a noisy VM; the R=1 seqs figure is the same work. At R=1 llama.cpp reads the 1.7B weights at about
40 GB/s, so it is bandwidth-bound. Beyond that it is compute-bound at a low rate: R=32 on 1.7B is 32 x 1.7e9 MACs in
233-268 ms = 2.0-2.3e11 MAC/s, 2% of the AMX peak measured above. The step from R=1 to R=2 alone costs 1.5-1.8x.

Where the time goes (`lab/row1/prof_llama.py` on a copy of llama.cpp with per-op timers in
`ggml_graph_compute_thread`, per thread, averaged over 8 calls; Qwen3-1.7B, default load):

| R | call | Q8_0 mul_mat compute | Q8_0 barrier wait | f16 mul_mat (attention KQ/KQV) | everything else |
| --- | --- | --- | --- | --- | --- |
| 1 | 49.9 ms | 39.6 ms | 5.1 ms | 1.0 ms | about 3 ms |
| 8 | 96.7 ms | 73.5 ms | 7.3 ms | 6.1 ms | about 8 ms |
| 32 | 241.3 ms | 163.7 ms | 21.6 ms | 27.2 ms | about 25 ms |

Qwen3-0.6B: R=1 19.5 ms (Q8_0 13.9 + 1.7 wait), R=8 43.0 ms (26.7 + 1.9; f16 attention 6.5), R=32 121.7 ms
(59.4 + 7.6; f16 attention 25.8; SET_ROWS 7.5). So about 75-85% of a call is the Q8_0 matmul including the waits at
its end. Which kernel: this build (GGML_NATIVE on a CPU with AMX) puts the Q8_0 weights in ggml's AMX extra buffer
("AMX model buffer size" in the load log, every weight "amx repack"ed). For M=1 it runs the AVX-512 VNNI
`tinygemm_kernel_vnni` in `ggml/src/ggml-cpu/amx/mmq.cpp`; for M>1 it runs `tinygemm_kernel_amx` on 32x32 output
blocks with 32-wide K steps, after thread 0 alone quantizes all activation rows. Not llamafile sgemm, not vec_dot.
The AMX kernel reaches only 2% of the tile peak; the attention part (f16 KV, every sequence attends its full 256-cell
window) is the second cost and grows linearly with rows.

Huge pages (no mmap plus glibc hugetlb=1) give llama.cpp 5-25% on most rows here, at the edge of the noise:
1.7B one request 20.8 -> 22.3 tokens/s, 8 rows 73 -> 88 tokens/s; 0.6B one request 50.5 -> 53.2, 8 rows 167 -> 186.

### 2026-11-11 E2: our AMX kernel on the real weights

`lab/row1/gemm.c` (built as `libgemm.so`, driven by `lab/row1/e2_pass.py`). A "pass" is all 197 Q8_0 matrices of the
model in forward order (28 x q, k, v, o, gate, up, down, then the tied 151,936 x 2,048 output matrix; 1.72e9 weights
for Qwen3-1.7B, 0.60e9 for Qwen3-0.6B), each split over 4 pinned threads by pairs of 16-column output tiles, with
a spin barrier after each matrix; activations are int8 noise (values do not change the time). Weights repacked so
each thread streams its share strictly sequentially (n-tile pairs interleaved), software prefetch 16 KiB ahead
into L2. Only matmuls: no attention, norms, rope or activation quantization.

- Variant A: exact Q8_0 semantics. K steps of 32, per step `tdpbssd` into fresh C tiles, tile store, then
  float scale by weight f16 scale x activation scale and accumulate in AVX-512 registers. Same bytes as Q8_0.
- Variant B: one float scale per weight row (requantized from the Q8_0 values) and per activation row; int32
  accumulation over the whole K, scaled once at the end. 1 byte per weight.

ms per pass, best / median of three alternating runs, 4 threads. "huge" = `MADV_HUGEPAGE` on the packed weights
(AnonHugePages 3.3 GB / 0.66 GB confirmed); "4K" = `MADV_NOHUGEPAGE`.

Qwen3-1.7B:

| R | 1 | 2 | 4 | 8 | 16 | 32 | 48 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A huge | 48.0 / 48.5 | 43.3 / 45.8 | 47.8 / 49.6 | 57.8 / 64.1 | 64.6 / 70.5 | 91.4 / 93.8 | 146.3 / 152.6 |
| A 4K | 46.7 / 48.6 | 45.6 / 48.0 | 48.7 / 51.1 | 61.4 / 66.3 | 70.1 / 70.2 | 108.6 / 119.9 | 148.3 / 148.7 |
| B huge | 40.1 / 41.4 | 38.5 / 40.3 | 38.9 / 47.1 | 41.1 / 41.8 | 41.9 / 45.4 | 51.5 / 53.4 | 72.9 / 81.3 |
| B 4K | 42.2 / 45.6 | 40.8 / 48.4 | 41.5 / 50.7 | 42.4 / 54.7 | 42.6 / 52.3 | 56.0 / 69.4 | 65.1 / 76.2 |
| llama.cpp Q8_0 matmul incl. its waits (E1) | 44.7 | | | 80.8 | | 185.3 | |

Qwen3-0.6B:

| R | 1 | 2 | 4 | 8 | 16 | 32 | 48 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A huge | 18.1 / 18.7 | 17.3 / 17.3 | 17.4 / 18.3 | 20.7 / 21.5 | 23.9 / 24.3 | 33.9 / 36.2 | 58.2 / 58.7 |
| B huge | 14.6 / 14.9 | 14.4 / 14.8 | 14.7 / 15.2 | 15.1 / 15.2 | 15.8 / 16.7 | 20.4 / 20.7 | 30.0 / 30.8 |
| B 4K | 15.0 / 15.3 | 15.3 / 15.3 | 15.0 / 15.9 | 15.1 / 15.9 | 17.4 / 18.3 | 20.8 / 21.3 | 29.5 / 32.1 |
| llama.cpp Q8_0 matmul incl. waits (E1) | 15.6 | | | 28.6 | | 67.0 | |

Rows are close to free with variant B: 16 rows cost 1.05-1.1x one row, 32 rows 1.3-1.4x, 48 rows 1.8-2x
(B at R=1 is at 42-47 GB/s, the machine's streaming bandwidth). Variant A is bound by its per-32 float
post-processing: 16 rows 1.35x, 32 rows 1.9x. Against llama.cpp's own Q8_0 matmul time (E1): A is 1.3x faster at
8 rows and 2x at 32; B is 2x at 8 rows and 3.6x at 32. Huge pages: no reliable difference (within noise).
The VM is noisy: single runs of the same configuration varied between 40 and 68 ms.

Accuracy (`lab/row1/e2_acc.py`, Qwen3-1.7B, 16 real tokens; activations = real embedding rows -> RMSNorm x the
layer's norm weight, and SiLU(gate) x up computed in float for ffn_down; not hidden states of a full forward).
Relative Frobenius error against float64 math on the dequantized Q8_0 weights:

| tensor | llama.cpp Q8_0 arithmetic (numpy emulation) | ours A | ours B | A vs llama |
| --- | --- | --- | --- | --- |
| blk.0 attn_q / ffn_down | 4.5e-3 / 8.5e-3 | 4.5e-3 / 8.5e-3 | 1.7e-2 / 4.1e-2 | 1.3e-7 / 2.4e-7 |
| blk.14 attn_q / ffn_down | 6.8e-3 / 9.7e-3 | 6.8e-3 / 9.7e-3 | 2.0e-2 / 6.2e-2 | 1.5e-7 / 2.5e-7 |
| blk.27 ffn_up / ffn_down | 1.0e-2 / 6.9e-3 | 1.0e-2 / 6.9e-3 | 7.8e-2 / 6.9e-2 | 1.3e-7 / 2.6e-7 |
| output | 1.7e-3 | 1.7e-3 | 5.7e-3 | 1.2e-7 |

A equals llama.cpp's arithmetic to 1e-7 (summation order). B is 3-10x worse. `lab/row1/e2_decomp.py` splits
B's error: per-row int8 weights alone give 5e-3 to 1.3e-2 (close to llama's total), per-row int8 activations
give 1e-2 to 7.8e-2 (the dominant part, from outlier channels). With 16-bit activations (hi and lo int8 halves,
numpy emulation) B's error falls to the weight-only figure, 5e-3 to 1.3e-2, i.e. 1-2x llama's. That variant
("B16") costs B's time at 2R rows: 8 rows about 42 ms, 16 rows about 52 ms, 24 rows about 73 ms on 1.7B.

### 2026-11-11 Step 4: variant A inside llama.cpp

Patch (`lab/row1/ggml_patch/row1_kern.h` and `mmq.cpp.diff` against `ggml/src/ggml-cpu/amx/mmq.cpp` of llama.cpp
4227c9b, applied to a copy of the tree): at load, every Q8_0 weight in the AMX buffer is packed a second time into
variant A's layout (huge-page mmap; ggml's own layout stays for its M=1 VNNI kernel); `ggml_backend_amx_mul_mat`
runs variant A for 2 <= M <= 48, after ggml's own Q8_0 quantization of the activations. `ROW1_GGML=0` turns it
off in the same build. Load: no mmap, glibc hugetlb=1.

Answers (`lab/row1/e4_check.py`, Qwen3-1.7B, 4 questions decoded together, 40 greedy tokens): both settings give
the same correct answers (Paris; 8 legs; William Shakespeare; 17 x 3 = 51). Two of four continuations are
token-identical over 41 tokens, two diverge after the answer (token 19 and 22, wording only), as expected from
a different float summation order.

ms per `llama_decode` call (rows_llama.py), two runs each, off -> on:

| model, rows | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| 1.7B seqs run 1 | 47.1 -> 74.0* | 75.5 -> 84.3 | 79.0 -> 92.0 | 99.2 -> 104.6 | 116.3 -> 105.7 | 217.1 -> 156.2 |
| 1.7B seqs run 2 | 46.1 -> 46.6 | 76.4 -> 64.0 | 93.2 -> 62.2 | 105.1 -> 94.7 | 140.9 -> 135.3 | 260.0 -> 176.2 |
| 1.7B window run 1 | 45.4 -> 44.1 | 73.4 -> 57.2 | 78.7 -> 63.7 | 92.7 -> 81.9 | 128.1 -> 102.2 | 266.0 -> 157.0 |
| 1.7B window run 2 | 74.9* -> 49.6 | 91.0 -> 59.9 | 85.5 -> 66.2 | 86.5 -> 92.2 | 114.6 -> 113.4 | 221.7 -> 175.5 |
| 0.6B seqs run 1 | 18.5 -> 17.7 | 31.9 -> 24.7 | 37.9 -> 28.3 | 58.2 -> 38.4 | 78.6 -> 55.6 | 141.7 -> 99.6 |
| 0.6B window run 1 | 22.4 -> 18.2 | 33.4 -> 28.3 | 36.2 -> 31.5 | 52.6 -> 47.0 | 75.8 -> 56.1 | 120.3 -> 97.5 |

(*) noise; R=1 does not use the patch. Per-op profile at 1.7B (prof_llama.py, off -> on): Q8_0 matmul plus its
waits 77.2 -> 70.1 ms at 8 rows and 176.9 -> 114.9 ms at 32 rows; attention (f16 mul_mat) stays 6.5 ms and
24-27 ms; the rest of the call about 10 ms and 30 ms. So at 32 rows the patch gives 1.3-1.7x per call, at 8 rows
5-15%, at 2-4 rows 1.2-1.3x on the window. The exact variant A is limited by its per-32 scaling, and beyond
16 rows attention and the other ops are a third of the call.

What follows: rows are close to free only with long int32 accumulation (variant B family). Exact Q8_0 semantics
cannot get there without a cheaper per-block scale step. The next experiment is B16 (per-row int8 weights,
16-bit activations as two int8 rows) in this same hook, run through the answer check and a perplexity
comparison against stock llama.cpp, plus attention for many rows (unified KV, only the filled cells).
No ledger entry was written for ROW1 (lab work; the research repository was not used).

### 2026-11-11 ROW1 round 2, part 1: B and B16 in the ggml hook

`lab/row1/ggml_patch/` (header plus diff against `ggml-cpu/amx/mmq.cpp` of 4227c9b), `ROW1_GGML=0|A|B|B16`, read
at load (which second packing is built) and at run time. B and B16 now serve every M including 1; rows above 48
kernel rows run in chunks of 32 with the weight-pair outer loop, so a weight block is read from RAM once and then
from L2 for every further chunk. Activation quantization for B/B16 is split over all threads (A still uses ggml's
thread-0 quantization). B16 splits each activation row (scale amax/32639) into high = (v+128)>>8 and low = v-256*high,
both int8; worst-case int32 sum per kernel row for K=6144 is 127*128*6144 = 1.0e8, far inside int32; high and low
are combined in float after the accumulation. Resident: A's second copy is the Q8_0 size (1.83 GB for 1.7B,
0.64 GB for 0.6B), B/B16's is 1 byte per weight plus a float per row (1.72 GB, 0.60 GB), beside ggml's own copy.

### 2026-11-11 ROW1 round 2, part 2: answers

Stock = the same patched build with `ROW1_GGML=0`. Perplexity: the project's fixed text, 16 chunks of 512 tokens,
each one 512-row decode (`lab/row1/ppl.py`, GgmlEngine.chunk_nll; tokenized with the GGUF's tokenizer). Facts:
`lab/row1/facts.py`, 50 questions, greedy, `/no_think`, at most 48 tokens, decoded 8 at a time.

| Model | Variant | Perplexity | Ratio to stock | Facts correct | Right/wrong differs from stock | Answer text identical to stock | Time of the 16 x 512 scoring |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.6B | stock | 32.156 | 1 | 48/50 | - | 50 | 33.3 s |
| 0.6B | A | 32.151 | 0.9998 | 48/50 | 0 | 42 | 29.6 s |
| 0.6B | B | 33.004 | 1.0264 | 47/50 | 1 | 18 | 22.2 s |
| 0.6B | B16 | 32.348 | 1.0060 | 48/50 | 0 | 38 | 22.2 s |
| 1.7B | stock | 21.619 | 1 | 47/50 | - | 50 | 65.2 s |
| 1.7B | A | 21.639 | 1.0009 | 48/50 | 1 | 41 | 50.9 s |
| 1.7B | B | 22.158 | 1.0249 | 48/50 | 1 | 16 | 25.1 s |
| 1.7B | B16 | 21.523 | 0.9956 | 48/50 | 1 | 34 | 31.7 s |

The fact differences: on 1.7B stock spent its 48 tokens writing out 2^10 as a product and never reached 1024; A, B
and B16 answered 1024. On 0.6B, B's answer to 1000 - 357 was cut by the token limit. Stock misses on both models:
capital of Japan (0.6B says Osaka), "hardest natural substance" (hedges). A and B16 keep the quality (perplexity
within 0.1% / 0.6%); B costs 2.5% perplexity from its 8-bit per-row activations and is dropped from part 3.

### 2026-11-11 ROW1 round 2, part 3: speed end to end

Stock = the patched build with `ROW1_GGML=0`. B is out (part 2). Drivers: `lab/row1/rows_llama.py` (now 48 sequences),
`lab/row1/serve.py` (llama-server of the patched copy, `-t 4 -np N -c N*2048 --temp 0 --no-webui`, N streaming chat
requests at once, 64 tokens each, different short story prompts; one warm-up block, median of 3 blocks), summary
`lab/row1/summ3.py`. Raw files in the session scratchpad (`row1/p3`).

ms per `llama_decode` call, R sequences one new position each (default load, single run of 9 calls, median):

| Model | Variant | R=1 | 2 | 4 | 8 | 16 | 32 | 48 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.7B | stock | 46.7 | 76.9 | 104.1 | 113.6 | 160.4 | 232.1 | 466.3 |
| 1.7B | A | 46.2 | 82.1 | 88.0 | 96.7 | 106.9 | 164.5 | 258.0 |
| 1.7B | B16 | 48.1 | 52.2 | 58.3 | 69.0 | 81.4 | 125.9 | 168.7 |
| 0.6B | stock | 19.4 | 30.1 | 33.7 | 52.5 | 70.6 | 114.3 | 192.2 |
| 0.6B | A | 20.6 | 26.3 | 30.7 | 56.8 | 81.4 | 115.4 | 144.1 |
| 0.6B | B16 | 23.7 | 22.0 | 25.6 | 31.8 | 47.0 | 102.8 | 113.7 |

Serving, total tokens/s over the block's wall time, mean time to first token in brackets:

| Model | Setting | N=1 | N=8 | N=16 | N=32 |
| --- | --- | --- | --- | --- | --- |
| 1.7B | original unpatched llama-server | | 56.2 (0.77 s) | | |
| 1.7B | stock | 17.2 (0.06) | 59.9 (0.63) | 85.6 (0.77) | 89.4 (1.94) |
| 1.7B | stock, --no-mmap + hugetlb | 18.6 (0.06) | 64.8 (0.65) | 88.5 (1.35) | 97.1 (2.02) |
| 1.7B | A | 17.1 (0.08) | 71.0 (0.60) | 96.5 (1.16) | 125.5 (1.64) |
| 1.7B | B16 | 18.2 (0.08) | 86.6 (0.44) | 124.2 (0.71) | 151.4 (1.00) |
| 1.7B | B16, --no-mmap + hugetlb | 17.2 (0.06) | 91.7 (0.43) | 129.7 (0.78) | 162.7 (1.02) |
| 1.7B | stock, -fa | | | 98.8 (1.25) | 104.1 (1.83) |
| 1.7B | B16, -fa | | | 148.7 (0.57) | 189.3 (0.95) |
| 0.6B | original unpatched llama-server | | 108.1 (0.40) | | |
| 0.6B | stock | 38.2 (0.03) | 108.0 (0.38) | 145.9 (0.67) | 162.2 (0.95) |
| 0.6B | A | 43.6 (0.03) | 117.9 (0.34) | 155.3 (0.58) | 175.3 (0.79) |
| 0.6B | B16 | 38.1 (0.03) | 145.9 (0.18) | 183.8 (0.28) | 203.5 (0.65) |

B16 against stock: 1.7B 1.45x at 8 requests, 1.45x at 16, 1.7x at 32 (1.8x with -fa on both, 2.1x for B16 -fa
against stock default); first tokens 30-50% sooner. 0.6B 1.35x / 1.26x / 1.25x. The patched stock binary matches the
original llama-server at N=8 (59.9 vs 56.2 and 108.0 vs 108.1).

One request alone, 128 tokens, tokens/s (median of 3): 1.7B stock 18.1, stock + huge pages 20.0, B16 + huge pages
19.5, A + huge pages 17.7; 0.6B stock 45.3, stock + huge pages 46.5, B16 + huge pages 41.2, A + huge pages 40.9. As
expected one row gains nothing: it is bandwidth-bound already; B16 at one row costs two kernel rows and is level on
1.7B, 11% behind on 0.6B.

### 2026-11-11 ROW1 round 2, part 4: prefill

One request, prompt cut from the fixed text, `n_predict` 1, prompt cache off; llama-server's reported prompt
tokens/s, median of 3 (default batch: `-b 2048 -ub 512`; second figure with `-b 2048 -ub 2048`):

| Model | Variant | 512 tokens | 2,000 tokens |
| --- | --- | --- | --- |
| 1.7B | stock | 145 / 159 | 127 / 109 |
| 1.7B | A | 207 / 214 | 175 / 138 |
| 1.7B | B16 | 350 / 342 | 243 / 173 |
| 0.6B | stock | 310 / 308 | 219 / 175 |
| 0.6B | A | 392 / 398 | 263 / 178 |
| 0.6B | B16 | 544 / 515 | 317 / 216 |

B16 prefills 2.4x (512) and 1.9x (2,000) faster on 1.7B, 1.75x / 1.45x on 0.6B. One 2,048-row ubatch is slower than
four of 512 on every variant (the f16 attention over the long window grows). The longer prompt loses more because
attention is untouched.

### 2026-11-11 ROW1 round 2, part 5: what costs now

Per-op timers (prof_llama.py, 1.7B, B16, huge pages), per call: R=1 50.2 ms (Q8_0 39.3 + 5.4 wait); R=8 76.5 ms
(Q8_0 45.3 + 11.8 wait, f16 attention 6.6, set_rows 1.7, rest about 4); R=32 147.8 ms (Q8_0 68.0 + 22.7 wait,
f16 attention 23.7, set_rows 6.6 + 2.6 wait, norms, rope, softmax, glu about 12). At 32 rows the matmul compute is
46% of the call, the barrier waits around it 15%, attention 16%. Next: (1) the barrier waits (imbalance between
threads of the matmul and its quantization phase; the KV-window attention also waits); (2) attention, where -fa
alone already gives B16 +25% at 32 requests; (3) the kernel itself: 32 rows in B16 are 64 kernel rows,
64 x 1.72e9 MACs in 68 ms = 1.6e12 MAC/s, 16% of the AMX peak, so a better large-M loop order still has room.

### 2026-11-11 ROW1 round 3, part 1: waits, large M, B8s

Changes in the hook (B, B16, B8s paths): (1) work is handed out from one atomic counter in units of pair groups
(about 8 units per thread) instead of a fixed split, after activation quantization on all threads
(`ROW1_DYN=0` restores the fixed split); (2) rows above one chunk are cut into row blocks whose packed activations
fit in 768 KiB of L2 (`ROW1_RBKB`), and work units are (row block, pair group) in row-block order, so the
activation block stays in L2 while the weights stream over it; (3) new variant B8s (`ROW1_GGML=B8S`, `ROW1_SEG`):
B's weights, int8 activations with one scale per row and K-segment, int32 accumulation within a segment.

Barrier waits (per-op timers, 1.7B, B16, huge pages, ms per call, fixed split -> dynamic units):
R=1 call 55.1 -> 49.0 (Q8_0 wait 8.2 -> 2.7); R=8 79.3 -> 63.3 (wait 12.1 -> 2.3); R=32 151.7 -> 124.2 (Q8_0
compute 71.1 -> 66.4, wait 19.3 -> 3.3; f16 attention without -fa 26.5; total waits of the call 29.7 -> 10.8).
The waits were imbalance inside the matmul, not ggml's per-op barrier; no fused q/k/v call was tried, since the
remaining Q8_0 wait is 3 ms. The plain rows tables of the same two settings varied by up to 40% between runs.

Row blocks for prefill (B16, 1.7B, llama-server default batch, prompt tokens/s, 3 runs): 512 tokens 359/364/337
without -> 411/385/378 with; 2,000 tokens 241/233/249 -> 253/255/258. Profile of one 512-token decode (1.7B, ms):
stock Q8_0 2,476 + 384 wait, f16 attention 444, softmax 104; B16 Q8_0 794 + 9 wait, f16 attention 470, softmax 109.
B16's matmul runs 1,024 kernel rows x 1.72e9 MACs in 0.79 s = 2.2e12 MAC/s, 21% of AMX peak (from 16% at
32 rows before). A further loop order (B tiles held across two row chunks, or K-sliced C accumulation) was not
built; the f16 attention is now 60% of B16's matmul time in a 512-token prefill.

B8s answers (perplexity ratio to stock, facts, answers whose right/wrong differs from stock):

| Model | Segment | Ratio | Facts | Differs |
| --- | --- | --- | --- | --- |
| 0.6B | 128 | 1.0104 | 47/50 | 1 (1000 - 357) |
| 0.6B | 256 | 1.0105 | 47/50 | 1 (1000 - 357) |
| 0.6B | 512 | 1.0184 | 47/50 | 1 (1000 - 357) |
| 1.7B | 128 | 0.9980 | 47/50 | 0 |
| 1.7B | 256 | 1.0012 | 46/50 | 1 (insect legs) |
| 1.7B | 512 | 1.0084 | 47/50 | 0 |

B8s fails the 1.005 bound on 0.6B at every segment size (B16 was 1.006 there); on 1.7B segment 128 passes. Speed
on 1.7B (segment 128) below: slower than B16 at every row count, because its per-segment float step costs more than
B16's second kernel row. B16 stays the variant.

Speed on 1.7B with dynamic units and row blocks, huge pages (`--no-mmap`, glibc hugetlb=1). Rows table, ms per call:

| Variant | R=1 | 8 | 16 | 32 | 48 |
| --- | --- | --- | --- | --- | --- |
| stock | 49.1 | 100.3 | 134.0 | 247.9 | 410.3 |
| B16 | 47.3 | 63.9 | 78.9 | 130.4 | 173.4 |
| B8s (128) | 48.8 | 67.6 | 89.2 | 135.9 | 189.0 |

Serving, llama-server with `-fa --no-mmap` and hugetlb, total tokens/s (mean first-token time), median of 3 blocks:

| Variant | N=8 | N=16 | N=32 |
| --- | --- | --- | --- |
| stock -fa | 65.5 (0.78 s) | 103.5 (0.98 s) | 108.9 (1.91 s) |
| B16 -fa | 107.1 (0.31 s) | 163.0 (0.64 s) | 216.0 (0.81 s) |
| B8s (128) -fa | 96.9 (0.36 s) | 146.2 (0.66 s) | 189.8 (0.99 s) |

B16 is now 1.64x / 1.57x / 1.98x stock with -fa (round 2: 1.50x / 1.82x at N=16 / 32), first tokens 2.4x sooner.

Prefill again (prompt tokens/s, median of 3; 512 / 2,000 tokens): B16 default 385 / 255; B8s 366 / 233; with -fa
stock 138 / 59 and B16 318 / 76, i.e. llama.cpp's flash attention on this CPU makes long prompts much slower and
should stay off for prefill.

### 2026-11-11 ROW1 round 3, part 2: vocabulary shortlist (offline only)

Hidden states: the output matmul's input, captured by the hook (`ROW1_DUMP`) while scoring the fixed text with the
stock path (8,196 positions per model). Exact = float32 on the dequantized Q8_0 output matrix (151,936 rows).
`lab/row1/shortlist.py` (all positions) and `lab/row1/shortlist2.py` (PCA fitted on the first half, tested on the
other 4,098). Recall = share of positions whose exact argmax is in the sketch's top k. Full matrix: 330 MB (1.7B),
165 MB (0.6B).

| Model | Sketch | Size MB | k=16 | 64 | 256 | 1024 |
| --- | --- | --- | --- | --- | --- | --- |
| 1.7B | int4 per row | 155.9 | 0.9999 | 1.0 | 1.0 | 1.0 |
| 1.7B | sign bits x row mean | 39.2 | 0.875 | 0.953 | 0.988 | 0.998 |
| 1.7B | int2 per row | 78.1 | 0.402 | 0.527 | 0.634 | 0.732 |
| 1.7B | rotation by W's top singular vectors, d=512 int8 | 78.4 | 0.159 | 0.213 | 0.273 | 0.337 |
| 1.7B | PCA of hidden states, d=256 int8 | 39.5 | 0.904 | 0.966 | 0.991 | 0.998 |
| 1.7B | PCA d=512 int4 | 39.5 | 0.956 | 0.990 | 0.997 | 1.0 |
| 1.7B | PCA d=512 int8 | 78.4 | 0.965 | 0.992 | 0.9985 | 1.0 |
| 0.6B | PCA d=256 int8 | 39.5 | 0.943 | 0.985 | 0.996 | 0.9995 |
| 0.6B | PCA d=512 int4 | 39.5 | 0.988 | 0.998 | 0.9998 | 1.0 |
| 0.6B | PCA d=512 int8 | 78.4 | 0.990 | 0.998 | 0.9998 | 1.0 |

W's own singular directions are useless (top 512 of 2,048 hold 42% of its energy); the hidden states' principal
directions work (top 512 hold 97% / 98% of their variance). Certified rate (Cauchy-Schwarz bound on the dropped
dimensions plus rounding): 0 for every sketch and k except 0.005 (0.6B, d=512 int8, k=1024); the bound is far too
loose to prove anything. No sketch reaches recall 1.0 at k <= 256, so by the round's rule the shortlist was not
built into the hook. What it would give: PCA d=512 int4 + 1,024 exact rows reads about 42 MB instead of 330 MB,
about 16% of a 1.7B pass (at most about +19% tokens/s for one request), uncertified (no miss in 4,098 positions).

### 2026-11-11 ROW1 round 3, part 3: copy-from-context drafts

`lab/row1/drafts.py`, `ironmule.speculation.draft` (2-3 token suffix match), share of all positions where the
first 1 / 2 / 3 drafted tokens are right. Fixed text (truth = the text, 8,192 positions; same tokenizer for both
models): draft available 7.8%, right 1.0% / 0.2% / 0.06%. Greedy fact answers (truth = the stock answers, context =
prompt + answer so far): 1.7B (1,460 positions) available 17.3%, right 9.5% / 5.8% / 3.7%; 0.6B (1,057) available
17.4%, right 8.9% / 4.4% / 2.1%. Copy drafts are rarely right on prose and short answers; a speculation step on this
kernel would need a better drafter (n-gram tables from a corpus or a small model) to pay.

### 2026-11-11 ROW1 round 4, part 1: one request at 4 bit (stock llama.cpp)

Files: `unsloth/Qwen3-1.7B-GGUF` Q4_0 and Q4_K_M. In both the tied output matrix (`token_embd`) is Q6_K and stays in
the plain CPU buffer (ggml's AMX buffer refuses it); everything else goes to ggml's AMX buffer (1,002 MiB for Q4_0,
1,068 MiB for Q4_K_M, beside 244 MiB of CPU buffer). Patched build with the hook off (it touches only Q8_0 here),
`--no-mmap` and hugetlb.

| File | 1 request, 128 tokens (tok/s) | call at R=1 | R=8 | R=16 | R=32 | bytes per pass | overall GB/s at R=1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q8_0 (round 2/3, for comparison) | 20.0 | 47-49 ms | 64-100 | 79-134 | 130-248 | 1.83 GB | 37-39 |
| Q4_0 | 20.3 / 21.1 / 20.4 | 40.5 ms | 131.6 | 175.9 | 316.4 | about 1.31 GB | 32 |
| Q4_K_M | 13.2 / 13.7 / 13.5 | 69.1 ms | 170.5 | 224.5 | 358.5 | about 1.38 GB | 20 |

Per-op profile at R=1 (ms per call, compute + wait): Q4_0: q4_0 matmuls (193 nodes) 16.8 + 3.3, the Q6_K output
matrix (1 node) 13.5, q4_1 (3 nodes) 0.5, f16 attention 1.0. Q4_K_M: q4_K (168 nodes) 32.0 + 8.0, q6_K (29 nodes:
half the ffn_down/attn_v and the output) 24.4 + 2.3. Kernels: ggml's AMX extra buffer handles q4_0, q4_1, q4_K and
q6_K in `ggml-cpu/amx/mmq.cpp` (M=1: `tinygemm_kernel_vnni`, M>1: `tinygemm_kernel_amx`); the output matrix in the CPU
buffer runs ggml's generic Q6_K x Q8_K `vec_dot` loop.

Reading: Q4_0's layers are bandwidth-bound already (about 1.0 GB in 20 ms, 50 GB/s), but its Q6_K output matrix is
compute-bound (256 MB in 13.5 ms, 19 GB/s) and takes a third of the call. Q4_K_M is compute-bound throughout
(20 GB/s): one request is slower than with Q8_0 (13.5 vs 20 tok/s) although it reads 25% fewer bytes. At more rows
both 4-bit formats are much worse than Q8_0 (R=8 Q4_0 132 ms against Q8_0 B16 64 ms). So there is room: for one
request mainly on Q4_K_M and in the Q6_K output matrix, and for every format at R > 1.

### 2026-11-11 ROW1 round 4, part 2: Qwen3-4B Q8_0 (`Qwen/Qwen3-4B-GGUF`)

Stock `-fa` against B16 `-fa`, both `--no-mmap` with hugetlb; context capped at 32,768 tokens (KV for 32 x 2,048
would not fit beside two weight copies in 15 GB). Quality: perplexity stock 17.619, B16 17.596 (ratio 0.9987);
facts 49/50 both (both miss 1000 - 357), no answer differs in right/wrong.

Serving, total tokens/s (mean first-token time), 3 blocks:

| Variant | N=1 | N=8 | N=16 | N=32 |
| --- | --- | --- | --- | --- |
| stock -fa | 9.0 / 8.2 / 8.3 (0.13-0.15 s) | 30.6 / 32.5 / 32.0 (1.5-1.9 s) | 52.2 / 55.6 / 58.7 (1.0-2.7 s) | 52.7 / 52.9 / 56.9 (3.4-5.2 s) |
| B16 -fa | 9.6 / 9.1 / 8.6 (0.10-0.12 s) | 54.3 / 57.1 / 55.7 (0.55-0.66 s) | 84.3 / 87.7 / 86.2 (0.72-1.29 s) | 65.9 / 57.0 / 9.9 (4-10 s) |

B16 is 1.75x stock at N=8 and 1.55x at N=16 (1.7B: 1.64x and 1.57x). At N=32 B16 collapsed: ggml's own AMX copy
(4.3 GB) plus our packed copy (4.0 GB) plus 4.8 GB of KV leave no room, and the machine reclaims pages. Prefill
(prompt tokens/s, 3 runs, no -fa): 512 tokens stock 66 / 68 / 71, B16 152 / 164 / 167 (2.4x); 2,000 tokens stock
58 / 55 / 52, B16 101 / 108 / 104 (1.9x).

### 2026-11-11 ROW1 round 4, part 3: Hadamard rotation for one kernel row per row (offline)

`lab/row1/capture.py` captures the real inputs of 9 matmuls per model (layers 2, 14, 26: attn_q, ffn_up, ffn_down;
one 512-token chunk of the fixed text, stock path; last 256 rows used); `lab/row1/rotation.py` computes relative
Frobenius error against float64 on the dequantized Q8_0 weights. Rotation R = random signs x block Hadamard (block
2048 on 1.7B, 1024 on 0.6B), weights W R requantized per row to int8, activations x R quantized per row.

| Tensor (1.7B) | llama Q8_0 | B | B16 | rotated B | rotated B16 | max/std of x, before / after |
| --- | --- | --- | --- | --- | --- | --- |
| blk.2.attn_q | 7.3e-3 | 3.9e-2 | 6.9e-3 | 8.3e-3 | 6.1e-3 | 22.5 / 3.4 |
| blk.2.ffn_up | 2.1e-2 | 1.2e-1 | 1.6e-2 | 2.0e-2 | 1.5e-2 | 26.8 / 3.1 |
| blk.2.ffn_down | 1.0e-2 | 7.9e-2 | 1.1e-2 | 1.3e-2 | 9.0e-3 | 30.1 / 3.8 |
| blk.14.attn_q | 8.0e-3 | 4.1e-2 | 6.9e-3 | 8.7e-3 | 6.4e-3 | 22.8 / 3.4 |
| blk.14.ffn_up | 8.8e-3 | 3.6e-2 | 9.1e-3 | 1.2e-2 | 8.4e-3 | 14.4 / 3.5 |
| blk.14.ffn_down | 1.1e-2 | 5.7e-2 | 1.3e-2 | 1.4e-2 | 9.8e-3 | 18.9 / 3.9 |
| blk.26.attn_q | 1.0e-2 | 3.7e-2 | 9.1e-3 | 1.1e-2 | 8.2e-3 | 15.7 / 3.5 |
| blk.26.ffn_up | 1.1e-2 | 4.7e-2 | 8.9e-3 | 1.2e-2 | 8.6e-3 | 19.2 / 3.4 |
| blk.26.ffn_down | 9.7e-3 | 5.5e-2 | 1.1e-2 | 1.3e-2 | 9.2e-3 | 33.1 / 3.8 |

0.6B (same layers): llama 6.9e-3 to 1.6e-2, B 2.8e-2 to 8.4e-2, B16 6.9e-3 to 1.3e-2, rotated B 9.1e-3 to 1.6e-2,
rotated B16 6.7e-3 to 1.2e-2 (`$SP/row1/p5/rotation_0.6B.txt`). The rotation flattens the activations (max/std
from 13-33 to 3-5) and cuts B's error 3-6x, but rotated B stays 1.1-1.5x above B16 (and 1.0-1.7x above llama's
own Q8_0 error). By the round's rule (build only at B16's error or better) it was not built. Rotated B16 is the
most accurate of all (below llama's Q8_0 on every tensor of 1.7B) but costs B16's two kernel rows.

### 2026-11-11 ROW1 round 4, part 4: attention

Code path (llama.cpp 4227c9b, CPU): without -fa, KQ and KQV are `GGML_OP_MUL_MAT` with an f16 src0 (the K view and
the transposed V cache); `ggml_compute_forward_mul_mat` first tries llamafile's `tinyBLAS` with the f32 activations
(no kernel for f16 x f32), converts the activations to f16, and runs `tinyBLAS<16, __m512, __m512, ggml_fp16_t,
ggml_fp16_t, float>`, which converts f16 to f32 and uses f32 FMAs, one call per head (16 heads x 28 layers). With
-fa it runs `GGML_OP_FLASH_ATTN_EXT`, the CPU flash kernel, which walks one query row at a time over the KV.
Measured (1.7B, B16 matmuls, huge pages, per-op timers):

| Setting | 32-row decode call | attention part | 512-token prefill: attention, matmul |
| --- | --- | --- | --- |
| f16 KV, no -fa | 127.8 ms | f16 mul_mat 25.8 ms | 459 ms, 802 ms |
| f32 KV (`kv_f32`), no -fa | 141.6 ms | f32 mul_mat 27.0 ms | 558 ms, 690 ms |
| f16 KV, -fa | 119.6 ms | FLASH_ATTN_EXT 17.0 + 4.8 wait | 798 + 288 wait, 724 ms |

f32 KV is no faster (the f32 sgemm path is not better than the f16 one here). Flash attention helps a decode call
with many rows (attention 26 -> 22 ms incl. waits) and hurts prefill badly (459 -> 1,086 ms), and the KV layout
(V transposed or not) is fixed per context, so llama.cpp cannot switch per batch. In prefill the non-flash path
does 1.5e10 MACs in 0.46 s = 3.3e10 MAC/s, about 12% of the 4-core f32 FMA peak; AMX-BF16 or AVX512-FP16 would have
room there, but that is a new attention kernel, not a small patch, so none was built in this round.

### 2026-11-12 ROW1 round 4, part 1b: our kernels on the 4-bit files

Built in the hook: (1) A4, exact Q4_0 semantics (`ROW1_GGML=A` on a Q4_0 file): weights repacked at load to
nibble rows that unpack with four AVX-512 ops per 128 B straight into the B tile layout in L1, Q8_0 activations from
ggml's own quantization, variant A's per-32 float step; used for M >= 2 (at M = 1 it was slower than ggml's
bandwidth-bound VNNI path: 47.6 against 41.6 ms per call). (2) `ROW1_OUT=1`: the big output matrix of a 4-bit GGUF
(the tied Q6_K `token_embd`) is dequantized at load with ggml's `to_float`, requantized per row to int8 and served
by the B16 kernel for every M; ggml's own AMX copy of it is then not written. (3) Under B/B16/B8s ggml's AMX copy
of each Q8_0 weight is no longer written either (it is never read), which saves its full size: Qwen3-1.7B B16
process RSS 3.62 GB against 3.93 GB stock with mmap on, i.e. our copy replaces ggml's.

Qwen3-1.7B, `--no-mmap` + hugetlb. One request 128 tokens (tok/s, 3 runs), rows table (ms per call), perplexity
ratio to stock (16 x 512 fixed text), facts:

| File | Setting | 1 request | R=1 | R=8 | R=16 | R=32 | ppl ratio | facts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_0 | stock | 22.7 / 21.9 / 23.2 | 49.7 | 112.9 | 158.5 | 290.3 | 1 (25.419) | 48/50 |
| Q4_0 | output B16 | 31.0 / 30.7 / 27.1 | 28.6 | 77.2 | 116.1 | 223.5 | 1.0000 | 48/50 |
| Q4_0 | A4 + output B16 | 30.9 / 31.1 / 31.5 | 26.8 | 53.6 | 82.1 | 146.2 | 0.897 (see below) | 48/50 |
| Q4_K_M | stock | 13.6 / 14.9 / 15.4 | 61.5 | 126.0 | 173.2 | 410.6 | 1 (21.969) | 48/50 |
| Q4_K_M | output B16 | 17.3 / 17.4 / 17.7 | 51.9 | 111.7 | 135.9 | 250.8 | 0.9968 | 48/50 |

No fact answer differs in right/wrong from stock in any setting. Profile of one call, Q4_0, A4 + output B16: R=1
28.5 ms (q4_0 layers 17.8 + 1.9 wait, output 5.3, from 13.5-14.3 stock), R=8 55.6 ms (layers 31.7 + 3.9, output
5.9), R=32 155.3 ms (layers 75.0 + 20.7 wait, output 11.4; A4 still uses the fixed per-thread split).

A finding: stock llama.cpp's AMX Q4_0 kernel for M > 1 (`tinygemm_kernel_amx`, the path every prompt and every
batched decode takes) loses quality. `lab/row1/nll_check.py` scores the first 3 chunks two ways: stock M=512
perplexity 28.94, stock one token per call (M=1, VNNI) 24.56, our A4 at M=512 24.63. So the 0.897 ratio is stock's
batched path being worse, not ours being better: A4 matches ggml's own M=1 arithmetic. On Q4_0, stock prefill and
batched serving through ggml's AMX buffer give worse answers than its single-token path on this CPU.

So on 4-bit files there was room for one request: 1.37x on Q4_0 (22.6 -> 31.2 tok/s, now 1.56x the Q8_0 file's
20.0) and 1.17x on Q4_K_M, almost all from the output matrix; 2.1x at 8 rows on Q4_0. Q4_K_M's layers (q4_K,
compute-bound at about 20 GB/s) would need their own kernel: super-blocks of 256 with 8 sub-blocks of 32, a 6-bit
scale and a 6-bit min per sub-block, f16 d and dmin per super-block; dot = d * sum_s sc_s (x_s . q_s) - dmin *
sum_s m_s sum(x_s), i.e. variant A's per-32 step with integer sub-block scales plus a correction from per-32
activation sums. Not built. A per-row 4-bit format of our own (B-style) would read 0.5 byte per weight but per-row
4-bit weights carry about 8x the rounding error of per-row int8 (round 3's int4 sketch), so it is not promising
without a rotation; not built.

2026-11-12, Qwen3-4B again with ggml's unused AMX copy no longer written (B16 resident: our 4.0 GB copy only),
same settings (`-fa --no-mmap`, hugetlb, context cap 32,768), B16 serving tokens/s (mean first-token time):
N=1 11.9 / 12.6 / 11.2 (0.09-0.10 s); N=8 70.5 / 70.8 / 65.8 (0.60-0.66 s); N=16 93.5 / 98.9 / 104.9 (0.85-1.24 s);
N=32 129.2 / 127.9 / 122.3 (1.55-1.99 s). Against stock -fa (above): 1.4x at N=1, 2.2x at N=8, 1.8x at N=16,
2.4x at N=32, first tokens 2.5x sooner at N=8. On 1.7B the same comparison gave 1.0x / 1.64x / 1.57x / 1.98x, so
the factor grows with model size, mostly because stock's batched Q8_0 path degrades more on the larger matrices.
The N=1 gain is new; it was not re-checked against a stock run in the same session.

### 2026-11-12 ROW1 round 5, part 1: the kernels under IronMule's product

The product's ggml engine loads libllama from `LLAMA_CPP_LIB_PATH`, so pointing it at the patched build with
`ROW1_GGML=B16` puts the kernels under `ProductService` + worker + `GgmlEngine` unchanged. Product changes needed for
more than 8 requests in one batch (defaults unchanged; engine tests and `tests/engine -m "not integration"` green):
`IRONMULE_GGML_SEQS` / `IRONMULE_GGML_SEQ_CTX` / `IRONMULE_GGML_PROMPT_BUDGET` in `ironmule/ggml_engine.py` (its
warm-up now decodes the many-sequence prompt in pieces of the batch size), and the worker's stream width and the
client's batch capacity for the ggml engine follow `IRONMULE_GGML_SEQS` (`ironmule_product/worker.py`, `backend.py`;
without that the service admitted requests in waves of 8: N=32 first tokens 6.4 s). Hook fix: the packed copies are
unmapped when ggml frees the AMX buffer (`amx.cpp.diff`); before, the gate's tuning child, which loads the model
once per setting, ran out of memory.

Driver `lab/row1/product.py` (gate, then one worker; per N one warm-up block and 3 blocks of N streamed requests at
once, 64 tokens, `serve.py`'s prompts; then the 50 facts through the service). Speculation on (product default),
32 sequences. Reference: the original unpatched `llama-server` (4227c9b) with `-fa --no-mmap`, hugetlb, `-np N`.

Gate (`ironmule.ggml_engine.gate`, run under B16, so it compares settings against B16's own default): passes on
both models, chosen setting flash attention; ratio 0.99983 (1.7B), 0.99943 (4B). Against the hook off, B16's
perplexity on the same text and chunks was 0.9956 (1.7B, round 2) and 0.9987 (4B, round 4) of stock's.

Total tokens/s (mean first-token time), 3 blocks:

| Model | Setting | N=1 | N=8 | N=16 | N=32 |
| --- | --- | --- | --- | --- | --- |
| 1.7B | llama-server -fa | 21.9 / 21.8 / 21.7 (0.05 s) | 72.3 / 60.9 / 69.4 (0.45-0.71 s) | 102.3 / 99.7 / 106.2 (0.6-1.2 s) | 107.1 / 109.2 / 112.2 (2.0-2.4 s) |
| 1.7B | IronMule + B16, 32 seqs | 23.4 / 23.6 / 23.3 (0.08 s) | 124.6 / 141.7 / 136.1 (0.29-0.42 s) | 172.8 / 184.4 / 202.8 (0.51-0.53 s) | 213.0 / 210.7 / 224.6 (1.0-1.1 s) |
| 4B | llama-server -fa (ctx cap 32,768) | 9.6 / 9.9 / 9.7 (0.11 s) | 33.0 / 34.1 / 34.0 (1.2-2.2 s) | 52.5 / 58.0 / 58.6 (1.4-2.8 s) | 56.5 / 63.3 / 60.2 (2.2-5.1 s) |
| 4B | IronMule + B16, 32 seqs x 1,024 | 10.9 / 11.0 / 11.0 (0.18-0.21 s) | 64.2 / 63.4 / 62.2 (0.75-0.89 s) | 69.2 / 74.9 / 77.4 (1.4-1.55 s) | 94.7 / 96.0 / 101.4 (2.5-2.8 s) |

1.7B: 1.08x / 1.98x / 1.80x / 1.96x of llama-server's best setting, first tokens 1.6-2.2x sooner under load (one
request 0.08 against 0.05 s). 4B: 1.13x / 1.88x / 1.31x / 1.60x; at N=16/32 the product falls behind what B16 gave
through llama-server (round 4: 99 / 128 tok/s), probably the engine's per-step Python work (sampling, joins,
speculation bookkeeping) at 4B's longer steps; not profiled. Facts through the product: 48/50 (1.7B), 49/50 (4B);
the 4B run used the Qwen3-1.7B snapshot as the registered model for its tokenizer (Qwen3's tokenizer is the same;
no 4B snapshot is on disk and the bridge's tokenizer and end-token checks passed).

### 2026-11-12 ROW1 round 5, part 4: the lossy batched Q4_0 path in llama.cpp

Cause, found by reading 4227c9b's `ggml/src/ggml-cpu/amx/mmq.cpp`: in `tinygemm_kernel_amx` (the non-K-quant
template), the branch for a full 32-row block (`M == 2 * TILE_M`) unpacks the second 16-column weight tile from the
first block: `unpack_B<TB>(Tile1, B_blk0);` where `B_blk1` is meant (the non-unpack branch right below loads
`B_blk1` correctly). Only types that need unpacking go through it (`do_unpack`: the 4-bit Q4_0 and Q4_1); Q8_0 and
the K-quants are unaffected. Effect: whenever a matmul has at least 32 activation rows (prompt processing, batched
decode of 32+ rows), every second group of 16 output columns of each 32-row block is computed with the wrong
weights. That matches round 4's numbers: perplexity 28.9 at M=512 against 24.6 one token per call on Qwen3-1.7B
Q4_0, while Q4_K_M showed no such gap (25.32 / 25.29 this round).

Current llama.cpp: the master branch's `mmq.cpp` (fetched from raw.githubusercontent.com on 2026-11-12; the GitHub
API and history pages were not reachable from this session, so the fixing commit and its date are not known) reads
`unpack_B<TB>(Tile1, B_blk1);`, i.e. it is fixed there. Master also quantizes the activations on all threads
(`parallel_for_ggml` around `from_float`) and handles batched (3-D) matmuls. Note to pass on: "llama.cpp builds
with GGML_NATIVE on AMX CPUs (Sapphire Rapids and later) up to at least commit 4227c9b (August 2025; also what
llama-cpp-python 0.3.16 vendors) compute wrong results for Q4_0/Q4_1 weights whenever a matmul has 32 or more rows
(prompt processing, large batches): `tinygemm_kernel_amx` unpacks `B_blk0` instead of `B_blk1` for the second
tile. Fixed on current master. Symptom: worse perplexity at batch > 32 than one token per call (28.9 vs 24.6 on
Qwen3-1.7B Q4_0)."

### 2026-11-12 ROW1 round 5, part 5: where the product loses to llama-server at 4B, N=16/32 (stub, no llama.cpp)

Round 5 part 1 left a gap: at N=16/32 the product with B16 made 74 / 96 tok/s on Qwen3-4B, the same kernels under
`llama-server` 99 / 128. Suspected: the engine's per-step Python work. `lab/row1/step_overhead.py` runs
`GgmlEngine.run` unchanged with llama.cpp replaced by a no-op stub (random logits over 151,936 tokens, 40-token
prompts, 64 tokens each, this session's container: same CPU family, 2.3 GHz). Python per step: 0.02 ms (N=1, no
speculation), 0.29 (N=8), 0.48 (N=16), 0.89 ms (N=32; argmax over 32 rows alone 0.74 ms), against steps of roughly
250-330 ms at 4B, N=32. So the Python loop is not the gap (under 0.5 %). Two things found instead:
- *Staggered starts.* `PROMPT_BUDGET` = 96 (GG2, tuned on SmolLM2 with 8 sequences) lets only 2 of these 40-token
  prompts (4 of the about 22-token prompts `serve.py` sends) start per step, so N=32 needs 79 (71) steps for 64 tokens
  each instead of 64, and the early steps carry few decode rows. `llama-server` takes every waiting prompt into one
  call up to its batch. Expected effect on the 4B gap at N=32: about 64/71 = 0.90 of the possible throughput, so
  about a third of the measured 0.75; round 5 part 1 did not set `IRONMULE_GGML_PROMPT_BUDGET`.
- *Speculation is off at N >= 16.* `StepPolicy(MAX_ROWS = 16)` gives a step `16 - N` draft rows, none at N = 16 or
  32, but `draft()` still searches every request's context each step (about 0.1 ms per step at N=32, harmless).
Not measured: the rest of the gap (KV layout `kv_unified`, the worker's per-token streaming). Next: the product at
4B with `IRONMULE_GGML_PROMPT_BUDGET=1024` against round 5 part 1's numbers; needs this session's llama.cpp build.

### 2026-11-12 ROW1 round 5, part 6: the prompt budget, measured (Qwen3-4B Q8_0, B16, this session's container)

This session's container: 4 vCPU Sapphire-Rapids-class Xeon at 2.3 GHz (round 5 part 1 ran at 2.1 GHz), llama.cpp
4227c9b rebuilt with the ROW1 patch, `-fa --no-mmap` and hugetlb on the server, 32 sequences x 1,024 tokens in the
product, speculation on, gate (cached, B16): flash attention, ratio 0.99943. `lab/row1/part5_p6.sh`, `serve.py`'s
prompts (about 22 tokens), 64 tokens, 3 blocks; tokens/s and mean first token:

| Setting | N=1 | N=8 | N=16 | N=32 | facts |
| --- | --- | --- | --- | --- | --- |
| llama-server -fa, B16 | 10.4 / 10.0 / 10.1 (0.09-0.11 s) | 63.7 / 64.6 / 56.9 (0.67-0.76 s) | 90.2 / 97.7 / 98.7 (0.60-1.28 s) | 135.7 / 146.3 / 134.6 (1.21-1.74 s) | - |
| product, budget 96 (GG2) | 9.6 / 9.7 / 9.6 (0.15-0.16 s) | 63.8 / 61.6 / 63.9 (0.62-0.66 s) | 93.0 / 98.4 / 97.2 (0.92-1.05 s) | 126.4 / 128.8 / 131.8 (1.86-2.02 s) | 49/50 |
| product, budget 1,024 | 10.0 / 9.8 / 10.1 (0.16 s) | 62.9 / 64.4 / 64.1 (0.68-0.71 s) | 100.6 / 104.8 / 103.7 (1.17-1.18 s) | 137.6 / 140.3 / 145.7 (2.04-2.12 s) | 49/50 |

Round 5 part 1's gap (0.75x of the server at N=16/32) did not reproduce here: with GG2's budget the product is at
0.93x-1.01x of the server, and taking every waiting prompt into one call adds 7-9 % at N=16/32 (1.08x / 1.01x of the
server) for first tokens 0.1-0.2 s later. The engine's budget now defaults to one call's size (`IRONMULE_GGML_PROMPT_BUDGET`
still sets a number). First tokens stayed 0.06 s later than the server's even at N=1: part 7.

Two setup faults found on the way, both in this image only: `friday_evidence/identity.py` rejected mlx_lm's files
because `site-packages` is a symlink to `dist-packages` here (now resolved before the check), and the worker runs
`python -I`, which does not see packages pip put in `~/.local` (jinja2, needed by the bindings).

### 2026-11-12 ROW1 round 5, part 7: first tokens, and prefix reuse in the engine

`lab/row1/ttft_probe.py`, one request (22-token prompt) at a time: the engine alone in process takes 0.14 s to its
first token, through the product 0.13 s, so the service and worker add nothing; the server's 0.09-0.10 s comes from
`cache_prompt` (its default): a slot keeps a finished request's KV and a new request computes only what follows the
longest shared prefix, and `serve.py` repeats its prompts every block. The engine now does the same
(`IRONMULE_GGML_PREFIX_REUSE`, on by default): a finished request's KV stays in its sequence (every token that went
through the model), a new request takes the free sequence with the longest shared prefix, positions after it are
removed, and at least the prompt's last token is computed; a cache that refuses a partial removal falls back to a full
prompt. `lab/row1/prefix_check.py`, 8 chat prompts with a shared system prompt (93-94 tokens), one at a time, twice,
48 tokens: first token **0.359 s without reuse, 0.143 s with it** (0.130 s in the second round), 1,296 of 2,235 prompt
tokens reused, and **24 of 24 answers token-identical** with reuse on and off. Tests: three stub tests and one on the
real GGUF in `tests/engine/test_ggml_engine.py`.

### 2026-11-12 ROW1 round 5, part 8: the new defaults end to end against llama-server (same kernels)

`lab/row1/part5_p8.sh`, same machine, model, kernels and settings as part 6; the product now with prefix reuse and the
one-call budget (both defaults). Tokens/s per block and mean first token; the server's plain row is part 6's (same
session). "System" adds one shared system prompt of about 90 tokens to every request, on both sides.

| Workload | Setting | N=1 | N=8 | N=16 | N=32 | facts |
| --- | --- | --- | --- | --- | --- | --- |
| plain | llama-server -fa, B16 | 10.2 (0.10 s) | 61.7 (0.72 s) | 95.5 (0.93 s) | 138.9 (1.51 s) | - |
| plain | product | 10.0 / 10.2 / 10.4 (0.11 s) | 66.8 / 64.8 / 64.2 (0.22-0.25 s) | 116.9 / 117.1 / 111.5 (0.24-0.34 s) | 156.2 / 159.0 / 160.3 (0.31-0.56 s) | 49/50 |
| system | llama-server -fa, B16 | 9.1 / 9.5 / 9.7 (0.11-0.12 s) | 55.1 / 54.8 / 54.7 (0.29-0.37 s) | 82.0 / 80.0 / 82.5 (0.38-0.45 s) | 111.4 / 111.2 / 105.8 (0.53-0.66 s) | - |
| system | product | 9.8 / 10.0 / 10.2 (0.11-0.12 s) | 58.6 / 57.9 / 56.1 (0.24-0.27 s) | 83.5 / 84.5 / 80.9 (0.26-0.36 s) | 113.3 / 114.2 / 112.4 (0.41-0.49 s) | 50/50 |

Plain: **1.00x / 1.06x / 1.21x / 1.14x** the server's tokens/s, first tokens 3.1x / 3.3x / 3.3x sooner under load
(equal alone). System prompt: 1.06x / 1.05x / 1.02x / 1.03x, first tokens 1.3x-1.4x sooner. Before today the
product trailed the same kernels under the server at N=32 (0.93x, part 6). The engine picks the free sequence whose
kept KV matches best; the server's first tokens under load suggest its slot choice reuses less (not examined).
Answers: facts 49-50/50 as before. Next: the sequence count is the largest lever left (N=32 gives 2.4x N=8) and is
still set by hand (`IRONMULE_GGML_SEQS`, default 8); the engine should measure and pick it within the machine's memory.

### 2026-11-13 SEQ1: the engine chooses its sequence count itself

Owner, 2026-11-13: "let the engine choose the sequence count itself, like an agent". Built (`choose_sequences`,
`measure_widths`, `decide_width`, `fitting_widths`, `memory_bytes` in `ironmule/ggml_engine.py`; `ironmule serve
--engine ggml` runs it after the gate unless `IRONMULE_GGML_SEQS` is set; `/health` shows it; AGENT.md describes it).
Rule, fixed before the product run: of 8, 16, 32, 64, the widths whose KV cache at the promised request length fits
beside the model and a reserve (a tenth of memory, at least 1.5 GiB); measured one context at a time on one loaded
model; doubled while a doubling buys at least 10 %; remembered per GGUF, settings, length, engine and machine.

Found on the way: this container's cgroup v1 limit is 14.3 GB while `/proc/meminfo` says 16.9 GB, and the first try
was killed for memory (it also held the 8-sequence context open while it built the 32 one). `memory_bytes` now reads
the cgroup's limit and counts its reclaimable file cache as free (the GGUF just read sits there as 4.3 GB of active
cache); each measured context is freed before the next.

The choice on this machine (Qwen3-4B Q8_0, B16, flash attention; KV cell 147,456 bytes):

| Request length | Widths that fit | Measured tokens/s at full load | Chosen | Time |
| --- | --- | --- | --- | --- |
| 2,048 (default) | 8, 16 | 71.4 / 123.9 | 16 | 57 s |
| 1,024 | 8, 16, 32 | 72.5 / 114.9 / 172.9 | 32 | 92 s |

Through the product (`lab/row1/seq1_p9.sh`, `serve.py`'s prompts, 64 tokens, 3 blocks, request length 2,048),
tokens/s and mean first token:

| Width | N=1 | N=8 | N=16 | N=32 | facts |
| --- | --- | --- | --- | --- | --- |
| 8 (the old default) | 10.3 / 11.0 / 10.6 (0.10-0.11 s) | 70.6 / 69.0 / 72.0 (0.20-0.28 s) | 65.6 / 65.6 / 67.0 (4.5 s) | 64.4 / 63.6 / 65.7 (12.3-12.6 s) | 49/50 |
| 16 (chosen by the engine) | 10.5 / 11.3 / 10.2 (0.09-0.10 s) | 70.5 / 71.1 / 71.0 (0.11-0.12 s) | 113.7 / 114.7 / 110.7 (0.31-0.33 s) | 115.0 / 115.2 / 108.5 (5.2-5.6 s) | 49/50 |

**1.72x at 16 requests and 1.76x at 32**, first tokens 14x sooner at 16, the same alone and at 8. Part 8's 1.14x over
`llama-server` at N=32 used 32 sequences of 1,024 tokens, set by hand; at the default length the engine now picks 16
by itself, since 32 sequences of 2,048 tokens do not fit this container. Next: let a request's length decide its
sequence's room (llama.cpp's unified KV cache shares one pool), so the engine need not trade width for length.

### 2026-11-13 KV1: where a step's time goes at longer contexts, and two ways to more width that do not work here

Same container as SEQ1 (4 vCPU Sapphire-Rapids-class Xeon, cgroup limit 14.3 GB), Qwen3-4B Q8_0, llama.cpp 4227c9b
with the ROW1 patch (B16 on), `lab/kv1/`. Question: SEQ1 is limited by KV memory at the default request length of
2,048 (16 sequences fit, 32 do not); can the width grow without changing the model?

- *8-bit KV cache (llama.cpp's `-ctk q8_0 -ctv q8_0`, engine option `kv_q8`).* Half the bytes per cell (78,336 against
  147,456), so 32 sequences fit: 148.6 tok/s at 32 against 96.7 at 16 (f16) at full load. **It fails the quality gate**:
  perplexity ratio to llama.cpp's default 1.0026, 95 % interval [0.9990, 1.0082], above the owner's bound of 1.005
  (16 chunks). It does not serve; the option stays in the engine for models where it passes.
- *One shared KV pool (`kv_unified`), 32 sequences in the cells of 16.* On the CPU every sequence's attention then runs
  over every used cell of the pool: a step at a 64-token context 0.292 s (16 split sequences: 0.143 s), at 512 tokens
  1.388 s (0.429 s). Rejected on this CPU.
- *The finding on the way:* at 16 sequences a full step took 0.143 s at a 64-token context and 0.429 s at 512 tokens,
  and 0.845 s at 1,024 (llama.cpp's flash attention). At chat-like contexts the step is dominated by attention, not by
  the weights; the setting the gate's speed test picks (flash attention, measured at 64 tokens) is the slower one at
  long contexts: without flash attention 0.417 s at 16 x 1,024 against 0.845 s, but 0.213 s against 0.148 s at
  16 x 64. Two follow-ups: FA1 (a faster attention kernel) and AG10 (the agent chooses the attention by the traffic).

### 2026-11-13 FA1: a flash-attention kernel for f16 KV on AVX-512 (llama.cpp patch)

llama.cpp's CPU flash attention walks the keys one at a time per query head: an f16 dot product, an `expf` and an f16
multiply-add of V per key, with V*softmax accumulated in f16, and every KV head read again for each query head that
shares it. FA1 (`native/ggml_patches/fa1/fa1_kern.h`, a 5-line hook in `ggml-cpu/ops.cpp`; `FA1=0` turns it off) does
the same attention with the query heads of a KV head together, keys in blocks of 32 (one running-max update and
rescale per block, exponentials vectorized with ggml's own `ggml_v_expf`), and f32 accumulation. Taken only for f32 Q,
f16 K/V, head sizes 64-256, no ALiBi, no sinks, a mask shared by all heads.

Correctness (`fa1_check.py`-style, four sequences of 700/300/50/5 tokens and a decode step, 16 logit rows): against
llama.cpp without flash attention as the reference, llama.cpp's flash attention differs by up to 0.491 (mean 0.0188)
in a logit, FA1 by up to 0.205 (mean 0.0091); every argmax the same. Gate (`lab/fa1/gate.py`, the numeric gate's 16
chunks through the multi-position decode): FA1's perplexity ratio to llama.cpp's default **1.00001 [0.99993, 1.00009]**
(llama.cpp's flash attention 0.99943). Decode step at full load (median of 3 x 8 steps, `lab/kv1/attn.py`):

| Sequences x context | llama.cpp flash attention | FA1 | llama.cpp without flash attention |
| --- | --- | --- | --- |
| 1 x 64 | 0.099 s | 0.093 s | 0.116 s |
| 1 x 1,024 | 0.139 s | 0.122 s | 0.114 s |
| 16 x 64 | 0.148 s | 0.157 s | 0.213 s |
| 16 x 256 | 0.229 s | 0.208 s | 0.259 s |
| 16 x 1,024 | 0.845 s | **0.481 s** (1.76x) | 0.417 s |

At 16 x 1,024 FA1's attention part still moved only about 7.5 GB/s of KV: compute-bound per key (one horizontal sum
per key and head). **FA1 v2** converts a block's K rows to f32 once and scores 16 keys per head in 16 accumulators,
summed across lanes together (`fa1_hsum16`, checked against scalar sums); logits and gate ratio unchanged (1.00001
[0.99993, 1.00009]). Steps, same probe:

| Sequences x context | llama.cpp flash attention | FA1 v2 | llama.cpp without flash attention |
| --- | --- | --- | --- |
| 1 x 64 | 0.099 s | 0.097 s | 0.116 s |
| 1 x 1,024 | 0.139 s | **0.104 s** | 0.114 s |
| 16 x 64 | 0.148 s | **0.134 s** | 0.213 s |
| 16 x 256 | 0.229 s | **0.154 s** | 0.259 s |
| 16 x 1,024 | 0.845 s | **0.314 s** (2.69x) | 0.417 s |

FA1 v2 is now the fastest of the three at every measured size, so the choice of attention that KV1 left to the agent
is settled on this CPU in FA1's favour (the agent keeps the choice for machines where it is not).

### 2026-11-13 FA1 end to end: IronMule against stock llama-server with a long system prompt

`lab/fa1/e2e.sh` (stock servers) and `lab/row1/product.py` (IronMule), same container, Qwen3-4B Q8_0, every request
with the same 479-token system prompt (`lab/fa1/system.txt`, a library's house rules) and a short story request, 64
tokens, one warm-up and 3 blocks of N streamed requests. Stock = the same llama.cpp build (4227c9b) with ROW1 and FA1
off (`ROW1_GGML=0 FA1=0`), `llama-server -np N -c N*2048 -t 4`, with and without `-fa`. IronMule = the product
(service, worker, ggml engine with B16 and FA1 v2, flash attention as its gate chose, 16 sequences as SEQ1 chose, prefix
reuse, speculation). Tokens/s per block (mean first token):

| N | llama-server -fa | llama-server | IronMule (FA1 v1) | IronMule (FA1 v2) |
| --- | --- | --- | --- | --- |
| 1 | 6.5 / 7.4 / 7.1 (0.13-0.15 s) | 7.6 / 7.9 / 7.6 (0.13 s) | 9.7 / 9.1 / 9.3 (0.11 s) | 8.7 / 9.0 / 9.8 (0.11-0.13 s) |
| 8 | 22.9 / 22.8 / 12.1* (0.38-0.67 s) | 28.1 / 26.7 / 27.1 (0.43-0.71 s) | 41.6 / 41.8 / 44.1 (0.37-0.49 s) | 48.4 / 47.4 / 47.5 (0.27-0.28 s) |
| 16 | 31.0 / 32.7 / 17.9* (0.74-0.83 s) | 41.2 / 41.4 / 40.2 (0.67-0.73 s) | 54.3 / 56.7 / 56.7 (0.55-0.78 s) | 66.6 / 67.5 / 68.4 (0.44-0.47 s) |

*Third block disturbed by a test run of this session on the same CPU; the other two stand.

Against the better stock server (without `-fa` at this context): **1.19x / 1.75x / 1.65x** tokens per second with
FA1 v2, first tokens 1.1x / 1.6-2.6x / 1.5x sooner. Against `llama-server -fa`: 1.31x / 2.09x / 2.12x.

Answers. With the library system prompt the model often declines general questions ("ask the staff at the desk"):
facts 36/50 through IronMule, 38/50 through stock `llama-server` (`lab/fa1/facts_server.py`), the misses being such
refusals on both. Without a system prompt: 49/50 on both.

### 2026-11-13 FA1 on other families (Gemma 3, Llama 3.2, Mistral), this container

`lab/fa1/families.py`: logits of four sequences (700/300/50/5 tokens) and a decode step against llama.cpp without
flash attention; perplexity on the numeric gate's text tokenized by the GGUF itself (16 chunks); full-load decode
steps at 8 sequences. ROW1 off (these are not Q8_0-only kernels' models; B16 serves Q8_0 weights only).

| GGUF | gate ratio of FA1 to llama.cpp's default | logit error vs no flash: FA1 / llama.cpp flash (max, mean) | 8 x 64: no flash / llama.cpp flash / FA1 | 8 x 1,024: no flash / llama.cpp flash / FA1 |
| --- | --- | --- | --- | --- |
| Gemma 3 1B it Q8_0 (head 256, sliding window) | 1.0008 [0.9989, 1.0026] | 1.57, 0.113 / 1.88, 0.138 | 0.060 / 0.057 / **0.048 s** | 0.068 / 0.069 / **0.062 s** |
| Llama 3.2 1B Instruct Q8_0 (head 64) | 1.00001 [0.99998, 1.00005] | 0.026, 0.002 / 0.114, 0.010 | 0.046 / **0.038** / 0.041 s | 0.073 / 0.099 / **0.062 s** |
| Mistral 7B Instruct v0.3 Q4_K_M | 0.9989 [0.9955, 1.0017] | 0.79, 0.060 / 1.43, 0.064 | 0.414 / 0.419 / **0.360 s** | 0.519 / 0.751 / **0.486 s** |

Every argmax agreed. FA1 passes the gate's bound (1.005) on all three and is closer to the non-flash reference than
llama.cpp's flash attention on each. Note on the owner's stricter reading for IronMule's own kernels (2026-11-10:
perplexity not above llama.cpp's default, ratio at most 1.000): FA1's point ratio is 1.00001 on Qwen3-4B and Llama 3.2
and 1.0008 on Gemma 3 1B, inside noise but above 1.000; under the 2026-11-11 reading for llama.cpp's own options (flash
attention is one; within 1.005) it passes. The product's gate applies the latter. **Owner, 2026-11-13: "FA1 ist in
Ordnung"** -- FA1 counts as the implementation of llama.cpp's flash-attention option and is held to its bound (1.005).

### 2026-11-13 AG10 S: the ggml engine's agent in simulation, traffic that changes regime

`training/ag10_sim.py`, 3 seeds x 3 phases x 60 windows of 32 arrivals (an arrival every 0.25 s on average, the engine
busy): short chats (prompts 20-120 tokens), long-context requests (1,200-1,700), short again. True step costs from
KV1's measurement on this CPU (16 and 8 sequences, flash attention or not); the agent's start values off by up to
15 %; 3 % noise on every observed step. Tokens/s of the agent's choice against the fixed incumbent (SEQ1's choice,
16 sequences with flash attention) and against the best fixed configuration in hindsight:

| Phase | agent / incumbent | agent / best fixed (which) |
| --- | --- | --- |
| short | 1.00 / 1.00 / 1.00 | 1.00 (w16-fa) |
| long | 1.196 / 1.200 / 1.197 | 0.985 / 0.988 / 0.985 (w16, no flash) |
| short again | 0.979 / 0.961 / 0.972 | same (w16-fa) |

Every seed switched to llama.cpp's matmul attention a few windows into the long phase and back in the third. Run 1
(before the fix) did not come back: the served configuration's least-squares fit, seeing only full steps at long
contexts, could not tell rows from attended tokens apart and drifted where it had no data, and the trial was judged on
traffic from before the switch (0.86 of the best in the third phase). Fixed: the startup measurement's points are folded
into every model at each idle call, and a trial is judged only on the traffic since its switch. On this CPU with FA1 v2
the choice is moot (FA1 is fastest at every size, FA1 above); the agent keeps it for machines where it is not.

### 2026-11-13 AG10 live: `ironmule serve --agent on --gguf` on this container, and two defects it showed

`ironmule serve --state-dir ... --model Qwen/Qwen3-1.7B --gguf Qwen3-4B-Q8_0.gguf --agent on` (B16 and FA1 v2 in the
library), driven over HTTP by waves of 12 chat requests (48 tokens, every second one with the 479-token system
prompt), 10 s idle between rounds. Startup: gate passed with flash attention (FA1, ratio 1.00001), SEQ1 chose 16
sequences, AG10 got four configurations (8/16 sequences x flash attention on/off).

First run, AG10 version 1: at its first idle spell it switched to 8 sequences with flash attention, and the next waves
took 17-33 s instead of 9 s. Two causes, both fixed in version 2: (1) only the served configuration learned what a
prompt costs (3.3 s per 1,000 tokens here), the others had no prefill price and dreamed it free; the width measurement
now times the prefill (`prefill_per_1k`) and it is an anchor; the traffic memory now keeps the prompt tokens actually
computed after prefix reuse. (2) A configuration fitted on live steps was compared with ones known only from the
startup measurement, and the live machine was slower (factor 1.12-1.57 here, falling as the live model filled); a
configuration is now priced by its start model times a live factor until it has 200 live steps. Regression tests in
`tests/agent/test_ggml_agent.py`.

Version 2, three rounds of 5 waves: 183 requests, none failed; every idle decision "stay" (16 sequences with FA1, which
is the fastest configuration at these contexts per FA1 v2's table); waves 7.3-11.4 s (35-54 tok/s, the first wave of a
fresh server 22 s with its cold prefix cache). `/health` shows the agent under `ggml.agent`. A switch under real traffic
whose regime changes is still to be shown on hardware (simulated in AG10 S).

### 2026-11-13 SP1: one KV pool with shared prefixes on the CPU (FA1u), this container

Owner, 2026-11-13: clearly beat llama.cpp, Ollama, LM Studio, vLLM and SGLang. llama.cpp (and so Ollama and LM Studio,
which run it) gives every parallel slot its own cells and reuses a slot's own last prompt only; with a system prompt
every request holds and reads its own copy. vLLM and SGLang share prefix pages (paged attention, RadixAttention) on
GPUs. SP1 does that on llama.cpp's CPU path:

- *FA1u* (`native/ggml_patches/fa1/fa1_kern.h`): several query tokens of one stream together (a unified cache, or a
  prompt), each key block's K and V converted once for all of them, scoring 16 keys at a time where most are visible and
  key by key where few are, the visible keys only into V. A block that 16 sequences see is read once per step.
- *SharedPool* (`ironmule/ggml_engine.py`): llama.cpp's unified cache; a request takes the longest prefix any running or
  finished sequence holds via `llama_memory_seq_cp` (cells gain a sequence id, nothing is copied), reserves only its
  prompt and answer limit, cells are counted by reference, finished sequences stay as a cache and are evicted least
  recently used; a prompt that shares 64+ more tokens with one starting in the same step waits one step to share it.

Correctness (`share_check.py`, 16 sequences = 400 shared + 20 own tokens and a step): logits against split sequences
without flash attention max 0.057 apart (FA1 on split sequences: 0.056), every argmax the same.

Decode step at full load (`lab/fa1/share_speed.py`, Qwen3-4B Q8_0, 480-token shared prefix + 80 own tokens):

| Sequences | split, FA1 | shared pool, FA1u | | setup (prefill) split / shared |
| --- | --- | --- | --- | --- |
| 16 | 0.218 s (73.4 tok/s) | 0.158 s (101.0 tok/s) | 1.38x | 33.5 s / 7.9 s |
| 32 | 0.364 s (88.0 tok/s) | 0.271 s (118.0 tok/s) | 1.34x | 64.8 s / 13.3 s |

Through the engine's run loop (`lab/fa1/share_run.py`, 16 chat requests with the 479-token library system prompt, 48
tokens, speculation on, then a second wave of 16 new questions):

| | split (prefix reuse per sequence) | shared pool |
| --- | --- | --- |
| cold burst | 10.1 tok/s, first token 17.5 s | **51.8 tok/s, first token 2.7 s** (5.1x) |
| second wave | 43.1 tok/s, first token 1.39 s | **66.3 tok/s, first token 1.11 s** (1.54x) |
| pool cells used afterwards | 16 x ~560 per sequence | 1,789 for all |

30 of 32 answers token-identical with the split run (the two others differ by batching order). The bridge serves the
pool when FA1u is in the library (`ironmule_fa1_version`), the gate's own check of the unified setting passes, and the
layers are on the CPU; it runs twice SEQ1's width at once in the same memory.

### 2026-11-13 SP4: collective speculation (code, not measured yet)

`ironmule/speculation.py` `CollectiveIndex`: every 2-4-gram of recent answers (all users) maps to the tokens that
followed; a request without a long own match drafts from it in its own acceptance bucket (100 + n), so the step policy
learns whether it pays. Kept tokens are always the model's own next tokens. On by default in the ggml engine
(`IRONMULE_GGML_COLLECTIVE=0` turns it off).


### 2026-11-13 CMP1: IronMule against llama.cpp, Ollama and LM Studio on this CPU, same GGUF

Owner, 2026-11-13: clearly beat llama.cpp, Ollama, LM Studio, vLLM and SGLang (MLX left out for now). This container
(4 vCPU Sapphire-Rapids-class Xeon, 14.3 GB cgroup limit), Qwen3-4B Q8_0 (the same GGUF file for every engine),
`lab/cmp/bench.py` through each engine's OpenAI-compatible chat API, every answer re-tokenized with Qwen3's tokenizer,
one engine at a time, one server configuration for all N (as a deployment would run it). Setups (`lab/cmp/run_all.sh`):
IronMule `ironmule serve --agent on --gguf` (FA1/FA1u + ROW1 B16 in the library, SEQ1 width 16, shared pool of 32
running requests, AG10, SP4); llama.cpp 4227c9b stock (`ROW1_GGML=0 FA1=0`) `llama-server -np 32 -c 32768 --jinja`,
with and without `-fa`; Ollama 0.40.16 with its own llama.cpp, `OLLAMA_NUM_PARALLEL=32` (its runner took about 12 GB
and was killed for memory twice; a second run with 16 slots was killed once at N=32), `OLLAMA_CONTEXT_LENGTH=1024`;
LM Studio llmster 0.0.27, runtime llama.cpp avx2 2.66.0 (its Linux CPU runtime has no AVX-512 build), `--parallel 32
--context-length 32768 --gpu off`; LM Studio chose 1 thread on this container by itself, so it was run again with
`llm.load.llama.cpuThreadPoolSize = 4`, and only partly (it was too slow for the whole set: burst with the system
prompt 4.8 / 8.4 / 7.2 tok/s at N = 1 / 8 / 16 with first tokens 1.5 / 11.9 / 33.2 s, from its log; the rest below).
Results in `lab/cmp/results/`.

Burst with the 479-token system prompt (`burst-sys`), 64 tokens, median of 3 blocks: tokens/s (mean first token)

| Engine | N=1 | N=8 | N=16 | N=32 |
| --- | --- | --- | --- | --- |
| ironmule | 10.7 (0.19 s) | 50.4 (0.71 s) | 71.3 (1.19 s) | 87.5 (2.30 s) |
| llama-server | 7.3 (0.80 s), IronMule 1.47x | 20.1 (3.22 s), IronMule 2.51x | 28.1 (5.70 s), IronMule 2.54x | 28.9 (11.31 s), IronMule 3.03x |
| llama-server-fa | 6.2 (0.90 s), IronMule 1.72x | 16.9 (3.99 s), IronMule 2.99x | 19.8 (7.40 s), IronMule 3.61x | 21.6 (14.72 s), IronMule 4.04x |
| ollama | 7.3 (0.87 s), IronMule 1.46x | 18.9 (3.86 s), IronMule 2.67x | 7.6 (7.05 s), IronMule 9.33x | 7.8 (14.45 s), IronMule 11.23x |
| ollama-16 | 6.8 (0.87 s), IronMule 1.57x | 17.7 (4.32 s), IronMule 2.85x | 22.7 (6.58 s), IronMule 3.14x | 21.8 (24.50 s), IronMule 4.01x |
| lmstudio | - | - | - | - |

Burst without a system prompt (`burst`): tokens/s (mean first token)

| Engine | N=1 | N=8 | N=16 | N=32 |
| --- | --- | --- | --- | --- |
| ironmule | 10.7 (0.15 s) | 58.7 (0.53 s) | 84.9 (0.92 s) | 113.2 (1.58 s) |
| llama-server | 7.6 (0.83 s), IronMule 1.42x | 8.9 (5.92 s), IronMule 6.60x | 14.1 (8.38 s), IronMule 6.01x | 54.4 (8.20 s), IronMule 2.08x |
| llama-server-fa | 7.3 (0.78 s), IronMule 1.48x | 8.2 (5.61 s), IronMule 7.13x | 12.7 (8.97 s), IronMule 6.68x | 60.3 (7.66 s), IronMule 1.88x |
| ollama | 8.8 (0.67 s), IronMule 1.22x | 10.9 (4.31 s), IronMule 5.39x | 17.9 (6.46 s), IronMule 4.74x | 61.1 (7.89 s), IronMule 1.85x |
| ollama-16 | 8.3 (0.66 s), IronMule 1.29x | 17.0 (3.35 s), IronMule 3.45x | 60.2 (4.06 s), IronMule 1.41x | 61.3 (11.84 s), IronMule 1.85x |
| lmstudio | 5.2 (1.49 s), IronMule 2.05x | 13.3 (9.28 s), IronMule 4.42x | - | - |

One request alone (256 tokens), open-loop Poisson arrivals at 0.5/s for 90 s (system prompt, 64 tokens), the 50 facts:

| Engine | single: decode tok/s, first token | Poisson: tok/s, first token p50 / p90, end to end p90 | facts |
| --- | --- | --- | --- |
| ironmule | 10.1, 0.13 s | 18.8, 0.33 / 0.38 s, 8.6 s | 49/50 |
| llama-server | 8.0, 0.83 s | 7.0, 113.02 / 140.17 s, 202.2 s | 49/50 |
| llama-server-fa | 8.6, 0.71 s | 6.4, 124.23 / 150.58 s, 227.7 s | 49/50 |
| ollama | - | 7.3, 84.16 / 91.78 s, 189.9 s | - |
| ollama-16 | 8.6, 0.70 s | 11.4, 47.06 / 57.21 s, 90.8 s | 49/50 |
| lmstudio | 6.1, 1.35 s | - | 49/50 |

Reading: with many users IronMule serves 2.5-4x the tokens per second of `llama-server` and 2.7-4x Ollama's with a
shared system prompt, first tokens 4-6x sooner; at 0.5 requests/s every llama.cpp-based server fell behind its queue
(first token p50 47-124 s) while IronMule answered in 0.33 s (p90 0.38 s); alone it decodes 1.17-1.66x faster with a
first token 5-10x sooner. Answers: 49/50 on every engine. Two cautions. (1) llama.cpp's servers with 32 slots pay for
all slots in every step (`llama-server`'s log: 0.44-0.52 s a step with 8 requests running, without a system prompt), which
makes their N=8/16 rows low; sized to the load (`-np N`, FA1 end-to-end entry above) `llama-server` made 27.3 / 40.9
tok/s at N=8/16 with the system prompt, still 0.54x / 0.57x of IronMule here. (2) One machine, one run per engine.
vLLM: no CPU wheel on PyPI, triton-cpu behind a blocked host, the source build stopped for disk and memory at 194 of 416
steps; vLLM and SGLang are measured on GPUs instead (MG2 harness, Kaggle T4, once the weekly quota is back).

### 2026-11-13 CMP1, multi-turn chats: IronMule against llama-server

Same setups as CMP1 (`bench.py --workloads multiturn`). Each of N users holds a 3-turn conversation: every turn sends the
479-token system prompt, the earlier turns and a new question (64-token answers); a user's next turn starts when its
answer is in, users run at once. Total tokens/s and mean first token per turn:

| Users | IronMule | llama-server | first token, turns 1 / 2 / 3: IronMule | llama-server |
| --- | --- | --- | --- | --- |
| 8 | 38.6 tok/s | 8.7 tok/s (**4.4x**) | 2.67 / 0.79 / 0.71 s | 40.07 / 3.24 / 3.64 s |
| 16 | 47.8 tok/s | 13.0 tok/s (**3.7x**) | 0.72 / 3.06 / 6.53 s | 43.09 / 4.77 / 6.91 s |

No failed request on either. Open: at 16 users IronMule's later turns wait about as long for a first token as
llama-server's (a returning turn's own new tokens queue behind running steps while 32 may run); a turn that continues
its own kept sequence could be admitted ahead of fresh conversations.

### 2026-11-13 RL-MATH: a roofline of this CPU, and FA1x (attention on the AMX matrix unit)

Owner, 2026-11-13: "approach it mathematically, maybe there is something left". Measured: streaming read 47.4 GB/s with
4 threads (`lab/row1/bw.c`, huge pages; 11.6 / 22.6 GB/s with 1 / 2). Qwen3-4B Q8_0 reads 4.28 GB of weights per decode
step (the output matrix is the tied embedding). AMX int8 peak about 1,024 MACs/cycle/core x 2.3 GHz x 4 = 9.4e12 MAC/s;
AMX bf16 half of that; AVX-512 FP32 about 2.9e11 FLOP/s.

| Quantity | Model | Measured | Share of the bound |
| --- | --- | --- | --- |
| one request: step floor = weights / bandwidth | 4.28 GB / 47.4 GB/s = 90 ms (11.0 tok/s) | 99 ms (10.1 tok/s) | 92 % |
| per extra row of a step (B16: two int8 passes) | 2 x 4.0e9 MAC / 9.4e12 = 0.85 ms | 2.4 ms (SEQ1: 8 -> 16 rows) | 35 % of AMX peak |
| attention per row at a 560-token chat context, 32 rows | 165 M MAC in FP32 on the vector units | about 3 ms | about a third of FP32 peak |

So: (1) one user alone is at 92 % of what the memory can deliver; only more tokens per weight read (speculation) can
add there. (2) The row term is at a third of AMX peak (B16 kernel efficiency, ROW1's ground). (3) The attention of a
busy chat step runs on the vector units while the matrix unit, ten times faster in bf16, idles.

**FA1x** (`native/ggml_patches/fa1/fa1_kern.h`, on by default with FA1/FA1u, `FA1X=0` turns it off) moves (3) to AMX:
- *Accuracy by an error-compensated split:* bf16 alone (8-bit mantissa) put prefill logits up to 2.7 off. Each operand
  x = hi + lo with hi = bf16(x), lo = bf16(x - hi) (exact for f16 K and V, about 16 bits for f32 Q and P), and every
  product as hi*hi + hi*lo + lo*hi (lo*lo, about 2^-16, dropped): the Ozaki-style split, three AMX passes, fp32
  accumulation. Logits then within 0.06 (shared-pool decode) and 0.26-0.28 (prefill) of the non-flash reference, as
  close as FA1u (0.06 / 0.21); every argmax the same.
- *Layout by orientation:* v1 computed S = Q K^T and spent ten times the AMX work re-laying K into tiles each block (it
  was slower than FA1u). v2 computes S^T = K Q^T: K stays in its row layout as the A tile, Q^T is laid out once per
  unit, the online softmax runs down the columns of S^T 16 rows per vector, P is gathered to rows, O += P V with V rows
  interleaved in pairs by one permute.
- *Density routing:* a block's AMX cost is about fixed, the vector path's grows with the visible (row, key) pairs; in a
  unified pool the other sequences' cells make most blocks sparse (each key seen by one sequence's rk2 rows). A block
  with at least `FA1X_DENSE` = 480 visible pairs goes to AMX (the shared prefix), the rest to FA1u's per-pair path.
  480 / 1,500 / 3,000 measured within noise; 480 kept.

Decode step, Qwen3-4B Q8_0, shared pool, 480-token shared prefix + 80 own tokens (`share_speed.py`), and the setup
(prefill of the prefix and the own tokens):

| Sequences | FA1u | FA1x | setup FA1u / FA1x |
| --- | --- | --- | --- |
| 16 | 0.163 s | 0.160-0.175 s (same within noise) | 7.5 s / 5.6-5.9 s |
| 32 | 0.258 s (124 tok/s) | **0.221 s (144.5 tok/s)**, 1.17x | 12.7 s / 10.2-10.6 s (1.2x) |

Gate: Qwen3-4B 1.00002 [0.99994, 1.00010]; Llama 3.2 1B 1.00011 [0.99931, 1.00101]; Gemma 3 1B 1.0024 [1.0004, 1.0044]
(passes 1.005, but less margin than FA1's 1.0008; Gemma 3 1B is the most sensitive of the three: llama.cpp's own flash
attention moves its logits by up to 3.1, FA1x by 3.8). The product gates every GGUF at its start, so a model where FA1x
fails falls back.

Through the product (`run_all.sh`, `burst-sys`, same machine and setup as CMP1): N=8 / 16 / 32 **52.7 / 82.4 / 113.3
tok/s**, first token 0.59 / 0.90 / 1.88 s, against CMP1's 50.4 / 71.3 / 87.5 tok/s and 0.71 / 1.19 / 2.30 s: 1.05x /
1.16x / 1.29x. Against CMP1's `llama-server` at N=32: 3.9x the tokens per second.

Next by the same arithmetic: (2) the row term (B16 at 35 % of AMX peak: two int8 passes per row; an exact
error-compensated int8 split like the one above costs the same two passes, so the gain must come from the kernel's
efficiency, ROW1); (1) for one user, speculation: rows cost 2.4 ms against a 99 ms step, so verifying k drafts costs
about 2.4 % each, and with per-token acceptance a the expected tokens per step are (1 - a^(k+1)) / (1 - a): a draft source
with a = 0.6 at k = 7 would give 2.4 tokens for 1.17 steps, 2.1x; prompt lookup's a on free text is far lower, which is
why tree drafts (several candidates per position, cheap as shared-pool sequences) are the next mathematical lever.

### 2026-11-14 DM1: a draft model for one or two requests, stopped by an optimal rule (engine numbers; product run pending)

RL-MATH put one request at 92 % of the memory bound and a verification row at 2-3 % of a step: one user can only gain
by more tokens per read of the weights. Target Qwen3-4B Q8_0, draft Qwen3-0.6B Q8_0 (same tokenizer), greedy, 8 prompts
(story, explanation, code, list, JSON, summary, instructions), 128 tokens, B16 + FA1 in the library.

*Probe* (`lab/dm1/probe.py`, raw decode calls, host at 2.3 GHz): plain 12.9-13.2 tok/s. Fixed draft length k = 3 / 5 / 7:
20.6 / 19.5 / 17.6 tok/s (1.56x / 1.48x / 1.33x); a draft call 15-17 ms, a verify step 82-89 ms. The optimal myopic
stopping rule (draft on while q x mean chance / (call + row) beats the step's rate so far; chance from the draft's
top-1 probability through a calibration learned online): **21.9-22.0 tok/s, 1.71x**, 2.8 tokens per step, acceptance
0.66. A first form of the rule that priced the already computed draft instead of the next one made 1.49-1.56x.
Learned calibration (acceptance by confidence decile): 0.03, 0.14, 0.28, 0.30, 0.40, 0.45, 0.53, 0.74, 0.77, 0.97.
8 of 8 answers token-identical to plain decoding in every run.

*In the engine* (`ironmule/draft_model.py`, `GgmlEngine(draft_gguf=...)`, `lab/dm1/engine_run.py`, shared pool,
collective speculation off for the comparison), tokens/s plain / with the draft model:

| Requests at once | plain | draft model | |
| --- | --- | --- | --- |
| 1 | 13.67 | **22.16** | 1.62x |
| 2 | 23.78 | **32.37** | 1.36x |
| 4 | 44.35 | 42.96 | 0.97x (it drafts only while at most 2 run) |
| 8 | 79.06 | 76.57 | 0.97x |

32 of 32 answers token-identical. With four draft slots and no limit on the load, 4 and 8 requests lost (42 and 60-65
tok/s): steps with drafts made 33-45 tok/s at 3-7 running requests where plain steps make 36-70, although the cost
model predicted about +25 % at 4. Not explained yet (draft calls of 2-3 rows measured 27-32 ms there against 16.5 ms
for one row). So the draft model rests above `IRONMULE_GGML_DRAFT_MAX_RUNNING` = 2, and a measured check stops it at
any load where steps with drafts were slower than plain ones. Product: `ironmule serve --gguf BIG --draft-gguf SMALL`.
The session's container moved to another host (2.1 GHz) during this entry; the product numbers follow on that host
with their own plain baseline.

### 2026-11-14 PI1: the Pilot, a trained decision network for every engine step, and the busy-server collapse

*The collapse* (`lab/pi1/threads.py`, Qwen3-4B Q8_0, 4-vCPU Xeon, B16 + FA1, H busy foreign processes). llama.cpp
splits each matmul across its threads and waits at a barrier for the slowest; a thread that shares its core with a
foreign process holds everyone up. Seconds of a one-row step:

| foreign | 1 thread | 2 threads | 3 threads | 4 threads |
| --- | --- | --- | --- | --- |
| 0 | 0.414 | 0.184 | 0.139 | **0.108** |
| 1 | 0.353 | 0.186 | **0.136** | 2.423 |
| 2 | 0.344 | **0.194** | 1.103 | 5.480 |
| 3 | 0.343 | 0.333 | 4.959 | 5.656 |

Stock `llama-server` (all cores, `-np 8`, `lab/pi1/busy_cmp.sh`, workload `quick`) under the same load: 7.23 / 0.24 /
0.13 tok/s for one user with 0 / 1 / 2 foreign processes (first token 0.83 / 23.5 / 45.9 s), 23.3 / 1.41 / 0.68 tok/s for
eight (first token 3.7 / 54 / 149 s).

*The Pilot* (`ironmule/pilot.py`, weights `ironmule/pilot_weights.npz`): an MLP 20 -> 128 -> 128 -> four heads
(threads as a fraction of the usable cores, running cap, prompt tokens per step, drafting), trained from scratch in a
dreamed world of continuous batching whose step times follow the measured costs and this collapse, randomised over
cores, bandwidth, model size, traffic, bursts and foreign processes; imitation of "threads = free cores" first, then
PPO. The world and the recipe stay private (open weights only).

*In the engine* (`lab/pi1/real.py`, shared pool cap 32, collective speculation off, 32 tokens, one block per cell;
`default` = all 4 threads, no Pilot), tokens/s:

| foreign | default, 1 | Pilot, 1 | default, 8 | Pilot, 8 | Pilot's threads |
| --- | --- | --- | --- | --- | --- |
| 0 | 9.74 | 8.98 | 61.3 | 53.1 | 4 |
| 1 | 0.30 | **6.76** | 2.51 | **50.8** | 3 |
| 2 | 0.18 | **5.30** | 1.45 | **38.5** | 2 |

The idle row's gap is the first measured cell after startup: alternating on one engine (`ab.py`, three rounds, 32
tokens) the Pilot and no Pilot made 10.21 / 9.83 / 9.79 against 9.34 / 9.75 / 9.86 tok/s for one request and 60.9 /
68.0 / 72.6 against 70.8 / 67.6 / 71.6 for eight. Answers were token-identical at 4, 3, 2 and 1 threads (one and four
requests). Decision time in the server 531-558 microseconds per step (the MLP about 20; the rest is the `/proc` read,
slowed by the engine's polling threads), 0.5 % of a step.

*Through the product* (`lab/pi1/busy_cmp.sh`, `ironmule serve --gguf --agent on`, workload `quick`, against the
`llama-server` numbers above), tokens/s and first token:

| foreign | llama-server, 1 | IronMule, 1 | llama-server, 8 | IronMule, 8 |
| --- | --- | --- | --- | --- |
| 0 | 7.23, 0.83 s | **9.33, 0.27 s** | 23.3, 3.7 s | **58.8, 0.54 s** |
| 1 | 0.24, 23.5 s | **7.07, 0.31 s** | 1.41, 54 s | **46.2, 0.34 s** |
| 2 | 0.13, 45.9 s | **5.46, 0.29 s** | 0.68, 149 s | **35.2, 0.68 s** |

With collective speculation on (the default), the same run made 9.66 / 21.8 / 22.4 for one request: `quick` repeats its
prompts, so from the second load level on SP4 drafted from the answers it had already served. That is real for
repeated questions but not the Pilot's doing, hence the table without it. `/health` showed `ggml.pilot` deciding 4 / 3 /
2 threads with 0.0 / 1.03 / 1.98 foreign cores seen. In every measured cell the other three heads kept the engine's defaults (running cap at the pool's
limit, no prompt budget, drafting allowed): at these loads only the thread count changed anything.

*Load that comes and goes* (`real.py`, `REAL_HOGS=dyn`: one foreign process switched on or off every 6 s, set at
each block's start, 3 blocks of 32 tokens): Pilot 7.0 / 38.2 tok/s for 1 / 8 requests, defaults 0.32 / 6.25. The
switch is read at block starts, so the slower arm spent a different share of its time with the process on; a rough
check that the Pilot follows a changing load, not a clean ratio.

*Training.* Two versions, each imitation (3,000 steps, thread accuracy 0.998) and 150 PPO iterations on 1,024 dreamed
servers on this CPU (about 33 minutes). The first world showed no CPU load at all without a foreign process; the real
machine shows 0.0-0.2 cores of background, and the first weights gave up a core from 0.2 foreign cores on. The world
now adds 0-0.35 cores of harmless background to what the Pilot sees; the shipped weights keep all 4 threads up to 0.5
foreign cores and choose 3 at 0.8-1.0 and 2 from 1.5. Dream evaluation (240 s, 1,024 machines, reward per server):
Pilot -1436, defaults -2251, the hand rule "threads = free cores" -1417; PPO's best checkpoint came after 25 iterations
(-493.6 against -508.9 after imitation on the 120 s evaluation), later iterations did not improve on it. Also found
on the way: `ironmule serve --gguf` timed out at its 120 s worker start once the start measured the Pilot's costs (105 s
here); the ggml worker now has the 600 s the dense plan has.

*Next:* a GPU-trained version (Kaggle, 8,192 servers, 400 iterations, two seeds) against these weights; GPU servers
(MG2), where the Pilot's thread head does not act and only cap, budget and drafting remain.

### 2026-11-14 MG2 v3: the first GPU numbers (Kaggle T4 x2, Qwen3-4B)

`lab/mg2/kaggle_gpu.py` at 43d78f5 on a Kaggle "GPU T4 x2" session (CUDA build of llama.cpp 4227c9b for sm_75, an hour
of the session). Qwen3-4B Q4_K_M for llama-server and IronMule's engine (`ironmule_*`: per-sequence KV, speculation
from the context, Pilot active; one GPU or one engine per GPU), Qwen3-4B in float16 for vLLM; 128 tokens of a short
story per request, greedy, N requests at once, median of 3 blocks after a warm-up, tokens/s and mean first token:

| arm | 1 request | 8 requests | 32 requests |
| --- | --- | --- | --- |
| llama-server, one GPU | 53.8, 0.022 s | 146.4, 0.137 s | 504.0, 0.389 s |
| llama-server, split over both | 64.4, 0.019 s | 188.1, 0.097 s | 453.9, 0.334 s |
| llama-server, one per GPU | 36.7, 0.028 s | 172.2, 0.135 s | 735.0, 0.275 s |
| vLLM, one GPU (float16) | 22.1, 0.048 s | 185.0, 0.092 s | 473.7, 0.153 s |
| **IronMule, one GPU** | **110.4, 0.016 s** | 118.1, 0.038 s | **683.9, 0.039 s** |
| **IronMule, one per GPU** | **110.3, 0.016 s** | 177.7, 0.035 s | **958.5, 0.028 s** |

Facts: 49 of 50 through llama-server and through the engine (same answers checked), 50 of 50 for vLLM's float16
model. *Correction (v4):* the one-request column is not a fair comparison: the blocks repeat their prompts and the
engine's collective speculation (SP4) drafted from the block before (v4: 315 of 328 drafts accepted); v5 turns SP4
off. At 8 and 32 requests the engine drafted nothing, so those columns stand. IronMule is 1.7-2x the best llama-server arm for one request and 1.3x for 32 (958.5 against 735.0 for both
setups one per GPU), with first tokens about 4x sooner at 8 and 10x sooner at 32 than llama-server in the same setup. At 8 requests on one GPU it is behind llama-server
(146.4) and vLLM (185.0): 8 rows cost almost as long as 8 single steps, which the CPU does not show (8 story requests
there: 62-68 tok/s against 10 for one, per-sequence or shared KV alike). Not measured: SGLang (its `outlines_core`
has no wheel for Kaggle's Python 3.13), Gemma 3, Mistral 7B and Llama 3.1 8B (llama-server could not load them: vLLM's
engine process outlived its killed parent and kept GPU 0's memory). v4 (30dcc74) kills the Python servers' process
groups and waits for the memory, installs SGLang into a 3.12 venv, adds vLLM with Qwen3-4B-AWQ (4-bit), adds the engine
with one shared KV pool, records the engine's step times by rows, and reuses this build (a private dataset) instead of
building again.

### 2026-11-14 PI1 (continued): Kaggle-trained weights, part-time foreign load, new shipped weights

*Kaggle training.* The private kernel `ironmule-pilot-train` (two T4s, one seed each, 8,192 dreamed servers, 400 PPO
iterations after imitation, 67 minutes after 3 h 15 min in the queue). On the same dream evaluation as the first
weights (240 s, 1,024 machines, seed 12345): seed 1 -1406.7, seed 0 -1424.3, first weights -1436.3, the hand rule
"threads = free cores" -1416.9. On the real machine seed 1 chose the same threads (4 / 3 / 2 with 0 / 1 / 2 busy
processes) at the same speed within noise; it differed only in giving up a core from 0.5 foreign cores instead of 0.8.

*Part-time load* (`lab/pi1/half.py`, one foreign process busy a fraction of every 20 ms, Qwen3-4B Q8_0, step seconds):

| busy | 3 threads, 1 row | 4 threads, 1 row | 3 threads, 8 rows | 4 threads, 8 rows | seen at 4 threads |
| --- | --- | --- | --- | --- | --- |
| 0 % | 0.134 | **0.113** | 0.161 | **0.137** | 0.07-0.09 |
| 25 % | **0.130** | 0.139 | **0.152** | 0.184 | 0.0-0.22 |
| 50 % | **0.133** | 0.217 | **0.162** | 0.239 | 0.23-0.32 |
| 75 % | **0.145** | 0.305 | **0.156** | 0.337 | 0.44-0.51 |
| 100 % | **0.143** | 1.723 | **0.175** | 1.053 | 0.95-0.97 |

A process busy a quarter of the time already makes 4 threads the wrong choice, and the reader sees about half of a
part-time process while our threads starve it. The dream world had only processes that were on or off and treated up
to 0.35 cores of background as harmless, so every version kept 4 threads far too long. World v3 (private): half the
foreign processes are part-time (duty 0.1-0.9, a 4-thread step slower by 0.9-2.5x per core of partial excess, seen at
40-70 % while starved), background 0-0.12 cores. Kaggle seed 1, fine-tuned 100 iterations in it on this CPU (29
minutes; best checkpoint after 75), is the new `ironmule/pilot_weights.npz`.

*In the engine* (`real.py`, shared pool, SP4 off, 2 blocks of 32 tokens per cell; tokens/s for 1 / 8 requests):

| load | defaults | first weights | Kaggle seed 1 | shipped now |
| --- | --- | --- | --- | --- |
| idle | 9.17 / 61.0 | 9.08 / 59.5 | 9.26 / 58.7 | 9.39 / 60.0 |
| 25 % busy | 6.99 / 44.2 | 6.57 / 46.4 | 7.01 / 46.0 | 6.96 / 46.5 |
| 50 % busy | 5.20 / 35.4 | 5.32 / 36.0 | 7.39 / 50.2 | **7.44 / 51.1** |

The new weights chose 3 threads at 50 % (and at 25 % for one request); with whole processes they chose 3 / 2 threads
for 1 / 2 busy processes (7.49 / 45.2 and 5.68 / 35.0 tok/s), the same as before. Decision time 377-416 microseconds.
In world v3 (same evaluation): new weights -1415.0 (8.9 % more tokens than the defaults, 36 % less waiting), Kaggle seed
1 -1411.1, first weights -1427.6, hand rule -1420.2, defaults -2035.9. A from-scratch Kaggle run in world v3 is queued.

### 2026-11-14 MG2 v4: four models, vLLM 4-bit, and why 8 requests are slow on a T4

`lab/mg2/kaggle_gpu.py` at 30dcc74, Kaggle T4 x2 (the cached build was not found: built again, 59 minutes; 1 h 54 min
in all). Same workload as v3. Tokens/s, median of 3 blocks:

| Qwen3-4B | 1 request | 8 requests | 32 requests |
| --- | --- | --- | --- |
| llama-server, one GPU / split / one per GPU | 55.2 / 64.2 / 49.2 | 153.1 / 190.6 / 225.3 | 520.0 / 471.7 / 796.8 |
| vLLM float16 / AWQ 4-bit, one GPU | 28.1 / 65.7 | 192.7 / **431.1** | 514.6 / 892.5 |
| IronMule, one GPU / one per GPU | (146.0 / 144.5, SP4) | 150.5 / 242.4 | 747.6 / **1037.1** |
| IronMule shared pool, one GPU / one per GPU | (143.7 / 141.2, SP4) | 150.5 / 251.4 | 730.8 / **1059.1** |

32 requests, one engine or server per GPU: Gemma 3 4B 1042 against 704 (llama-server), Mistral 7B 713 against 642,
Llama 3.1 8B 667 against 576; first tokens 0.03-0.05 s against 0.2-0.3 s. Facts: Qwen3 49 / 49 (llama-server /
IronMule), Mistral 49 / 49, Llama 3.1 49 / 49, vLLM 50 (both), Gemma 3 48 / **23**: the engine got Gemma's prompts
without BOS (llama-server's `/apply-template` leaves it out, llama-server adds it when it tokenizes); Gemma 3 is out
until v5 checks it again. SGLang: `outlines-core` 0.1.26 needs a Rust compiler on Python 3.12 too. The one-request
cells (in brackets) are SP4 drafting from the previous block's answers, not a comparison.

*8 requests.* The engine's step prices by rows (Qwen3, one GPU): 1 row 19.6 ms, 4 rows 33 ms, 5-8 rows 50-52 ms, 32
rows 41 ms. llama.cpp's CUDA backend runs quantised matmuls of up to 8 tokens as matrix-vector kernels whose cost
grows with every token, and larger ones as matrix-matrix kernels; on a T4 a step of 8 costs more than one of 32.
vLLM AWQ at 8 requests (431) shows what the GPU can do there. PAD1 (74026876) measures the price of 1-16 tokens at
startup on a GPU and fills a step of 5-8 tokens with verified guesses up to the cheaper size (answers unchanged:
token-identical on the CPU with a forced table, per-sequence and shared pool). v5 measures it.

*PI1, from scratch in world v3* (Kaggle, two T4s, 8,192 servers, 400 iterations, 77 minutes). In world v3 (same
evaluation as above) seed 0 scored -1398.4, better than the shipped weights (-1415.0); but on the real machine's
readings (`half.py`: foreign load seen and step time at 4 threads) it keeps 4 threads with one core half busy, where 3
were measured 1.4x faster in the engine. The dream world gives the part-time case too little weight for the reward
to prefer it; the shipped weights stay. Next: weight the part-time case in the world by what servers show, or train
on recorded server traces.

### 2026-11-14 MG2 v5: PAD1 on T4, Gemma 3 fixed, fair one-request numbers

`lab/mg2/kaggle_gpu.py` at 74026876 (cached build: 8 s; 75 minutes in all), SP4 off, BOS added, PAD1 on (measured
at startup: Qwen3-4B, one sequence, 1 token 20.6 ms, 8 tokens 54.1 ms, 9-16 tokens 27.3-28.1 ms, so 3-8 tokens are
filled to 9-10). Tokens/s, median of 3 blocks:

| | Qwen3-4B | Gemma 3 4B | Mistral 7B | Llama 3.1 8B |
| --- | --- | --- | --- | --- |
| 1 request: best llama-server (split) | 64.2 | 60.1 | 48.6 | 44.4 |
| 1 request: llama-server / IronMule, one GPU | 52.9 / 46.1 | 49.6 / 47.4 | 25.3 / 23.7 | 22.9 / 22.5 |
| 8 requests: best llama-server | 193.5 | 195.2 | 128.0 | 119.1 |
| 8 requests: IronMule shared pool + PAD1, one GPU | **270.7** | **263.6** | **175.1** | **157.7** |
| 8 requests: the same, one per GPU | **288.0** | **272.1** | **177.1** | **161.6** |
| 8 requests: IronMule per-sequence KV + PAD1, one GPU | 94.7 | 99.3 | 57.1 | 53.8 |
| 32 requests: best llama-server (one per GPU) | 786.0 | 713.2 | 614.1 | 544.1 |
| 32 requests: IronMule shared pool, one per GPU | **1026.9** | **1007.3** | **679.1** | **633.2** |
| first token at 32: llama-server / IronMule (one per GPU) | 0.245 / 0.029 s | 0.239 / 0.032 s | 0.405 / 0.037 s | 0.346 / 0.041 s |

vLLM on one GPU (Qwen3-4B): float16 26.7 / 190.8 / 500.7, AWQ 4-bit 61.7 / 403.0 / 865.0 for 1 / 8 / 32 requests,
ahead of IronMule on one GPU at 8 (271) and 32 (714); facts 50 / 50. Facts through llama-server / the engine:
Qwen3 49 / 49, Gemma 3 47 / 48, Mistral 49 / 49, Llama 3.1 49 / 49. SGLang: not installed (the install's output went
to no log; v6 logs it).

Read: PAD1 with one unified KV cache is a real gain at 8 requests: 1.32-1.40x the best llama-server arm on all four
models. With per-sequence caches it is a loss (llama.cpp splits a step whose sequences carry different token counts
into several passes), so PAD1 now runs only with a unified cache. Without SP4's repeated-prompt drafts IronMule is
slightly behind llama-server for one request on one GPU (46.1 against 52.9 on Qwen3) and behind its layer split over
two GPUs (64.2): one request is bound by the per-token step, where IronMule has nothing extra yet. The product does
not yet use the shared pool on GPUs (it is gated to CPUs, where FA1u serves it); v6 checks the pool's padded answers
on the GPU first.

## 2026-11-15 SGLang dropped

Owner, 2026-11-15: SGLang is left out for good, since it would not install on Kaggle (v4-v5: `outlines-core` has no
wheel for Python 3.13 and needs a Rust compiler on 3.12). The comparison set is now llama.cpp, Ollama, LM Studio and
vLLM. The harness (`lab/mg2/kaggle_gpu.py`) and `lab/cmp` no longer have an SGLang arm. MG2 v6 had already started with
the arm, so its SGLang result is ignored.

## 2026-11-15 MG2 v6: the shared pool's padded answers on a GPU

Kaggle T4 x2, commit c1d4f54, the same arms as v5 plus a check of the answers: the 50 facts through the plain engine
and through the shared pool with PAD1's guesses (8 at a time), token for token against each other.

| | Qwen3-4B | Gemma 3 4B | Mistral 7B | Llama 3.1 8B |
| --- | --- | --- | --- | --- |
| facts: llama-server / engine / pool + PAD1 | 49 / 49 / 49 | 47 / 48 / 48 | 49 / 49 / 49 | 49 / 49 / 49 |
| pool answers token for token the same as the engine's | 50 / 50 | 50 / 50 | 49 / 50 | 47 / 50 |
| PAD1 guesses in the pool's fact steps | 176 | 124 | 135 | 243 |
| 8 req, one GPU: llama-server / pool + PAD1 (tok/s) | 152.8 / **272.7** | 144.8 / **260.7** | 76.0 / **171.8** | 74.5 / **159.5** |
| 32 req, one per GPU: llama-server / pool | 777.3 / **1021.9** | 700.8 / **997.4** | 612.4 / **679.5** | 547.2 / **629.0** |
| 1 req, one GPU: llama-server / engine | 54.9 / 47.2 | 49.6 / 45.9 | 26.7 / 26.3 | 23.5 / 23.2 |

The best llama-server arm at 8 requests was its layer split or one server per GPU (193.3, 193.6, 126.8, 118.2), so the
pool on one GPU is 1.35-1.41x the best of them, as in v5. Read: PAD1 changes a few answers in their wording (CUDA's
kernels for 9 and more rows round differently from the 1-8-row ones) and no fact; the pool serves on GPUs from now on
(`ironmule serve` opens it where its perplexity gate passes, as on CPUs). vLLM AWQ again 63.7 / 419.2 / 860.5 for
1 / 8 / 32 requests. SGLang's server exited after its install (dropped for good, see above).

## 2026-11-15 SG1: one request on one T4

Question: why one request through the engine (MG2 v5: 46.1 tok/s on Qwen3-4B) is slower than through llama-server
(52.9). Kaggle T4, one GPU, 3 blocks of 128 tokens after a warm-up, the same build as MG2. GR1 (CUDA graphs on GPUs
older than Ampere, `native/ggml_patches/gr1`) was meant to be measured too, but its rebuild failed: the cached build
has no `ggml-cuda.cu` to patch, so every `_g1` arm ran the stock library and is a repeat of its `_g0` twin.

| tok/s, median of 3 | Qwen3-4B | Gemma 3 4B | Mistral 7B | Llama 3.1 8B |
| --- | --- | --- | --- | --- |
| llama-server -t 4 (twice) | 54.1, 53.1 | 47.7, 45.9 | 29.7, 26.7 | 27.0, 24.0 |
| engine, the Pilot's threads (twice) | 54.1, 52.8 | 44.7, 44.8 | 26.3, 28.9 | 24.9, 26.2 |
| engine, 1 / 2 / 4 threads | 51.7 / 49.2 / 45.9 | 46.7 / 46.7 / 45.5 | 28.8 / 27.7 / 28.0 | 24.9 / 25.2 / 24.9 |
| engine without speculation | 48.7 | 46.4 | 27.4 | 25.0 |

Answers: every arm's tokens are the same as the engine's default arm; facts 49, 47, 49, 49 through both. Read: the
gap of v5 was mostly the GPU's own spread. The same binary and setting differs by up to 3 tok/s from one run to the
next (Mistral's llama-server 29.7 and 26.7), and one request through the engine is within that spread of
llama-server (Qwen3 54.1 against 54.1). Threads make no difference above it with every layer on the GPU. One request
on a T4 is bound by llama.cpp's own kernels, about 18.5 ms per Qwen3-4B token, against 15.7 ms for vLLM's AWQ
kernels with CUDA graphs. Next: GR1 with a fresh CUDA build (about an hour of the session), then speculation that
fills a step to 9-16 tokens, which a T4 computes in 27-28 ms against 20.5 ms for one token (MG2 v5's padding table).

## 2026-11-15 SG1 v2: GR1 (CUDA graphs on a T4) measured, no gain

Kaggle T4, a fresh CUDA build of 4227c9b with GR1 applied before cmake (58 min), one request on GPU 0, graphs off
(`_g0`) and on (`IRONMULE_CUDA_GRAPHS=1`, `_g1`) alternating twice (a, b), 3 blocks of 128 tokens each.

| tok/s, mean of a and b | Qwen3-4B | Gemma 3 4B | Mistral 7B | Llama 3.1 8B |
| --- | --- | --- | --- | --- |
| llama-server, graphs off / on | 55.2 / 54.2 | 47.1 / 46.7 | 29.9 / 28.1 | 27.3 / 25.0 |
| engine (Pilot), graphs off / on | 55.6 / 54.2 | 46.6 / 46.0 | 28.6 / 29.7 | 25.9 / 27.0 |
| engine without speculation, graphs on | 49.9 | 46.3 | 28.8 | 26.6 |

Tokens: every `_g1` arm the same as its `_g0` twin; facts 49, 47, 49, 49 either way, 50 of 50 answers the same.
Read: no gain from graphs on a T4. llama-server is 0.4-2.3 tok/s slower with them, the engine between -1.4 and +1.1,
which is inside the drift from a to b (Qwen3: 56.6 to 53.8 for the same llama-server). One request on a T4 is bound
by the kernels themselves, not by launching them. GR1 stays in `native/ggml_patches` as opt-in and is not turned on.
The engine is level with llama-server (55.6 against 55.2 on Qwen3-4B). Next: a draft model (SG1 v3).

## 2026-11-15 SG1 v3: one request on a T4 with a draft model (DM1)

Kaggle T4, the stock path of SG1 v2's build (graphs off), one request at a time on 4 different story prompts, 3 blocks
of 4 x 128 tokens after a warm-up, the order llama-server, llama-server `-md` (its own speculative decoding with the
same draft GGUF, `-ngld 99`, its defaults), the engine, the engine with `--draft-gguf` (DM1), twice (a, b).

| tok/s, mean of a and b | Qwen3-4B + Qwen3-0.6B | Llama 3.1 8B + Llama 3.2 1B | Gemma 3 4B + Gemma 3 1B |
| --- | --- | --- | --- |
| llama-server | 47.3 | 23.2 | 45.3 |
| llama-server -md (draft model) | 49.6 | 28.2 | 37.1 |
| engine | 43.5 | 22.9 | 45.1 |
| engine + DM1 | **54.3** | **30.6** | 44.4 (refused, see below) |
| DM1 drafts accepted | 1,073 of 1,519 | 1,740 of 2,255 | -- |

Answers: facts 49 / 49 (Qwen3) and 49 / 49 (Llama 3.1) with and without the draft model through both engines, 50 of 50
fact answers token for token the same with DM1 (llama-server -md: 48 of 50 on Qwen3). The long story answers differ in
places with DM1 and with `-md` alike: verifying several tokens in one step takes CUDA's multi-row kernels, which round
differently from the one-row ones. Gemma 3 1B was refused by the engine: its vocabulary (262,144) is not Gemma 3 4B's
(262,208, image tokens included); llama-server took it and lost 18 %. Read: with a draft model the engine is 1.15x
llama-server on Qwen3-4B and 1.32x on Llama 3.1 8B for one request on one T4, and 1.09x llama-server with its own draft
model on both. vLLM AWQ (63.7 tok/s on Qwen3-4B, MG2 v6) is still ahead. Without the draft model the engine was 8 %
behind llama-server on these four different prompts (level on one repeated prompt in v2).

## 2026-11-15 PI1: a new Pilot from scratch (world v4), shipped

Two changes after the from-scratch v3 runs kept 4 threads beside a half-busy process: world v4 dreams more servers
like the measured one, and the warm start copies a teacher that knows the dream's true foreign load instead of the
visible-load rule ("threads = free cores"), which cannot see a starved half-busy process. With only the first change,
two seeds from scratch still kept 4 threads at every part-time load on the real readings; with both, two seeds chose 3
(like the weights before). Each run took 38-39 minutes on this 4-vCPU Xeon, two at once. The world and the recipe stay
private.

| | reward (dream, v4) | tokens | wait s | real readings: idle / 25 / 50 / 75 / 100 % |
| --- | --- | --- | --- | --- |
| defaults | -2546.9 | 46,448 | 23,838 | 4 / 4 / 4 / 4 / 4 |
| hand rule (threads = free cores) | -1453.9 | 52,195 | 13,362 | -- |
| shipped before (local5) | -1434.4 | 52,650 | 13,234 | 4 / 3 / 3 / 3 / 3 |
| v4 seed 9 | -1436.1 | 52,708 | 13,270 | 4 / 3 / 3 / 3 / 3 |
| **v4 seed 10 (shipped)** | **-1407.7** | 52,253 | **13,119** | 4 / 3 / 3 / 3 / 3 |

On the real machine (engine, `lab/pi1/real.py`, Qwen3-4B Q8_0, shared pool, 64 tokens; tok/s for 1 / 8 requests):

| foreign load | defaults | shipped before | v4 seed 10 |
| --- | --- | --- | --- |
| none (two alternating runs each) | 10.27, 9.85 / 66.3, 64.3 | 9.38, 9.48 / 63.8, 62.1 | 9.75, 9.61 / 63.7, 64.8 |
| one busy process | 0.31 / 2.41 | 7.19 / 50.8 | 7.45 / 52.0 (3 threads) |
| one process busy half of every 20 ms | 5.26 / 38.4 | 7.54 / 51.4 | 7.65 / 53.8 (3 threads) |
| two busy processes | -- (stopped: under 1 tok/s) | -- | 5.78 / 36.9 (2 threads) |
| two busy processes, 16 tokens, one block | 0.19 / 1.46 (4 threads) | -- | 6.11 / 30.9 (2 threads) |

Read: seed 10 is at least as good as the weights before in every row and replaces them as `ironmule/pilot_weights.npz`.
Idle, separate processes put it 1.6-3.8 % below the defaults at the same 4 threads; the same process with the Pilot
attached and detached in turn (4 rounds each, `e.pilot = None`) shows no cost: 10.04 against 10.05 tok/s for one
request and 65.6 against 65.0 for eight (decisions 0.38 ms a step), so that gap was the spread between processes.
With two busy processes the Pilot is 32x the defaults for one request and 21x for eight (short answers, one block).

## 2026-11-15 KG1 v1: generated Q4_K CUDA kernels against llama.cpp's, on a T4

Goal (owner, 2026-11-15): kernels the agent writes and tunes for each machine, as one more lever beside threads and
batching. First step: `lab/kg1/gen.py` generates one CUDA kernel per parameter set for llama.cpp's Q4_K weights times
float32 activations (lanes per 256-weight block L, rows per warp R, warps per block W, tokens per call B: 105
variants), `lab/kg1/kaggle_kg1.py` runs each on the real Q4_K weights of Qwen3-4B Q4_K_M on a Kaggle T4 against
llama.cpp's own kernel (`ggml_mul_mat` on the CUDA backend, `lab/kg1/ref_ggml.c`) and a float64 reference that
decodes the format element by element. 8 weight copies per timing (no cache reuse), 50 repetitions.

| shape (K x N), tokens | llama.cpp us (GB/s) | best variant us (GB/s) | variant |
| --- | --- | --- | --- |
| 2560 x 1024, 1 / 2 / 4 / 8 | 20.9 (71) / 22.1 / 33.1 / 54.2 | 20.8 / **15.2** / **20.8** / **35.5** | L16R1W4, L32R1W4, L32R1W2, L16R4W2 |
| 2560 x 9728, 1 / 4 / 8 / 16 | 71.4 (196) / 140.4 / 251.7 / 107.3 | 88.6 (158) / 158.5 / 286.5 / 626.7 | L8R2W2, L16R4W8, ... |
| 9728 x 2560, 1 / 4 / 8 / 16 | 62.0 (226) / 113.9 / 243.3 / 109.1 | 89.3 (157) / 143.9 / 280.3 / 581.7 | L8R4W8, L16R4W8, ... |

Errors against float64: every variant 1.4-2.4e-7, llama.cpp 4.8-5.6e-3 (1-8 tokens) and 1.1-1.5e-2 (16), because it
rounds the activations to 8 bits first. All Q4_K matmuls of one token (the model's counts per shape): llama.cpp 9.69
ms at 1 token, the best variants 12.05 ms (0.80x); 0.71x / 0.87x / 0.90x at 2 / 4 / 8 tokens, 0.21x at 16, where
llama.cpp switches to its tensor-core kernel. Read: llama.cpp's one-token kernel reads up to 226 GB/s, 70 % of the
T4's 320 GB/s; the float32 variants win on the small 2560 x 1024 matrices and lose on the large ones, and from 4 tokens
they are bound by float32 arithmetic. llama.cpp's own small-batch path is weakest at 4-8 tokens (55-57 GB/s on the
large matrices, slower than its 16-token path). v2 adds variants with 8-bit activations and `__dp4a` (four
multiply-adds per instruction) for that range.

## 2026-11-15 KG1 v3: the library tuned on a T4, but the engine ran without the hook

Kaggle T4, `lab/kg1/kaggle_e2e.py` at 404cc14. The tuning worked: `ironmule/kernel_gen.py` compiled 288 variants
(50 s), measured them on the five Q4_K shapes of Qwen3-4B for 1-8 tokens (124 s) and built a 40-entry library; the
fastest variants were mostly L8 with R 1-2 at 1-4 tokens and R 2-8 at 5-8 tokens (per shape: 2560 x 9728 67.1 /
85.4 / 129.1 us at 1 / 4 / 8 tokens; 9728 x 2560 68.5 / 79.1 / 112.6 us). The patched build failed: `tools/build_ggml.py`
found no CUDA::cuda_driver on Kaggle (fixed: it now falls back to the driver library), and MG2's build that ran after it
extracted the source afresh, so the engine served without the kg1 hook. Its own measurement shows that: steps with the
library "on" and "off" cost the same (18.7 / 34.0 / 54.4 ms at 1 / 4 / 8 tokens either way). Measured anyway, on one
GPU, Qwen3-4B Q4_K_M, tok/s, two alternating passes:

| requests | llama-server | engine (shared pool + PAD1) |
| --- | --- | --- |
| 1 | 53.0, 48.7 | 49.1, 49.9 |
| 2 | 94.7, 86.6 | 90.8, 86.5 |
| 4 | 119.1, 112.5 | 148.3, 147.2 |
| 8 | 138.7, 137.0 | 278.2, 278.4 |

Facts 49 / 50 for every engine arm. v4 builds with MG2's build and the patches applied right before cmake (as SG1 v2
did for gr1), keeps the build and the model outside `/kaggle/working`, and adds both engines with PAD1 off.

## 2026-11-15 PI1 on a second machine: a Kaggle CPU session

The shipped Pilot (from scratch, world v4) on a different CPU than it was checked on: a Kaggle CPU session, Intel Xeon
@ 2.20GHz (family 6 model 79, Broadwell: AVX2, no AVX-512), 2 cores with 2 threads each, Qwen3-4B Q4_K_M, the engine
built with `tools/build_ggml.py` (53 min), `lab/pi1/kaggle_cpu.py` at 7245a82 (`lab/pi1/real.py`: 64-token answers,
16 with two busy programs; then `lab/pi1/ab_idle.py`). tok/s for 1 / 8 requests:

| foreign load | defaults (4 threads) | Pilot | its threads |
| --- | --- | --- | --- |
| none | 6.30 / 8.97 | 6.27 / 8.95 | 4 |
| one busy process | 1.60 / 3.31 | **3.72 / 5.31** | 2 |
| one process busy half of every 20 ms | 4.93 / 8.12 | 4.83 / 8.10 | 4 |
| two busy processes | 1.09 / 1.88 | **4.09 / 2.91** | 2 |

Idle, one process, the Pilot attached and detached in turn (4 rounds): 6.42 / 8.83 against 6.36 / 9.23; decisions
0.51 ms a step. Read: on a machine it never saw, with hyper-threads, it is 2.3x / 1.6x the defaults beside one busy
process and 3.8x / 1.5x beside two, and equal idle and beside a half-busy process (which costs this machine only 2-22 %
at 4 threads, so keeping 4 is right here). Beside one busy process it chose 2 threads, where the 4-vCPU Xeon chose 3:
here a foreign process on one hyper-thread also slows its sibling. The 8-request cases at 2 busy processes are
slow either way (first tokens about 21 s): two cores of an older CPU are not enough for eight 4B requests.

## 2026-11-16 PI1 on a second machine: the Kaggle-trained Pilot

The shipped Pilot (Kaggle seed 21, trained from scratch on two T4) on the same second machine as the entry above: a
Kaggle CPU session, Intel Xeon @ 2.20GHz (Broadwell, AVX2), 2 cores with 2 threads each, 31 GB, Qwen3-4B Q4_K_M, the
engine built with `tools/build_ggml.py` (58 min, patches fa1 and row1), `lab/pi1/kaggle_cpu.py` at 68d25f7. tok/s for
1 / 8 requests, first token in seconds in brackets:

| foreign load | defaults (4 threads) | Pilot | its threads | the weights before |
| --- | --- | --- | --- | --- |
| none | 6.10 / 8.65 | 5.99 / 8.63 | 4 | 6.27 / 8.95 (4) |
| one busy process | 1.12 / 2.72 | **4.75 / 7.21** | 3 | 3.72 / 5.31 (2) |
| one process busy half of every 20 ms | 4.53 / 7.65 | **4.92** / 7.67 | 3 | 4.83 / 8.10 (4) |
| two busy processes | 0.88 / 1.68 | **3.93 / 2.89** | 2 | 4.09 / 2.91 (2) |

First tokens: one busy process 1.12 / 3.96 s against 3.50 / 8.12 s with the defaults; two busy processes 0.34 / 21.9 s
against 1.90 / 22.1 s. Decisions 0.55-0.61 ms a step. Idle, the Pilot attached and detached in turn in one process (4
rounds): 5.97 / 8.29 against 6.05 / 8.84; its 8-request rounds rose from 7.84 to 8.60 (the first round lowest), so
the idle cost is between 0 % (the separate runs above) and 6 %. Read: on a machine it never saw, it is 4.2x / 2.7x the
defaults beside one busy process and 4.5x / 1.7x beside two, 9 % faster for one request beside a half-busy process and
equal idle. Against the weights before it chooses 3 threads beside one busy process (1.3x / 1.4x faster there) and
the same elsewhere within a few percent. Eight 4B requests beside two busy processes stay slow for both (first tokens
about 22 s).

## 2026-11-16 PI1 decision time: /proc reread through open files

The Pilot's decision took about 0.4 ms a step in the running server, against 15 us in a loop. Split on the 4-vCPU
Xeon, 60 ms between decisions (as between engine steps): opening and reading `/proc/stat` and `/proc/self/stat` 190-250
us, the features 50 us, the network 60 us, the four argmaxes 26 us; after a step Python's code is out of the caches.
Two changes, the same decisions as before on 6,000 random inputs (machines, costs, loads, queues):

- `CpuLoad` keeps both files open and rereads them with `pread` (about 50 us instead of 190 us);
- the range check and the argmaxes in plain Python on the 20 features and the 21 logits.

Tried first and dropped: reading the load in a background thread every 50 ms. Decisions took 0.114 ms instead of 0.40,
but idle with 8 requests the engine made 37.9 / 38.0 tok/s against 39.7 / 39.7 in two rounds: its wake-ups push a
llama.cpp thread off its core.

Real engine, `lab/pi1/real.py`, Qwen3-4B Q8_0, shared pool, 64-token answers, tok/s for 1 / 8 requests, two rounds
(new, old, defaults in that order):

| foreign load | new | old | defaults |
| --- | --- | --- | --- |
| none | 9.28 / 39.62, 9.67 / 39.14 | 9.37 / 40.40, 9.34 / 40.64 | 9.39 / 40.76, 9.91 / 40.57 |
| one busy process | 7.13 / 31.60, 7.44 / 32.28 | 7.29 / 31.35, 7.12 / 32.96 | 0.33 / 2.07, 0.33 / 2.06 |
| one process busy half of every 20 ms | 7.17 / 31.33, 7.60 / 32.98 | 7.26 / 31.05, 7.36 / 32.22 | 5.29 / 22.30, 5.26 / 22.76 |
| decision | 0.184-0.192 ms | 0.386-0.401 ms | - |

Idle, 8 requests, in mixed order (old new def new old def def old new): new 40.16 / 40.47 / 38.53, old 40.27 / 39.22 /
38.90, defaults 41.60 / 39.58 / 40.04 tok/s. Read: a decision takes half the time (0.19 ms); the speed is the same as
before within the run-to-run spread (38.5-41.6 idle), and the 2-3 % idle gap of the first table was the run order.
Beside a busy process the Pilot stays 15-22x the defaults, beside a half-busy one 1.4x. Shipped.

## 2026-11-16 PI2: Pilot version 2, five prompt budgets, dream worlds v5 and v6

Version 2 (`ironmule/pilot.py`, `VERSION = 2`): five prompt budgets (32, 128, 512, 2,048 tokens, none) instead of four,
and the shared pool now honours a set budget (before, it took every waiting prompt that fit). Measured first, budget
alone, 4-vCPU Xeon, Qwen3-4B Q8_0, 8 requests, two rounds: first token 1.26 / 1.07 s with budget 32 against 1.89 / 1.34 s
without one when idle, 0.87 / 0.89 s against 1.42 / 1.35 s beside two busy programs, at the same tokens per second; 16
requests idle 58.9 / 60.5 tok/s against 63.4 / 62.7.

- *World v5, trained from scratch on two Kaggle T4 (43 min, seed 30 of two):* beside two busy programs it chose 2
  threads and budget 32, the first token of 8 requests 0.61 s against 0.94 s with the version-1 weights (-35 %), the
  same tok/s. Idle it was 4-11 % slower: it stayed at 3 threads on 40-50 % of the steps. Not shipped.
- *Why:* traced step by step. With all 4 cores taken, the load reader sees 0.00-0.02 foreign cores on an idle machine;
  at 3 threads it sees 0.11-0.12 (a tenth of the steps 0.14-0.19), the daemons of a quiet server now running on the
  free core. Beside a process busy 25 % of the time it sees 0.29 at 3 threads. World v5 had the daemons at any thread
  count, so a free core's reading looked like a part-time process and kept the Pilot there.
- *World v6:* the daemons are seen only on a free core, at the measured level. Three runs on this CPU (from scratch,
  and two fine-tunes of the v5 weights, 1,024 dreamed servers, 100 rounds, 16-47 min) fixed either the idle case or
  kept budget 32, not both. Replayed on the recorded real features (no engine): the from-scratch run stayed at 4 idle
  threads in 88-97 % of the steps (v5: 50-65 %), the fine-tunes 50-71 %.
- *World v6 on two Kaggle T4 (47 min, from scratch, seeds 70/71; 8,192 dreamed servers, 200 rounds):* both keep 4 idle
  threads in 88-98 % of the replayed steps and give up a core beside the 25 % process in 79-97 %; neither uses the small
  budgets (in the dream they move the reward by about 4 %). Seed 70 (best in the dream: reward -303 against -307 for
  "threads = free cores" and -1118 for the defaults) shipped.

Real engine, `lab/pi1/real.py`, 64-token answers, tok/s for 1 / 8 / 16 requests (first token of 8 in brackets), mean of
two rounds in alternating order. Version 1 ran from d1b1897 (its decision 0.39 ms, the pread change came later); the
defaults and v5 are from the same day's earlier rounds:

| foreign load | v6 (shipped) | version 1 | v5 | defaults |
| --- | --- | --- | --- | --- |
| none | 10.09 / 36.02 / 59.13 (1.47 s) | 9.28 / 35.62 / 58.73 (1.59 s) | 8.90 / 33.59 / 58.79 (1.82 s) | 10.14 / 36.21 / 56.83 (1.43 s) |
| one busy process | 7.38 / 28.90 / 48.43 (0.73 s) | 7.83 / 28.08 / 45.95 (0.71 s) | 7.35 / 28.91 / 46.62 (0.71 s) | 1.59 / 6.65 / 12.26 (2.09 s) |
| two busy processes | 5.56 / 20.72 / 34.44 (0.94 s) | 5.33 / 19.92 / 34.11 (0.94 s) | 5.65 / 20.67 / 34.28 (0.61 s) | 0.29 / 1.75 / 3.27 (6.11 s) |
| one process busy 25 % of every 20 ms | 6.90 / 27.96 / 46.39 (0.71 s) | 7.61 / 28.03 / 46.52 (0.70 s) | - | - |
| one process busy 50 % of every 20 ms | 7.64 / 28.24 / 46.56 (0.72 s) | 7.92 / 29.14 / 48.84 (0.65 s) | 7.69 / 29.56 / 48.54 (0.66 s) | 5.90 / 23.05 / 37.96 (0.81 s) |

Read: v6 is on par with version 1 (+0.1 % tok/s over the 15 cells, rounds differ by up to 10 %), ahead idle, behind for
one request beside the 25 % process (6.90 against 7.61: there it keeps 4 threads on some steps). Its decision takes 0.17
ms. The 35 % sooner first token of v5 beside two busy programs is not in v6; a world in which the small budgets matter
more, or a reward that weighs them, is what would bring it back.

Second machine (the Kaggle CPU session of the PI1 entries: Xeon @ 2.20GHz, 2 cores with 2 threads each, Qwen3-4B
Q4_K_M, engine build 62 min, `lab/pi1/kaggle_cpu.py` at 7d09702 with the v6 weights, 1.8 h in all). tok/s for 1 / 8
requests, first token in seconds in brackets:

| foreign load | defaults (4 threads) | v6 | its threads |
| --- | --- | --- | --- |
| none | 5.13 / 7.82 (1.21 / 8.45 s) | 5.02 / 7.34 (1.22 / 9.35 s) | 4 |
| one busy process | 1.36 / 3.00 (2.80 / 6.82 s) | **4.25 / 6.49** (1.26 / 4.28 s) | 3 |
| one process busy half of every 20 ms | 4.33 / 7.11 (0.83 / 1.97 s) | **4.66** / 7.18 (0.86 / 1.94 s) | 3 |
| two busy processes | 0.57 / 1.81 (1.27 / 23.6 s) | **2.75 / 2.53** (0.53 / 24.7 s) | 2 |

Idle, attached and detached in turn in one process (4 rounds): 5.30 / 7.55 against 4.98 / 7.41, so the 6 % gap of the
separate 8-request runs above is round-to-round spread. Decisions 0.28-0.32 ms a step (0.55-0.61 ms before the pread
change). This session's machine was slower than the one of the version-1 run (idle defaults 5.13 / 7.82 against 6.10 /
8.65), so the rows are compared within the session: 3.1x / 2.2x the defaults beside one busy process, 4.8x / 1.4x
beside two, 8 % faster for one request beside a half-busy process, equal idle. Against each session's idle defaults
v6 keeps 83 % / 83 % beside one busy process, version 1 kept 78 % / 83 %: on par, as on the first machine.

## 2026-11-16 PI3 probe: what the Pilot can decide on a T4

Kaggle T4 (one of two), `lab/pi3/kaggle_gpu_probe.py` at 6ad9ab2, MG2's CUDA build (no generated kernels), Qwen3-4B
Q4_K_M with every layer on the GPU, shared pool (16 x 2,048 cells, cap 32), PAD1, 47 minutes. Each arm is a decision
source swapped into the same engine; every prompt is new to the engine (a first run showed a long prompt prefilled
once and then reused by every later arm). The T4 runs faster in its first minutes (55 against 42 tok/s for one
request in the first cell), so arms alternate.

A. Host CPU load (4 vCPUs), tok/s for 1 / 8 / 32 requests at once, 64 tokens, mean of 2 rounds:

| busy processes | 1 thread | 2 threads | 4 threads | v6 (4 threads) |
| --- | --- | --- | --- | --- |
| none | 49 / 265 / 624 | 44 / 247 / 598 | 45 / 246 / 599 | 43 / 248 / 596 |
| one | 42 / 236 / 576 | 42 / 237 / 580 | 42 / 237 / 578 | 43 / 237 / 575 |
| two | 42 / 230 / 564 | 42 / 228 / 563 | 43 / 231 / 565 | 42 / 231 / 567 |
| three | 42 / 237 / 561 | 42 / 234 / 565 | 42 / 236 / 563 | 42 / 233 / 560 |
| one, half of every 20 ms | 43 / 238 / 578 | 44 / 240 / 575 | 43 / 238 / 577 | 43 / 236 / 571 |

B. Arriving requests, first token counted from arrival, mean of 3 rounds: "chat" (48 short prompts, Poisson 4/s, answers
64-192 tokens) and "mixed" (48 prompts in clumps of 4 at 3/s, 30 % of them a 1,364-token document, answers 32-160).
tok/s, first token mean / median / 90th percentile in seconds:

| arm | chat | mixed |
| --- | --- | --- |
| defaults (cap 32, every waiting prompt) | 260, 0.69 / 0.14 / 2.53 | 89, 7.70 / 6.87 / 13.09 |
| v6 | 269, 0.32 / 0.14 / 1.03 | 90, 7.45 / 6.42 / 13.26 |
| prompt budget 128 | 258, 0.53 / 0.15 / 1.66 | **90, 4.13 / 1.57 / 12.63** |
| prompt budget 512 | 252, 0.58 / 0.15 / 1.77 | **90, 4.11 / 1.73 / 11.18** |
| cap 16 | 249, 2.34 / 2.43 / 5.26 | 86, 9.46 / 8.59 / 16.69 |
| cap 8 | 160, 10.0 / 9.98 / 19.1 | 79, 12.4 / 11.8 / 23.2 |
| cap 4 | 83, 27.9 / 26.6 / 53.0 | 51, 25.3 / 24.2 / 47.0 |
| 1 thread | 260, 0.45 / 0.15 / 1.36 | 90, 7.80 / 7.12 / 13.47 |

C. With a draft model (Qwen3-0.6B Q8_0, DM1), tok/s for 1 / 8 requests, 2 rounds: defaults 57.1, 38.3 / 271, 218;
drafts off 39.4, 38.4 / 215, 214; v6 (drafts on) 45.7, 46.8 / 215, 212. The draft model's own stop rule settles
after its first minutes (its first round 57 tok/s, later 38-47), so these differences are its state, not the arm.

Answers: 49 of 50 facts with the defaults and with v6, 48 of 50 fact answers token for token the same.

The engine's steps (38,983 logged): one row 24 ms, 2 rows 34, 3 rows 40, 8 rows 59 (unpadded), 9-16 rows 40-50 (PAD1),
17-31 rows 72-81 and 32 rows 49 ms (median, attended tokens 0.5-3.5k); a prompt of 540 tokens alone 320-460 ms.
The Pilot's startup measurement: one row 18.4 ms, each further row 4.3 ms, 1,000 prompt tokens 494 ms, attention below
what it can measure. v6 saw these as features outside the GPU servers it dreamed (each further row 0.002-0.02 of a
one-row step, 1,000 prompt tokens 0.3-3 of it; measured 0.23 and 27).

Read: on a GPU the host's threads and its CPU load do not matter (within 2 %, even three busy processes on four
vCPUs); the running cap must stay at its maximum (cap 16 already costs first tokens); the prompt budget is the decision
that pays: with documents among chats, 128 or 512 prompt tokens per step halve the mean first token (7.70 to 4.11 s,
median 6.87 to 1.73 s) at the same tokens per second, because short prompts no longer wait for a step that prefills
several documents at once. v6 keeps every budget open on a GPU: its dream world priced a GPU prompt about ten times too
low and let prompts in oldest first, where the engine takes the shortest first. Next: dream world v7 with these costs
and the engine's order, a Pilot trained from scratch in it, and a check on the T4. Seen in passing: 17-31 rows cost 1.5x
what 32 rows cost, which looked like an engine gain of its own (padding them to 32 as PAD1 pads 4-8 to 9); PAD2 below
found it is not.

## 2026-11-16 PI3: GPU weights for the Pilot (dream world v7)

Dream world v7 (private) takes the probe's T4 costs into its GPU servers: each further unpadded row 0.06-0.45 of a
one-row step, 1,000 prompt tokens 8-90 of it, attention 0.0002-0.05 of it, PAD1's step staircase (a step of r rows
costs min(1 + u (r - 1), P1 + s2 (r - 16)) one-row steps), a quarter of them the measured T4 class; documents among
chats (in half the servers 5-45 % of the prompts are 6-50x longer); waiting prompts let in as the engine does (one
passed over 8 times first, then the shortest), where v6 took the oldest first; GPU servers 45 % of the dream instead
of 20 %. Its replay of the probe's mixed traffic: prompt budget 512 3.15 s to the first token against 4.37 s with
every prompt let in (-28 %; the T4: -46 %), the same tokens per second; small caps lose there as on the T4.

Trained from scratch on Kaggle (two T4, seeds 80 and 81, 8,192 dreamed servers, 180 PPO iterations, 41 minutes,
private kernel `ironmule-pilot-train` v6). Dream reward per server over 240 s (tokens, wait s, first token s):

| | all servers | GPU servers only (120 s) |
| --- | --- | --- |
| defaults | -1122.9 (16,189, 17,699, 16.1) | -62.5 (16,418, 857, 2.48) |
| hand rule (threads = free cores) | -150.5 (16,867, 1,888, 5.23) | -- |
| prompt budget 512 held | -- | -59.0 (16,460, 861, 2.40) |
| **seed 80** | **-142.9** (16,899, 1,948, 5.05) | -63.1 (16,352, 884, 2.49) |
| seed 81 | -151.6 (16,831, 1,896, 5.34) | -66.3 (16,411, 898, 2.60) |

On the probe's measured T4 costs seed 80 keeps the cap at 32 and a prompt budget of 128 in every state tried (idle,
8-30 running, chats and documents waiting); seed 81 keeps every budget open, as v6 did.

Seed 80 on the CPU (this 4-vCPU Xeon, `lab/pi1/real.py`, Qwen3-4B Q8_0, two rounds in alternating order against the
shipped v6 weights, tok/s for 1 / 8 requests, first token of 8 in brackets, its threads per round):

| foreign load | seed 80 | v6 |
| --- | --- | --- |
| none | 10.05 / 37.99 (1.19 s), 4 / 4 | 10.18 / 36.70 (1.55 s), 3-4 / 4 |
| one busy process | 5.43 / 22.71 (0.94 s), 3 / 2 | **7.78 / 30.34** (0.71 s), 3 / 3 |
| two busy processes | 5.64 / 21.34 (0.53 s), 2 / 2 | 5.64 / 22.14 (0.53 s), 2 / 2 |
| one process busy 25 % of every 20 ms | 7.01 / 27.91 (0.40 s), 3 / 4 | 7.42 / 30.28 (0.40 s), 3 / 3 |
| one process busy 50 % of every 20 ms | 6.18 / 28.43 (0.46 s), 3 / 3 | **8.12 / 31.45** (0.36 s), 3 / 3 |

Read: idle, its budget of 128 brings the first of 8 tokens 23 % sooner (1.19 against 1.55 s), but its threads are not
steady: beside one busy process it took 3 threads in one round and 2 in the other (3.84 against 7.90 tok/s for one
request there), beside the 25 % process 4 threads in the second round; 9 % below v6 over the ten cells. So the
Pilot now ships two weight files: `pilot_weights.npz` (v6) where the layers run on the CPU, `pilot_weights_gpu.npz`
(seed 80) where they run on a GPU; there the threads do not matter (probe, part A) and its cap and budget decisions
are what the T4 check below measures.

The T4 check: Kaggle T4, `lab/pi3/kaggle_gpu_probe.py` in `PI3_MODE=check` at 1b7dbbb (seed 80 shipped there as the
engine's weights, the same file as `pilot_weights_gpu.npz`), 27 minutes, the probe's setup. The defaults ran first in
the first round, while the T4 still ran at its higher starting clock (53.8 against 36.1 tok/s for one request), so the
first round is left out below (all rounds: the same direction, mixed 86.6 against 84.8 tok/s and 5.11 against 10.13 s).
Blocks of requests at once, 128 tokens, tok/s (mean first token): defaults 2 rounds, seed 80 3 rounds.

| requests at once | defaults | seed 80 (cap 32, budget 128) |
| --- | --- | --- |
| 1 | 36.2 (0.048 s) | 36.0 (0.048 s) |
| 8 | 205.9 (0.169 s) | 206.5 (**0.145 s**) |
| 32 | 490.0 (0.623 s) | 486.7 (**0.429 s**) |

Arriving requests, rounds 2-4 (the arm order rotated each round), tok/s and first token mean / median / 90th
percentile in seconds:

| arm | chat | mixed (30 % documents) |
| --- | --- | --- |
| defaults | 238.6, 0.68 / 0.16 / 2.53 | 75.4, 11.76 / 13.28 / 19.70 |
| **seed 80** | 228.5, 0.83 / 0.17 / 3.14 | **80.3, 5.22 / 1.35 / 16.95** |
| v6 | 233.9, 0.72 / 0.17 / 2.82 | 75.5, 12.05 / 13.59 / 20.46 |
| prompt budget 512 held | 228.8, 0.80 / 0.17 / 3.24 | 76.9, 5.80 / 1.93 / 19.24 |

It decided cap 32, budget 128, 4 threads, drafts on in all 5,904 steps (v6: budget open in all 2,285). With the draft
model (2 rounds; tok/s for 1 / 8 requests and chat): defaults 54.4, 34.7 / 251, 199 / 325, 296; seed 80 36.0, 36.0 /
203, 208 / 312, 297 (the defaults' first round again at the starting clock). Answers: 49 of 50 facts with the defaults
and with seed 80, 49 of 50 answers token for token the same.

Read: with documents among chats the first token comes 2.3x sooner (median 9.8x) and 6 % more tokens per second come
out; for 8 and 32 requests at once the first token comes 14 % and 31 % sooner at the same tokens per second (budget 128
lets three short prompts start per step instead of all 32 in one long step); one request is unchanged. For short chats
alone seed 80 and a held budget of 512 are 4 % below the defaults, inside the spread of the rounds (the same arm 207-255
tok/s), so whether a budget costs anything there is not settled. The GPU weights ship (BACKLOG PI3 has the kill rule's
reading). Next on a GPU: padding 17-31 rows to 32 (PAD2 below: dropped).

## 2026-11-16 PAD2: filling 17-30 rows to 32 on a T4, dropped

Built from the probe's serving steps (17-30 rows 74-88 ms, 31-32 rows 48-61 ms): PAD1's startup measurement went on
to 32 tokens on a GPU, and its table would fill a step to 32 where that was measured at least 5 % cheaper. Kaggle T4,
`lab/pi3/kaggle_gpu_probe.py` in `PI3_MODE=pad2` at c23739a, 16 minutes, the shipped GPU Pilot deciding in both arms.
The startup measurement (one sequence, t tokens, ms): 1-8 tokens 19.3-49.8, 9-16 25.8-26.9, 17-24 29.4-31.8, 25-32
34.1-36.2: no step down after 16, so the table stayed PAD1's (4-8 to 10) and both arms ran the same steps (the same
guesses: 14 in the facts, 68-250 per stream). Blocks of requests at once, tok/s for 20 / 24 / 28 (3 rounds): 386 / 413 /
431 and 341 / 404 / 430, the first arm of the first round again at the T4's starting clock (466 against 335 for 20);
a step 58 / 59 / 65 ms, against 66 ms for 32 in the check before. 49 of 50 facts either way.

Read: a step's width is not what made the probe's 17-30-row steps dear; those steps came from arriving requests,
whose contexts in the shared pool are uneven, while the 32-row steps came mostly from blocks. Dropped (the engine
change reverted, the harness mode kept). Open: why such steps cost up to 1.5x a block's step of the same width.

## 2026-11-16 KVD1: the attended KV range on a T4, no gain, kept off

Hypothesis from PAD2: every step attends over the cells up to the highest one in use (llama.cpp `used_max_p1`), and
the shared pool's 32,768 cells fill from wherever llama.cpp's head stands, so after many requests a step reads most of
the cache. Two levers, both off unless set: llama.cpp's defragmentation threshold (`IRONMULE_GGML_DEFRAG`) and a budget
for the cells finished sequences keep as a prefix cache (`IRONMULE_GGML_KEEP`). On this CPU neither changed a step (255
ms for 8 rows fresh, 231 after 40 kept prompts; 287 with defragmentation). Kaggle T4, `lab/pi3/kaggle_gpu_probe.py` in
`PI3_MODE=kvd` at e2da4dd, 18 minutes: per arm its own engine, 8 requests fresh, then 60 kept 1,364-token prompts, then
8 and 32 requests and both arrival patterns; two rounds, the order reversed. tok/s (round 1, round 2):

| arm | 8 fresh | 8 after the fill | 32 after the fill | chat | mixed | cells in use |
| --- | --- | --- | --- | --- | --- | --- |
| base | 289, 237 | 230, 212 | 525, 495 | 260, 302 | 84.6, 58.5 | 24,027, 26,389 |
| defrag 0.1 | 253, 254 | 225, 226 | 502, 498 | 264, 299 | 84.9, 58.1 | 22,757, 26,486 |
| defrag 0.1, keep a quarter | 252, 253 | 225, 223 | 494, 490 | 260, 300 | 94.6, 60.9 | 7,596, 7,953 |

Facts 49 of 50 in every arm, the 50 fact answers token for token the same as the base's in both others.

Read: after the fill the steps are equally dear in all three arms, though the budget cut the cells in use from about
25,000 to 7,700; so a step's attended range is not what makes it dear on a T4, and defragmentation does nothing
measurable either. Mixed traffic with the budget: 94.6 against 84.6 tok/s in the first round, 60.9 against 58.5 in
the second (all arms lost a third between the rounds), inside the T4's spread. Both levers stay off; the code stays
for a machine where they pay. The fresh-to-filled drop (about 11 % in every arm) and the 1.5x of uneven serving steps
remain unexplained.

## 2026-11-16 DM2: the draft model on a T4, its rate check fixed

The draft model's stop rule pauses drafting for PROBE steps where steps with drafts measured slower than plain ones.
Their cost included the draft model's catch-up on a new request's prompt, paid once per request, so a stream of new
requests turned drafting off (PI3 probe: 35.3 tok/s measured with drafts for one request; its first round 57 against 39
without). Catch-up seconds are now kept out of that check. On this CPU (Qwen3-4B Q4_K_M with Qwen3-0.6B Q8_0, 12
requests one after another with new 200-400-token prompts, 64 tokens): 365 drafts in 768 tokens instead of 139, 7.3
tok/s measured with drafts against 7.0 plain; overall 4.62 against 4.64 tok/s (prompts dominate on a CPU, and the draft
model reads them too). On a GPU, `ironmule serve` now names a draft model of the same family measured on a T4 (Qwen3,
Llama 3.1) with the command that would download it, and downloads nothing.

Kaggle T4, `lab/pi3/kaggle_gpu_probe.py` in `PI3_MODE=dm2` at 12af3c0, 10 minutes, each arm on its own fresh engine, two
rounds in reversed order. (The harness fetched `pilot_weights.npz` only, so here and in PAD2 and KVD1 the CPU weights
decided on the GPU; the same in both arms. Fixed for later runs.) tok/s, round 1 and round 2:

| | with the draft model | without |
| --- | --- | --- |
| 1 request (4 x 128 tokens) | **60.2, 52.2** | 45.2, 43.8 |
| 16 requests one after another, new prompts | **53.4**, 40.7 | 40.2, 40.2 |
| 8 at once | 265.7, 260.8 | 264.2, 262.9 |
| 32 at once | 604.7, 602.3 | 599.8, 591.8 |
| chat arrivals | 329.5, 324.8 | 332.5, 335.0 |
| mixed arrivals | 73.0, 115.7 | 72.8, 115.8 |

Answers: 49 of 50 facts with and without it, the 50 fact answers token for token the same. 1,955 and 852 drafts, 74 %
and 79 % accepted. Read: one request 1.26x on average (1.33x and 1.19x); 8 and 32 requests and both arrival patterns
the same within 2 % (the draft model rests beyond 2 running requests, by design). In the second round the check
measured 24.2 tok/s with drafts for one request and paused drafting, so the requests one after another gained 1 %
there against 33 % in the first; it tried again only every 200 steps. PROBE is now 25.

Confirmation at cfa3049 (PROBE 25, the GPU weights now fetched and deciding), 10 minutes, the same design: one request
60.7 / 46.2 with the draft model against 46.1 / 44.0 without (round 1 / round 2), one after another 53.9 / 39.8 against
39.2 / 38.9, 8 and 32 requests and both arrival patterns the same within 2 %; 49 of 50 facts, 48 of 50 fact answers the
same; drafts measured at 56.3 tok/s for one request (no pause). Read: in both runs the draft model won most where it
ran first in the session (+32-37 %), where the T4 still runs at its higher starting clock (the probe: 55 against 42
tok/s in its first cell), and less where it ran second (+19 % and +5 %). So the gain for one request lies between
about 5 % and 20 %, not settled; a run that warms the T4 first and orders the arms with, without, without, with
settles it.

The settling run at 982f9bc (`PI3_WARM_S=180`, `PI3_ABBA=1`), 23.5 minutes: 3 minutes of 8-request blocks first (41
blocks, the last at 218 tok/s), then four rounds in the order with, without / without, with / without, with / with,
without, each arm on a fresh engine, the GPU weights deciding. tok/s per round and the mean:

| | with the draft model | without | ratio |
| --- | --- | --- | --- |
| 1 request (4 x 128 tokens) | 51.8, 53.6, 55.2, 55.7: **54.1** | 45.0, 43.7, 43.5, 44.3: 44.1 | **1.23x** |
| 16 requests one after another, new prompts | 48.3, 49.8, 48.6, 48.3: **48.8** | 40.6, 40.0, 41.3, 41.7: 40.9 | **1.19x** |
| 8 at once | 261.4 | 263.8 | 0.99x |
| 32 at once | 598.1 | 598.1 | 1.00x |
| chat arrivals | 341.9 | 342.2 | 1.00x |
| mixed arrivals | 89.5 | 89.7 | 1.00x |

1,910-2,009 drafts per round, 74-76 % accepted; 49 of 50 facts with and without it, 49 of 50 fact answers token for
token the same. Read: with the draft model one request on a T4 makes 1.23x the tokens per second and a stream of new
requests one at a time 1.19x, in every one of the four pairs (+15 % to +28 %), whichever arm ran first; from 8 requests
on the same as without it (it rests beyond two). DM2 ships: the rate check without the catch-up, PROBE 25, and
`ironmule serve` naming the draft model on a GPU.

## 2026-11-17 KG3: what a GPU step with many requests pays for

The owner chose a kernel project for more tokens per second at 8-32 requests on a GPU (BACKLOG PI3). First where the
time goes. From the PAD2 run: a serving step of 20 sequences cost 54 ms of llama.cpp's decode against about 59 ms in
all (the engine's own Python about 5 ms), and 20 tokens of one sequence cost 30 ms at startup. Kaggle T4,
`PI3_MODE=span` at bba69b0, 7 minutes: plain decode steps (median of 24) of n sequences with 200 tokens each, their
cells low in a fresh cache, high after 60 kept long prompts, and after clearing the cache, with and without
defragmentation, two rounds. ms per step (the four runs' range):

| sequences | cells low | cells high | cleared |
| --- | --- | --- | --- |
| 8 | 49-66 | 62-64 | 61-65 |
| 20 | 39-44 | 46.2-46.7 | 43.4-44.4 |
| 32 | 47-55 | 57-61 | 54-60 |

Defragmentation changed nothing. 8 sequences cost more than 20 (8 tokens use llama.cpp's vector kernels, 9 and more
its tensor cores; in serving PAD1 fills 4-8 to 10). Read: cells high in the cache cost about 7 % at 20-32 sequences;
the larger part is that 20 sequences of 200 tokens cost 43.5 ms where 20 tokens of one cost 30. In this llama.cpp
(4227c9b) a GPU step with more than one query token runs the `mma_f16` flash-attention kernel over every cell up to
the span with the mask, with no skip of masked blocks, so each request's token also reads every other request's
cells. Across 120,000 logged T4 serving steps, steps of 20-32 rows cost about 50 ms up to 2-3k attended tokens and
72-83 ms beyond. Next: one KV stream per request (each token reads only its own cells), measured against the pool
without a rebuild (`PI3_MODE=streams`).

`PI3_MODE=streams` at 6d578e6, 12.5 minutes, each arm on a fresh engine, two rounds in reversed order, the GPU Pilot
deciding: the shared pool (16 x 2,048 cells), the pool without speculation, and one KV stream per request (32 x 1,024
cells, the engine's per-sequence mode) without speculation. tok/s, mean of the two rounds:

| | pool | pool, no speculation | one stream per request, no speculation |
| --- | --- | --- | --- |
| 8 requests, ~420-token prompts | **82.4** | 60.0 | 57.1 |
| 20 requests, ~420-token prompts | 60.4 | 55.0 | **79.6** |
| 32 requests, ~420-token prompts | 42.0 | 39.6 | **73.4** |
| 32 short requests at once | 301.4 | 308.5 | **564.3** (first token 0.44 against 0.71 s) |
| chat arrivals | **305.6** | 306.8 | 148.6 |

49 of 50 facts in every arm. Read: with one stream per request a token reads only its own cells, and 32 requests at
once make 1.75-1.87x the pool's tokens per second; with requests arriving it makes half. The likely reason is llama.cpp's
split of a call with one KV stream per sequence: sequences with different token counts in one call (a new prompt beside
running requests, or uneven drafts) go into a pass per count. The engine now gives a new prompt its own call and every
stream the same number of drafts in that mode (the pool is unchanged); 8 of 8 answers on this CPU the same as the
pool's with requests arriving mid-run. (The prompt budget of 128 the GPU Pilot holds lets in one 420-token prompt per
step, which is why those blocks are slow in every arm.)

KG3 v2 at 9cbd5a2 (prompts in their own call, equal drafts per stream; `PI3_STREAMS_V=2`), 19.4 minutes: two
minutes of warm-up, four rounds (pool, streams / streams, pool / streams, pool / pool, streams), one stream per request
with 32 x 2,048 cells and speculation. tok/s, mean of four rounds, streams against the pool: 8 requests of ~420-token
prompts 63.3 against 82.6 (0.77x), 20 requests 80.2 against 73.9 (1.08x), 32 requests 75.1 against 52.2 (1.44x), 32
short requests at once 473 against 348 (1.36x), mixed arrivals 88.3 against 79.8 (1.11x, first token 2.4 against 5.6
s), chat arrivals 154 against 320 (0.48x); 49 of 50 facts either way. The logged steps show why chat lost: with streams
a step of 32 rows cost 46 ms but one of 10 rows 209 ms and of 5 rows 103 ms. llama.cpp keeps a call over KV streams in
one pass only while its sequence ids run consecutively (`split_equal(..., sequential=true)`); once a request ends, the
running ones leave gaps and every step splits into a pass per run. The engine now fills such a gap with placeholder
rows for the free id (the BOS token past what its stream holds, no logits, removed after the step) and gives a new
request the lowest free id unless a kept prefix of 64 tokens or more is elsewhere; on this CPU 8 of 8 answers with
requests arriving mid-run are the pool's.

The first T4 run of that (at db6130f) stopped after its first arm: a new request that took the free id in the middle
was prefilled in its own call in the same step, after the placeholder for that id had been planned at position 0, and
llama.cpp refused the row ("inconsistent sequence positions"). The placeholders are now planned right before the
step's call, after its prompt calls, at the position llama.cpp reports for the stream (`llama_memory_seq_pos_max`);
the stub test now refuses rows as llama.cpp does and fails on the earlier code. On this CPU, with a request taking
the free id between two running ones: 4 of 5 answers token for token the pool's, the fifth "The Rhine" against
"Rhine" in its fifteenth token (a step of a different width rounds differently, as PAD1's do on a GPU).

KG3 v3 at 63e6e13 (the same design as v2), 16 minutes, complete. tok/s, mean of four rounds, one stream per request
against the pool (each round's numbers within a few per cent of each other):

| | one stream per request | shared pool | ratio |
| --- | --- | --- | --- |
| 8 requests, ~420-token prompts | 67.7 | **84.3** | 0.80x |
| 20 requests, ~420-token prompts | **89.4** | 75.7 | **1.18x** |
| 32 requests, ~420-token prompts | **92.4** | 54.5 | **1.70x** |
| 32 short requests at once | **567.8** (first token 0.72 s) | 385.6 (0.60 s) | **1.47x** |
| chat arrivals | **354.1** (first token 0.07 s) | 332.9 (0.11 s) | **1.06x** |
| mixed arrivals | **129.6** (first token 2.04 s) | 85.0 (5.25 s) | **1.53x** |

49 of 50 facts either way; 47 of the 50 fact answers token for token the pool's (a step of a different width rounds
differently). A step of 32 streams cost 44 ms and no step split any more. Read: one KV stream per request is 1.18-1.70x
the pool from 20 requests on and 1.53x with documents among arriving chats, 1.06x for chats alone; the pool stays ahead
at 8 requests, where PAD1 fills a step to 10 rows (the tensor cores), which needs the one pool. Next: the same
filling for streams (every stream verifies the same number of guesses), then streams as the GPU default.

PAD3 and the check at 70ece6b, 18.6 minutes (the same design, 4 and 8 requests and 8 short ones at once added).
tok/s, mean of four rounds, one stream per request against the pool:

| | one stream per request | shared pool | ratio |
| --- | --- | --- | --- |
| 4 requests, ~420-token prompts | 68.5 | 69.8 | 0.98x |
| 8 requests, ~420-token prompts | **81.6** | 78.2 | 1.04x |
| 8 short requests at once | **234.6** (first token 0.17 s) | 194.4 (0.15 s) | **1.21x** |
| 20 requests | **88.7** | 69.1 | **1.28x** |
| 32 requests | **89.6** | 50.4 | **1.78x** |
| 32 short requests at once | **545.8** (first token 0.73 s) | 343.3 (0.65 s) | **1.59x** |
| chat arrivals | **343.9** (first token 0.07 s) | 319.4 (0.15 s) | 1.08x |
| mixed arrivals | **123.6** (first token 2.07 s) | 80.0 (6.47 s) | **1.54x** |

About 2,300 PAD3 guesses per round; 49 of 50 facts either way, 49 of 50 fact answers token for token the pool's. Read:
with PAD3 one stream per request is at least level with the pool everywhere measured (4 requests inside the spread)
and 1.28-1.78x from 20 requests on; the first token of a block of requests comes 0.02-0.08 s later (its prompts run
in their own calls). So on a GPU `ironmule serve` now gates this setting (flash attention, one KV stream per request)
beside the pool's and serves with it where it passes; `IRONMULE_GGML_STREAMS=0` keeps the pool. The serve path itself
was not run on a GPU here; the engine was, through the harness.

## 2026-11-17 KG3 end to end: `ironmule serve` on a T4, and SEQ1's width broken since PI1

`lab/pi3/kaggle_serve.py` at 758ec73 (a first try stopped at its first start: the harness had copied MG2's build where
its libraries could not find each other), Kaggle T4, Qwen3-4B Q4_K_M, the repository installed, `ironmule setup`,
four starts of `ironmule serve --gguf` (streams, pool, pool, streams), chat requests through `/v1/chat/completions`
(128 tokens), 15 minutes. tok/s for 1 / 8 / 32 requests at once: streams 45.6 / 243.9 / 260.6 and 47.4 / 244.8 /
267.0; pool 45.4 / 266.0 / 433.1 and 42.8 / 259.7 / 426.6; 49 of 50 facts in every start. So the served streams
were 0.61x the pool at 32 requests. `/health` showed why: every start served 8 sequences, "the KV size could not be
read; 8 sequences as before", so the streams took 8 requests at once and the pool its cap of 16. SEQ1's KV-size probe
opens an engine of 256 cells, and since PI1 an engine opens the Pilot, whose cost measurement decodes past 256 tokens:
the probe failed on every machine and every server since then served 8 sequences. Fixed: SEQ1's children run without
the Pilot, an engine of fewer than 512 cells does not open it, and `ironmule serve` keeps the pool where the streams
would get fewer than 16 sequences. On this CPU (Qwen3-0.6B Q8_0, the streams' settings) SEQ1 now measures 8 / 16 / 32
sequences at 179 / 286 / 319 tok/s and chooses 32.

Again on the T4 at 639de29 (SEQ1 fixed), 9 minutes, the same design. The streams' starts measured 8 / 16 / 32
sequences and served 32; the pool's starts (llama.cpp's default setting, which the gate kept on this T4) reported "the
width measurement failed; 8 sequences as before" and served 8 sequences with a cap of 16 (that child's error was not
recorded; on this CPU the same measurement with the default setting works). tok/s, mean of two starts each:

| `ironmule serve` | one stream per request (32) | shared pool (8, cap 16) | ratio |
| --- | --- | --- | --- |
| 1 request | 46.3 | 43.6 | 1.06x |
| 8 requests at once | 238.3 | **260.0** | 0.92x |
| 32 requests at once | **518.4** | 422.2 | **1.23x** |

49 of 50 facts in every start. Read: through the server the streams default makes 32 requests 1.23x what the pool
serves today and 8 requests 0.92x; one request the same. The pool here has 16,384 cells against 32,768 in the harness,
so its steps read fewer cells (the harness's pool at 32 short requests: 343-386 tok/s). Open: the pool's width
measurement with llama.cpp's default setting on a GPU, and the streams' 8-request step through the server.

## 2026-11-17 KG4: where a GPU step of 8-32 requests goes, and a Q4_K tensor-core kernel for 1-32 tokens

Owner's choice (2026-11-17): the kernel project for more tokens per second at 8 and 32 requests.

Probe (`lab/kg4/kaggle_prof.py` at 43c15e0, Kaggle T4, Qwen3-4B Q4_K_M, the engine as `ironmule serve` runs it on a
GPU: one KV stream per request, 32 sequences, speculation off, 2.6 minutes). A step of one token per request, ms (tok/s):
1 request 18.1 (55), 8 requests 49.3 (162), 16 requests 30.9 (518), 32 requests 46.1 (695) at context 300; at context
1,000 52.7 / 37.3 / 60.9 ms for 8 / 16 / 32. Logits for every row or for one row: the same within noise (the copy and
the argmax on the host cost about 3 ms at 32 rows, hidden behind the GPU). CUPTI kernel profile, GPU busy 92-98 % of
the wall time: at 8 rows llama.cpp's `mul_mat_vec_q<Q4_K, 8>` takes 41.7 of 57.4 ms (so 8 rows cost more than 16, which
the engine's padding works around); at 32 rows `mul_mat_q` takes 20.7 ms on Q4_K, 6.6 on Q6_K and 2.2 in stream-k
fix-ups, flash attention 10.5 ms (context 300). Q4_K at 32 tokens reads its weights at about 97 GB/s of the T4's 320.

`lab/kg4/kmma.cu` v1 (at 0514e0f, `lab/kg4/kaggle_kmma.py`, 23 minutes): Q4_K x 8-bit activations on Turing's tensor
cores (`mma.sync m8n8k16 s8`), activations in fragment order staged in shared memory, the weights read once per row;
its layout emulated in numpy first (exact against plain dequantisation). Against `ggml_mul_mat` on the same data,
all Q4_K matmuls of one step weighted by how often the model has each shape, the faster of the two per shape:

| tokens | llama.cpp | with kmma v1 | kmma error / llama.cpp's (float64) |
| --- | --- | --- | --- |
| 1 | 9.89 ms | 9.42 | 5.2e-3 / 5.2e-3 |
| 8 | 29.13 ms | **11.36** | 5.4e-3 / 5.4e-3 |
| 16 | 16.44 ms | 13.80 | 5.4e-3 / 1.2e-2 |
| 24 | 17.60 ms | 15.83 | 5.4e-3 / 1.2e-2 |
| 32 | 20.11 ms | 17.44 | 5.4e-3 / 1.2e-2 |

Read: correct everywhere and half llama.cpp's error from 16 tokens on. At 8 tokens 2.6x; at 16-32 tokens 8-16 %, the
2560 x 1024 shape 2.5x, the large ones even. The kernel reads 160-170 GB/s at 1-8 tokens (each 144-byte block was
loaded and then computed, a barrier per block) and 87-112 GB/s at 32, where turning every sub-block's int32 into
float (a quarter-rate instruction on Turing) costs about as much as the reads. v2: the next block's weights loaded
while the current one is computed, activations staged 2-8 blocks per barrier, their scales as half2 (as llama.cpp's
q8_1), and int32 to float through an exact integer-and-float add. `ironmule/kernel_gen.py` (KG_VERSION 3) tunes it
beside the dp4a and MQ1 kernels and serves up to 32 tokens through the kg1 hook; the engine measures 16 / 24 / 32 at
startup for 9-32. Next: the end-to-end run (`lab/kg4/kaggle_e2e.py`).

End to end (`lab/kg4/kaggle_e2e.py` at b147c66, Kaggle T4, KG2's llama.cpp build with the kg1 hook, 8.6 minutes): the
library tuned in 189 s (160 entries; at 8 tokens the tensor-core kernel won every shape, at 1 token the dp4a ones of
KG2), the engine (one KV stream per request, 32 sequences, padding and speculation as shipped, Pilot off) with the
library ("kg", the engine's own choice: it kept 1-8, 16, 24 and 32) and with its mask at 0 ("off"), alternating, two
rounds. Q4_K matmuls of one step in isolation, llama.cpp (v1 run) against the v2 entries: 29.1 / 16.4 / 17.6 / 20.1 ms
against 11.0 / 11.8 / 13.6 / 14.7 at 8 / 16 / 24 / 32 tokens. In the engine:

| | kg | off | ratio |
| --- | --- | --- | --- |
| step, 8 requests (ctx 300 / 1,000) | 29.3 / 33.2 ms | 58.5 / 60.5 ms | 2.0x / 1.8x |
| step, 16 requests | 32.0 / 39.4 ms | 34.0 / 40.4 ms | 1.06x / 1.03x |
| step, 32 requests | 49.1 / 60.5 ms | 50.2 / 63.4 ms | 1.02x / 1.05x |
| block, 1 request, 128 tokens | 57.8 tok/s | 45.1 | 1.28x |
| block, 8 requests | **280.3** | 250.6 | **1.12x** |
| block, 32 requests | **641.7** | 602.2 | **1.07x** |

Facts 49 of 50 either way, 48 of the 50 answers token for token the same. Read: shipped (the engine keeps the library
only where its own startup measurement is at least 3 % faster). The raw 8-request step halves, but the engine already
padded 8 rows to a cheaper count, so blocks of 8 gain 1.12x; at 32 requests the isolated kernels would save 5.4 ms of
a 50 ms step and the engine sees 1-3 ms: unexplained so far (clock under sustained load, the extra quantize and
memset launches per matmul, or attention and Q6_K growing their share), the next profile's question. Against the
library shipped before (KG2: 1-8 tokens) the new part is 8-32 requests; one request is KG2's gain.

Profile (`lab/kg4/kaggle_prof2.py` at e822e46, T4, 4.5 minutes; the engine's steps of one token per request, context
300, the library on for every count or its mask at 0, CUPTI over 8 steps). Steps: 8 requests 27.0 against 53.8 ms, 32
requests 44.8 against 47.5 ms (2.0x and 1.06x). Per step at 32 requests: the Q4_K matmuls with their activation
quantization 18.2 ms through the library against 21.9 through llama.cpp (`mul_mat_q` 19.4, stream-k fix-ups 1.7,
quantization 0.8), so 3.7 ms of the 5.4 the isolated kernels promised arrive: the library's quantization costs 1.5 ms
against llama.cpp's 0.8, and the kernels run about 12 % slower inside the step than alone. The rest of the 32-request
step is not Q4_K: flash attention 10.5 ms, Q6_K 6.6 ms (`mul_mat_q`), the logits' copy to the host 1.6 ms, norms,
rope and the like about 3 ms; the GPU is busy 91 % of the wall time either way. At 8 requests llama.cpp's Q6_K kernel
(`mul_mat_vec_q<Q6_K, 8>`) takes 8-12 ms of the step. Next: the same tensor-core kernel for Q6_K (its weights, 0.7 GB,
could be read in about 2.4 ms) and a cheaper activation quantization.

Q6_K on the tensor cores (KG_VERSION 4, at fc13ca2, `lab/kg4/kaggle_e2e.py` as above, 9.7 minutes; the layout emulated
in numpy first, exact). The 210-byte Q6_K blocks are read with 2-byte loads, every 16-weight chunk of the tensor cores
lies inside one scale group (the activations in a second lane order), and the two chunks of a 32-value group are
scaled in int32. Against llama.cpp's Q6_K matmuls of one step (the KG4 v1 run): 5.61 against 7.30 ms at 8 tokens (the
output matrix 2.76 against 3.90 ms), but 5.61 against 3.97 at 1 token and 6.60 / 8.11 / 8.51 against 5.25 / 5.83 / 6.45
at 16 / 24 / 32, where llama.cpp's own tensor-core kernel is better; error 5.2-5.4e-3 against float64 on every
variant. In the engine (the library's one mask then served Q4_K and Q6_K together, so the engine kept 1-8 and 16 and
dropped 24 and 32 for both): blocks of 8 requests 322.7 tok/s (the run before, Q4_K alone: 280.3), 32 requests 631.4
against 630.2 without the library, 1 request 56.4 against 46.0; 49 of 50 facts either way and 49 of the 50 answers
token for token the same. The off arm here kept the padding measured with the library on, so its 8-request blocks
(141.9) are not the engine's own (250.6 in the run before). Fixed since: Q6_K has its own mask and the engine keeps
it only for the token counts where Q4_K and Q6_K together beat Q4_K alone and the step without the library; the
harness measures each arm's own padding.

Confirmed at 5972eac (T4, 9.7 minutes, each arm on its own padding table): the engine kept the library's Q4_K kernels
for 1-8, 16, 24 and 32 tokens and its Q6_K kernels for 3 and 5-8 (Q4_K and Q6_K together 23.3 against 27.0 ms at 8
tokens, 41.4 against 36.5 at 32). Blocks of 128 tokens, mean of two rounds: 1 request 56.3 against 41.2 tok/s
(1.37x), **8 requests 310.4 against 249.2 (1.25x)**, 32 requests 626.9 against 602.2 (1.04x); steps of one token per
request at context 300: 26.4 against 60.8 ms at 8 (unpadded), 32.8 against 34.5 at 16, 49.4 against 50.7 at 32. 49 of 50
facts either way, 48 of the 50 answers token for token the same.

## 2026-11-17 PI4 (not run): would a GPU Pilot trained anew on the KG4-era costs decide better?

After KG4 the T4's step costs changed (8 rows no longer dearer than 16, one row 17-19 ms, 8 / 16 / 32 rows 1.35 / 1.63
/ 2.38 of it, 1k attended tokens about 0.028 of it with one KV stream per request). Before spending GPU quota on a new
training from scratch, the dream world was given exactly these costs for every GPU server (v8, private, CPU only, no
quota), with the prompt budget ignored as the engine does since PB1. 1,024 dreamed servers, 120 s of traffic each:
engine defaults 10,932 tokens, 825 request-seconds of waiting, first token 3.26 s; the shipped GPU weights 11,047 /
823 / 3.18 s; drafts off 10,684 / 749 / 3.08 s; a cap of 16 10,036 / 1,019 / 3.74 s; a cap of 8 8,643 / 1,607 / 5.21 s.
Read: on such a GPU the decisions that are left (the cap, the draft) are already at their best with the shipped
weights; a new training could gain about 1-2 %, under the T4's own spread between runs. The owner chose not to train
(2026-11-17); the GPU weights stay.

## 2026-11-17 PB1: the GPU Pilot's prompt budget with one KV stream per request

Another session read low tokens per second for bursts of medium prompts on the T4 and suspected the GPU Pilot's prompt
budget (128 tokens a step) of costing 4-5x. `lab/pi3/kaggle_gpu_probe.py` (`PI3_MODE=budget`) at 5abba8d, Kaggle T4,
Qwen3-4B Q4_K_M, the shipped GPU engine (one KV stream per request, PAD3), 120 s warm-up, two rounds, 9.9 minutes.
Arms: the GPU Pilot, the Pilot off (every waiting prompt that fits), a fixed budget of 512 (cap 32). Workloads: blocks
of 8 / 20 / 32 medium prompts (about 400 tokens, a one-sentence answer asked, at most 128), 32 short chats, mixed arrivals (chats and documents), chats arriving.
tok/s, round 1 / round 2:

| Workload | Pilot | Pilot off | budget 512 |
| --- | --- | --- | --- |
| 8 medium | 88.1 / 81.8 | **89.6 / 84.3** | 84.0 / 80.9 |
| 20 medium | 95.2 / 86.9 | **98.7 / 92.9** | 93.5 / 87.1 |
| 32 medium | 96.4 / 89.4 | **102.7 / 98.3** | 96.2 / 88.6 |
| 32 chats | 591.8 / 570.8 | **610.5 / 591.3** | 604.7 / 599.0 |
| mixed arrivals | 118.5 / 162.6 | 121.7 / 158.0 | 120.0 / 161.6 |
| chats arriving | 366.2 / 318.0 | 365.0 / 318.1 | 353.9 / 319.4 |

49 of 50 facts in every arm. The suspicion is refuted: the medium blocks are slow in tokens per second because their
answers are short and the prompts dominate, for every arm alike. The budget itself cost 2-9 % on the blocks and gained
nothing on arrivals. Shipped: with one KV stream per request on a GPU each prompt already gets its own call, so the
engine no longer holds the Pilot's prompt budget there (as the "Pilot off" arm); the shared pool and the CPU keep it.
`IRONMULE_GGML_PROMPT_BUDGET` still sets one by hand.

Confirmed on the T4 at a1ac392 (the change merged), the same harness and design, 9.6 minutes. The "pilot" arm now runs
the shipped path; the "budget 512" arm, a fixed decision passed as a Pilot, now also has its budget ignored, so it
differs from the Pilot only in its fixed cap of 32. tok/s, round 1 / round 2:

| Workload | Pilot (shipped) | Pilot off | budget 512 (ignored) |
| --- | --- | --- | --- |
| 8 medium | 90.0 / 83.3 | 86.7 / 81.8 | 85.1 / 86.8 |
| 20 medium | 97.9 / 91.8 | 97.3 / 91.5 | 94.6 / 97.2 |
| 32 medium | 102.3 / 95.8 | 102.4 / 96.4 | 102.3 / 103.5 |
| 32 chats | 602.9 / 571.6 | 596.9 / 571.6 | 591.3 / 592.2 |
| mixed arrivals | 119.3 / 156.5 | 119.2 / 160.5 | 115.0 / 160.8 |
| chats arriving | 349.2 / 318.6 | 354.8 / 321.8 | 352.6 / 318.7 |

49 of 50 facts in every arm. The Pilot now equals the Pilot-off engine on the blocks (32 medium: 102.3 against 102.4,
before the change 96.4 against 102.7), first token with mixed arrivals 2.29 / 2.02 s against 2.41 / 2.02 s.

## 2026-11-15 ST1: per-step Python that no longer grows with the context (tokens identical)

Owner's plan (2026-11-15): algorithms first, then language, then kernels; what runs per token must not grow with the
context. Three changes, each with a test against the old implementation on random inputs:

- prompt lookup: `speculation.NgramIndex` per request (the last start of every 2- and 3-gram, updated by the new
  tokens) instead of `draft()` scanning the whole context every step; the prompt is indexed once per request;
- the shared pool's longest common prefix: a token trie (`ggml_engine._PrefixTrie`, ties to the earliest sequence as
  before) instead of comparing the prompt with every held sequence; `_common` compares 64 tokens per slice in C;
- the engine no longer builds `ids + tokens` per request and step for drafting, SP4 and the pool's sync.

`lab/st1/bench.py` on the 4-vCPU Xeon (Python 3.13), microseconds:

| context tokens | draft() scan | NgramIndex | the old ids + tokens copy |
| --- | --- | --- | --- |
| 512 | 154 | 0.76 | 2.3 |
| 2,048 | 646 | 0.83 | 9.2 |
| 8,192 | 2,662 | 0.78 | 35.6 |
| 32,768 | 10,474 | 0.77 | 173 |

| held sequences x tokens | old scan (token loop) | scan with the slice compare | trie |
| --- | --- | --- | --- |
| 8 x 2,048 | 429 | 72 | 58 |
| 32 x 2,048 | 1,776 | 297 | 61 |
| 64 x 4,096 | 7,066 | 1,156 | 122 |

Tokens: the old and the new engine gave the same tokens for 8 of 8 prompts on Qwen3-4B Q8_0 (shared pool and
per-sequence caches; the draft counts differ run to run for both, as the step policy prices steps by measured time).
End to end through the HTTP API (`lab/cmp/run_all.sh`, burst-sys = requests sharing a system prompt, same state, so
the same settings), tok/s, medians of 3 blocks:

| | burst-sys 8 | burst-sys 32 | one request | facts |
| --- | --- | --- | --- | --- |
| llama-server (stock, -np 32) | 21.3 | 28.5 | 8.8 | 49 / 50 |
| IronMule before | 47.4 | 74.5 | 9.86 | 49 / 50 |
| IronMule ST1 | 50.2 | 76.2 | 9.5 | 49 / 50 |

On this CPU a step costs 100-130 ms, so the saved milliseconds are within the spread at these contexts; they matter
where steps are short (a T4 step is 19-28 ms, where a 32,768-token scan cost 10 ms per request) and contexts long.
The first run of this comparison was not like for like: the new engine's fresh start chose a float32 KV cache on
tuning noise (scores 25.9 against 24.6 at a 64-token context) and served 61 / 7.05 tok/s; the autotune now ranks f32
KV first only 8 % ahead (`rank_settings`, ENGINE_VERSION 5).

## 2026-11-15 ST2 (CPU): is decode bound by memory bandwidth?

`lab/st2/cpu_bw.py` on the 4-vCPU Xeon (Sapphire Rapids: AMX, AVX512-VNNI), Qwen3-4B as Q8_0 (4.28 GB) and Q4_K_M
(2.50 GB), one decode step of 1 or 8 rows at a 64-token context, median of 10; "GB/s" is the weight bytes a step reads
over its time. The machine's memory: 14.7 / 30.2 / 33.5 GB/s read with 1 / 2 / 4 processes (numpy sum, 512 MB each).

| threads | Q8_0 1 row tok/s (GB/s) | Q8_0 8 rows | Q8_0 ROW1 off, 1 / 8 rows | Q4_K_M 1 row (GB/s) | Q4_K_M 8 rows |
| --- | --- | --- | --- | --- | --- |
| 1 | 2.84 (12.2) | 19.5 | 2.71 / 12.9 | 2.48 (6.2) | 10.3 |
| 2 | 5.88 (25.2) | 35.8 | 5.28 / 23.7 | 4.70 (11.7) | 19.1 |
| 3 | 8.42 (36.0) | 57.3 | 7.01 / 34.1 | 6.26 (15.6) | 26.9 |
| 4 | 9.50 (40.6) | 63.1 | 9.21 / 44.5 | 7.24 (18.1) | 33.5 |

Read: one request with Q8_0 is memory bound: at 4 threads it reads 40 GB/s, above what the numpy probe reached, and
the fourth thread adds only 13 % (ROW1's AMX kernels change nothing there: 9.50 against 9.21). Q4_K_M moves 58 % of
the bytes and is slower (7.24 tok/s): it is bound by its decoding (18 GB/s, still rising with threads), not by memory.
With 8 rows compute decides (ROW1 1.42x). So for one request the lever is fewer bytes at Q8_0's compute speed: a 4-bit
weight read at 40 GB/s would allow up to about 16 tok/s; llama.cpp's Q4_K kernels on this CPU reach 7.2. A 4-bit
format changes the answers and goes through the quality gate. Not more SIMD for Q8_0's one-row case.

## 2026-11-15 ST2 (GPU): MQ1, Q4_K repacked for warp streaming, on a T4

`lab/mq1/kaggle_mq1.py` at f2128a9, Kaggle T4 (SG1 v2's llama.cpp build for llama.cpp's own kernels), Qwen3-4B
Q4_K_M. MQ1 (`lab/mq1/mq1.cu`): the Marlin principle (arXiv 2408.11743) as far as a Turing GPU allows (no cp.async):
the Q4_K quants reordered once so that lane j of a warp reads sub-block j's 16 bytes (512 contiguous bytes per warp
and iteration), the same 4.5 bits a weight, the block headers beside them, float32 activations as they are. The
repacking decodes to exactly the weights gguf-py's dequantize gives (max difference 0.0, checked locally). Rule fixed
before the data: on to an end-to-end run only if one request's step would be at least 15 % shorter.

| Q4_K shape (K x N, count) | llama.cpp us (GB/s), 1 token | MQ1 best us (GB/s) | variant W/R/U |
| --- | --- | --- | --- |
| 2560 x 1024 (54) | 24.6 (60) | **16.1** (91) | 4/4/2 |
| 2560 x 4096 (36) | 62.8 (94) | **39.4** (150) | 4/4/1 |
| 2560 x 9728 (72) | 103.0 (136) | **77.2** (182) | 4/4/1 |
| 4096 x 2560 (36) | **29.7** (199) | 35.6 (166) | 4/4/1 |
| 9728 x 2560 (18) | **62.4** (225) | 77.5 (181) | 4/4/1 |

Errors against float64: MQ1 2.4-3.1e-7, llama.cpp 4.8-5.5e-3. Q6_K (llama.cpp only): 4.06 ms a token, the output
matrix 2.07 ms of it. At 2 and 4 tokens MQ1 is 0.3-0.7x llama.cpp (float32 arithmetic per row). All Q4_K matmuls of
one token: llama.cpp 13.19 ms, the faster of the two per shape 10.04 ms. The engine's step was not measured on this
GPU (its probe printed nothing; llama-server did not start at the end, which stopped the run); with the 18.7 ms one
request's step measured on other T4 sessions (KG1 v3, SG1) the projection is 18.7 to 15.5 ms, +20 %; with this
session's slower llama.cpp matmuls (13.2 + 4.1 ms of matmuls alone) it is about +16-18 %. llama.cpp's own times differ
between T4 sessions by up to 1.8x on one shape (2560 x 4096: 34.5 us in KG1 v2, 62.8 us here), so only an
end-to-end run on one session decides. By the rule: on to the end-to-end run, MQ1 for one token only.

## 2026-11-15 KG2 (ST2): the generated kernel library end to end on a T4, one request 1.27x

Kaggle T4, `lab/kg1/kaggle_e2e.py` at the KG2 commit: llama.cpp 4227c9b built with gr1 and the kg1 hook (57 min),
`ironmule/kernel_gen.py` tuned 288 `__dp4a` variants and 18 MQ1 variants on the five Q4_K shapes of Qwen3-4B Q4_K_M
(137 s) and built a 40-entry library, then each arm at 1 / 2 / 4 / 8 requests (128 tokens, one warm-up block and 3
blocks, greedy, SP4 off), two alternating passes. Rule fixed before the data (ST2): one request at least 15 % faster.

| tok/s, mean of 2 passes | llama-server | engine (pool + PAD1) | engine + library | engine, PAD1 off | engine + library, PAD1 off |
| --- | --- | --- | --- | --- | --- |
| 1 request | 46.6 | 44.9 | **57.0** | 44.5 | 57.0 |
| 2 requests | 79.2 | 80.5 | **92.7** | 77.7 | 93.9 |
| 4 requests | 102.5 | 143.4 | **153.0** | 104.7 | 139.8 |
| 8 requests | 127.1 | 272.4 | **277.1** | 132.6 | 203.0 |

The engine's own measurement at startup, one sequence: a step of 1 / 2 / 4 / 8 tokens 16.6 / 18.7 / 27.9 / 36.4 ms
with the library and 18.7 / 22.9 / 36.0 / 55.9 ms without; it kept the library for every count from 1 to 8. Facts 49
of 50 with and without it; the 50 fact answers token for token the same at one request, 47 of 50 at eight. Read:
the rule holds (1.27x the engine without the library, 1.22x llama-server, for one request on one T4), so the server
now tunes and loads the library on a GPU by itself (`ironmule serve --gguf`, cached per GPU, nvcc and model shapes;
the gate runs with it and is keyed by it; IRONMULE_KG=0 turns it off). The gain comes from the `__dp4a` variants:
MQ1 was correct (2.4-3.9e-7 against float64) but 7-22 % slower than the best of them on every shape (2560 x 1024:
14.3 against 11.7 us; 9728 x 2560: 73.7 against 68.5), so no MQ1 kernel entered the library. With PAD1 off the
library alone gives 1.53x at 8 requests; with PAD1 the two overlap (9-16-token steps use llama.cpp's tensor cores).
vLLM AWQ on a T4 (MG2 v6): 63.7 / 419 / 861 tok/s at 1 / 8 / 32 requests, still ahead.

## 2026-11-15 PI1: the Pilot trained from scratch on Kaggle (world v4), shipped for its stability

The same recipe as the CPU run before it (world v4, the warm start from the teacher that knows the dream's true load,
then PPO), from random weights, on Kaggle: two T4 GPUs, one seed each (20, 21), 8,192 dreamed servers, 200 PPO
iterations, 49 minutes (private kernel `ironmule-pilot-train` v3; the world and the recipe stay private).

| | reward (dream, v4) | tokens | wait s | real readings: idle / 25 / 50 / 75 / 100 % |
| --- | --- | --- | --- | --- |
| shipped before (v4, CPU, seed 10) | -1407.7 | 52,253 | 13,119 | 4 / 3 / 3 / 3 / 3 |
| Kaggle seed 20 | -1428.8 | 52,654 | 13,250 | 4 / 3 / 3 / 3 / 3 |
| **Kaggle seed 21** | -1418.5 | **52,828** | 13,159 | 4 / 3 / 3 / 3 / 3 |

On the real machine (4-vCPU Xeon, Qwen3-4B Q8_0, `lab/pi1/real.py`, 64 tokens), the two alternating twice, tok/s for
1 / 8 requests, with the threads each ended on:

| foreign load | Kaggle seed 21 (a, b) | shipped before (a, b) |
| --- | --- | --- |
| none | 9.13 / 63.7 (4), 9.11 / 62.6 (4) | 9.35 / 64.3 (4), 9.45 / 61.0 (4) |
| one busy process | 7.12 / 49.3 (3), 7.40 / 49.2 (3) | 7.34 / 49.3 (3), **4.19 / 36.0 (2)** |
| one process busy half of every 20 ms | 7.15 / 50.2 (3), 7.27 / 51.1 (3) | 7.19 / 51.7 (3), **5.84 / 39.6 (4)** |

Read: in the dream the two are within noise (seed 21 1.1 % more tokens, 0.3 % more waiting). On the machine the
weights before chose differently in their second pass on readings near a boundary (2 threads beside a busy process,
whose reading came out 1.07 / 0.96; 4 beside a half-busy one read as 0.18 / 0.29), and lost 20-43 % there; seed 21 chose
3 both times. Seed 21 replaces them as `ironmule/pilot_weights.npz`: the same speed where both chose alike (idle 9.1
against 9.4 for one request at the same 4 threads, within the runs' spread), and the same choice in both passes.
Beside two busy processes (16-token answers, one block) seed 21 chose 2 threads: 5.04 / 26.0 tok/s for 1 / 8 requests
(the defaults: 0.19 / 1.46 in the run of the weights before).

### 2026-11-18 — Local Pilot thread-weight replay on Linux CPU

One functional run used SmolLM2-135M-Instruct Q4_K_M, three sequences of 512 tokens and plain greedy decode on a
shared Linux runner. The real low-load criterion excluded this runner (2.55 foreign cores at observation). For
this smoke only, its load sensor was held at zero to exercise the probes. Starting from an 80-token filler
context, 1, 2 and 3 threads each returned the same eight generated tokens. A separate 12-token request also
matched before and after replay. The search comparison retained its baseline and installed no weight. Default-on
use, live throughput and first-token latency still need representative A/B measurements under natural traffic.
This was a functional check. The pass and rollback paths also have deterministic unit fixtures.

### 2026-11-18 — AG10: a real HTTP server through two changes in prompt length

Linux runner (AMD EPYC 9V74, cgroup quota 4 CPUs), SmolLM2-135M-Instruct Q4_K_M, model SHA-256
`2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`, patched CPU llama.cpp 4227c9b.
Both servers used the same default numeric settings and an initial width of 8. Pilot, shared KV and speculation
were off in both to isolate AG10. One warmup, then 48 requests each for short chats, document prompts, short chats
again (mean prompt tokens 50, 1,085, 52). The output limit was 16. Synthetic record numbers varied; the eight
capital questions repeated. Each 4.5 s gap between waves allowed the real AG10 idle loop to run. The throughput
below counts reported output tokens per active wave second; p95 is time from HTTP request to first content.

| Concurrent | Phase | Agent / fixed tok/s | Agent / fixed p95 first token (s) |
| ---: | --- | ---: | ---: |
| 8 | short | 85.56 / 59.75 | 0.67 / 1.22 |
| 8 | documents | 4.72 / 3.33 | 15.75 / 21.62 |
| 8 | short again | 88.27 / 57.01 | 0.61 / 1.11 |
| 16 | short | 97.53 / 80.50 | 1.17 / 1.45 |
| 16 | documents | 4.20 / 4.80 | 40.47 / 28.72 |
| 16 | short again | 45.85 / 84.68 | 3.21 / 1.33 |

At 8, the agent kept w8 in all 13 decisions. Another CPU job overlapped the fixed arm; the ratios do not measure
a benefit from learning. At 16, fixed ran first, then agent with the same width calibration. The quality gate
revision changed between these two startups and both chose the same default options. The run had one sample
per arm. The agent served w8 through the first document wave, switched to w64 after request 65, and served two
document waves and the first two returning short waves there. Its trial requires 64 further completions
(`2 * WINDOW`) before it can judge a reversal. It reverted after request 129, and served the last short wave at
w8. With 16-way traffic, warm-up included, that is the earliest possible evaluation of this trial. While the
dream predicted a gain, the measured document and returning phases had lower throughput and higher p95 latency.
A candidate for a future experiment is an earlier live regression check at a load change. The run does not isolate
the cost of width alone; the normal agent and fixed serving paths also differ in admission capacity.

At 16, all 144 paired streamed texts matched by SHA-256 (143/144 at 8). Neither arm returned bare city names.
Checking the timed output hashes against the correct full-sentence answers verified 138/144 in every arm.
Four separate replay samples confirmed the format, e.g. "The capital of France is Paris." At 16, all six
remaining document answers were replayed and matched their recorded hashes. They described Austria without
naming Vienna before reaching the token limit. These repeated questions do not establish general model quality.

To repeat after exporting the bindings and library path printed by `tools/build_ggml.py`, use fresh result directories:

```sh
python lab/ag10/run_pair.py "$GGUF" run-8 --requests 48 --width 8 --lines 96 --idle 4.5
python lab/ag10/run_pair.py "$GGUF" run-16 --requests 48 --width 16 --lines 96 --idle 4.5 \
  --first fixed --gate-cache run-8/fixed-state/ggml-gate
```

## 2026-11-18 Historical MLX adapter trial and T4 preparation

On Linux CPU, SmolLM2-135M-Instruct was expanded to dense float32 from the MLX 8-bit snapshot at revision
`0f0d9b8218915bc34d401e1a340b8c049d300d5e`. With one OpenBLAS thread, four rank-four LoRA updates on
synthetic examples and fusion took 3.81 seconds. Frozen challenger, incumbent and repeated incumbent each
scored 12/18 on the fresh QG1 v3 challenge (seed 4314256273567495177): 4/6 arithmetic, 2/6 extraction and
6/6 facts. The candidate failed the required improvement, so no revision was promoted and the later perplexity
test was skipped. Earlier strict-format grading gave 0/18 on a different challenge; inspection found correct
answers expressed as complete sentences. The v3 grading rule was revised after that observation. Other CPU tests
overlapped the v3 run, so its measured answer latencies are unsuitable for a speed claim. The owner subsequently
confirmed that learning applies to hardware execution. The independent QG1 checks now assess execution choices
with a fixed language-model checkpoint.

The experimental T4 attention kernel, its probe and the patched upstream translation unit compiled locally
for SM75 with CUDA 12.6. Numerical execution on a physical T4, the complete step comparison and the HTTP
comparison remain open. The [KG5 run package](../lab/kg5/README.md) caps a combined job at ten minutes of
workload time and records intermediate results on rejection or timeout.


### 2026-11-18 — From-scratch hardware model, two concurrent decodes

On the same Linux CPU and SmolLM2-135M-Instruct Q4_K_M, two simultaneous requests produced nine observations
in the same 64-token context band. The load sensor read approximately three foreign cores. This probe used its
unmodified readings. Two paired eight-step decode probes with two sequences each produced 16 matching tokens per
pair. One CPU thread took 0.858 and 0.756 of two threads' times. These were search observations from a shared
runner: they created eleven coefficients from zero in the local model database. No serving weight was qualified by
these two comparisons. The restart, learning from losses, hardware transfer of suggestions, local qualification and
rollback paths also have deterministic tests across multiple concurrency and foreign-load regimes.

### 2026-11-18 — Earlier AG10 withdrawal and recovery after a failed live switch

Two further pairs used the HTTP transition protocol above on the same 4-vCPU EPYC runner and SmolLM2-135M GGUF.
Each arm began at w8, with fresh agent state and the same cached width measurements. Each wave had 16 requests.
The new withdrawal compares worker busy periods with similar prompt and output lengths, request counts and
computed prompt tokens. One window must contain at least eight completions; worker first-token time starts at
admission. The final guard also bins the median inter-arrival spacing. A slower candidate withdraws if it misses
85 % of incumbent throughput or exceeds 125 % of its mean first-token time. Up to the last three matched windows
per configuration are compared by median; these observations can withdraw or block a candidate, not qualify one.

| Arm order and change | Phase | Agent / fixed output tok/s | Agent / fixed p95 HTTP first-token time (s) |
| --- | --- | ---: | ---: |
| Agent first, early withdrawal only | short | 93.67 / 73.98 | 1.25 / 1.51 |
| | documents | 3.77 / 4.56 | 40.14 / 30.84 |
| | short again | 15.19 / 75.54 | 12.17 / 1.48 |
| Fixed first, early withdrawal and fresh-traffic recovery | short | 79.64 / 89.23 | 1.42 / 1.32 |
| | documents | 3.68 / 4.23 | 42.13 / 32.97 |
| | short again | 50.77 / 78.68 | 2.17 / 1.54 |

In both pairs, the agent switched from w8 to w64 after 65 requests and reverted after 81 (16 new completions,
previously 64). In the first pair the w64 document window delivered 0.729x the w8 window's worker throughput
and 1.421x its mean worker first-token time. The old dream still proposed w32 after 97 requests and w64 after
129. Both trials reverted after a single returning-chat wave, with a high cost to those waves.

The final guard holds the recovered incumbent until at least 64 fresh completions in consecutive windows match the
current request mix. The next trial must qualify on those fresh arrivals. The second pair saw a 0.684x worker
throughput ratio and 1.268x worker first-token ratio on the w64 document trial. The remaining document wave stayed
at w8, then the mix changed, restarting the evidence count. All three returning-chat waves stayed at w8 (16, 32, 48
matching completions). Each pair had 143/144 identical streamed responses, and 138/144 correct factual answers on
both arms. The quicker recovery and absence of further switches were observed in the real server. The final
adaptive arm was slower end to end than the fixed arm in all three phases; the test has one sample per arm.

A synthetic replay with two seeds and 12 windows per phase gave agent/fixed throughput ratios of
1.000 / 1.195 / 0.897 and 1.000 / 1.177 / 0.858 for short/document/short traffic. This simulator supplies
step costs and arrivals but no request-level completion timestamps. It exercises the existing dream decisions;
the real withdrawal was checked above. Deterministic tests also cover a permanent move to singleton requests
(64 new completions unlock a fresh dream), a continually alternating mix (512 new completions expire the hold),
and an idle tick without new arrivals.

### 2026-11-18 — Short repeated prompts on the preferred GGUF stream

During a subsequent CPU test with SmolLM2-135M-Instruct Q4_K_M, a repeated 16-token prompt reused zero tokens
from its preferred KV stream. The 64-token threshold for moving a request to a different stream was also being
applied to the stream the scheduler had already chosen. After limiting that threshold to stream changes, the
same request reused 15 prompt tokens and produced the same output as the fresh request. The HTTP timings above
precede this change. Its end-to-end speed impact has not been measured.

### 2026-11-18 — GGUF sequence widths on Runpod, including the cost of a load transition

The [portable width experiment](../lab/portable_gpu/README.md) compares one and four sequence
slots on the same GGUF with greedy decoding. Each workload has a separate calibration and
holdout prompt set, two repetitions per width, alternating arm order, and cleared KV between
batches. One or four requests arrive together. Throughput counts generated tokens over engine
wall time. First-token latency is the median across requests, then the median across repetitions.
The GPU must execute a device-local arithmetic graph and the loader must confirm every model
layer was offloaded. A comparison qualifies only when both widths copy every expected first
word and generate identical full token sequences. The six-token answer limit and synthetic
copy task bound the scope of the results.

| GPU, model and held-out workload | Width 1 output tok/s | Width 4 output tok/s | Width 1 first token | Width 4 first token |
| --- | ---: | ---: | ---: | ---: |
| A100 SXM 80 GB, SmolLM2-135M, four 32-token requests | 250.74 | 391.56 | 44.53 ms | 21.99 ms |
| A100 SXM 80 GB, Qwen2.5-0.5B, four 256-token requests | 168.57 | 261.05 | 72.39 ms | 36.70 ms |
| H100 80 GB, Qwen3-4B, four 32-token requests | 164.15 | 288.93 | 65.91 ms | 27.03 ms |
| H100 80 GB, Qwen3-4B, four 1,024-token requests | 49.71 | 51.95 | 276.11 ms | 248.86 ms |

On the H100, Qwen3-4B served a fresh short request, a burst of four 1,024-token requests,
then another short request. The calibration rule selected widths 1, 4, 1. Each switch rebuilt
the native context and warmed it while the new wave waited. Both trials returned identical,
correct answers. The two fixed-width runs each took 551 ms. The two switching runs took
650 and 648 ms. Median first-token latency on the returning short request rose from about
11 ms to 63 ms. These measurements include reconfiguration at arrival. An idle server may
absorb some rebuild time when the next request arrives later.

The two arms use IronMule's own GGUF engine with the same pinned llama.cpp kernel build.
These measurements quantify the effect of sequence width inside that engine. Stock HTTP
serving and vLLM require their own end-to-end comparisons.

A second H100 experiment exercised the controller itself, with measured context creation
and release times on Qwen3-4B. The two policies received the same 47 calibration requests
before 54 fresh requests per arm, including sustained concurrency after the document burst.
The harness called the real idle decision between waves and charged the decision and any
physical rebuild to arriving requests. This was a single ordered comparison.
The original policy switched once and delivered 125.21 tokens/s with a median first-token
latency of 188.86 ms. The cost-aware challenger stayed at width 1 and delivered 103.49
tokens/s with 268.46 ms median first-token latency. Both policies produced the same token
IDs and stop reasons and copied all 54 answers correctly. The challenger lost 17.35% in
throughput on this trace. Its short-horizon estimate missed the subsequent sustained
traffic. The original policy remains the serving default.

**32B models.** The same experiment used two monolithic Q4_K_M files on the A100 SXM
80 GB and RTX 6000 Ada 48 GB. Both models loaded all 65 layers
on each tested device. The following rows are held-out medians for four simultaneous
requests. First-token measurements follow the same per-request timing boundary.

| Model, GPU | Input tokens per request | Width 1 → 4, output tok/s | Width 1 → 4, first token | Quality |
| --- | ---: | ---: | ---: | --- |
| Qwen3-32B, A100 SXM | 32 | 33.81 → 51.34 | 324.56 → 145.51 ms | Exact, correct |
| Qwen3-32B, A100 SXM | 1,024 | 5.67 → 5.74 | 2,519.53 → 2,406.09 ms | Exact, correct |
| Qwen3-32B, RTX 6000 Ada | 32 | 34.61 → 68.52 | 302.97 → 97.19 ms | Exact, correct |
| Qwen3-32B, RTX 6000 Ada | 1,024 | 7.73 → 8.18 | 1,796.81 → 1,649.01 ms | Later tokens differed; excluded |
| Qwen2.5-32B-Instruct, A100 SXM | 32 | 33.92 → 52.30 | 322.76 → 141.39 ms | Exact, correct |
| Qwen2.5-32B-Instruct, A100 SXM | 1,024 | 5.90 → 6.06 | 2,420.54 → 2,281.51 ms | Exact, correct |
| Qwen2.5-32B-Instruct, RTX 6000 Ada | 32 | 34.54 → 68.22 | 304.42 → 98.36 ms | Exact, correct |
| Qwen2.5-32B-Instruct, RTX 6000 Ada | 1,024 | 8.04 → 8.62 | 1,721.66 → 1,560.91 ms | Exact, correct |

All four calibrations selected width 4 for four short requests. Qwen3-32B on A100
selected width 1 for four document requests. On RTX 6000 Ada, calibration selected 4
for the same long shape but generated-token agreement failed on fresh targets. A device
or model name alone would have missed that behavior.

**Coverage and learning.** Twenty-one completed comparisons covered 20 GPU/GGUF combinations
on A40, A100 SXM, H100, L40S, RTX 4090 and RTX 6000 Ada. The nine models ranged from
SmolLM2-135M through Qwen2.5-32B-Instruct and Qwen3-32B. Repeated H100/Qwen3-4B
measurements count as separate runs. Of 168 paired workload measurements, 83
calibration pairs entered the fits, 81 holdout pairs passed quality and four pairs
were rejected. For the GPU-type transfer test, 16 folds had both an eligible source
GPU and target data. On 61 quality-matched target pairs the log-ratio mean absolute
error was 0.068 for throughput and 0.099 for first-token latency. Predicting equal
costs gave 0.224 and 0.326, respectively. Blind transfer selected the wider setting on
three additional holdout cases whose outputs failed the quality gate. Local remeasurement
remains part of the serving path.

### 2026-11-18: GGUF chat template rendering on the CPU

The HTTP chat path compiled its Jinja template on each request. Reusing a compiled template
for the same model keeps request messages, template variables and output separate. Seven
paired batches each rendered 24 distinct requests per arm, alternating which version went
first. Each request produced the same rendered string in both versions. Median warm time
per render fell from 11.400 to 0.024 ms for the Qwen3-32B template and from 1.568 to
0.010 ms for SmolLM2-135M on the Linux cloud worker. These times cover prompt rendering
alone. End-to-end throughput and time to first visible token are measured through the
HTTP servers in the [comparison workflow](COMPARE.md).

### 2026-11-18: Qwen3-0.6B on two EPYC vCPUs against upstream llama-server

On two pinned virtual cores of an AMD EPYC 9V74 cloud worker, a frozen checkout
(`1223ae5`) served Qwen3-0.6B Q4_K_M through the normal agent and a separate stock
llama-server built from upstream `4227c9b`. All six starts verified the same GGUF,
input token IDs and CPU placement. The timed workload combined short requests and
document summaries with an eight-token output limit and 512 context tokens. A
separate 18-question holdout at each load and repeat allowed up to 32 output tokens.
Three paired repetitions at each load alternated which server went first.

| Clients | IronMule output tok/s | llama-server output tok/s | IronMule p95 TTFT | llama-server p95 TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.67 | 3.69 | 2,954 ms | 3,962 ms |
| 4 | 4.95 | 3.52 | 6,014 ms | 8,463 ms |

The table gives the median of the three per-round measurements. IronMule delivered
higher throughput in all six pairs. At one client, its p95 first-token time regressed
22.4% in the first round. Across the 108 scored answers IronMule scored 13 and stock
scored 10. At four clients in round two, IronMule missed one answer that stock got right.
Some reference rounds scored zero in an entire category. The comparison therefore
did not qualify. The hardware controller found no concurrent performance deficit
requiring its local admission experiment. The initial gate took 1,302 seconds in a
separate startup. Once cached, the complete six-server comparison took 297 seconds.
[Redacted measurement and per-question scores](../evidence/comparison/qwen3-06b-cpu-frozen-20261118.json)

### 2026-11-18: repeated GGUF verification during startup

The GGUF serving path obtains a content revision, binds quality results to the file and
binds batch-width results to the file. In one process it can reuse the SHA-256 of a
large regular file while its device, inode, size, modification and change times agree.
The initial scan checks the opened descriptor and the named file before accepting its
digest. Each new process performs its own verification.

Five alternating paired runs on the Linux cloud CPU read the 484,220,320-byte
Qwen3-0.6B Q4_K_M GGUF from a warm OS file cache. Three consecutive identity checks
took 1.044 s in the preceding implementation versus 0.360 s with one cold process-level
verification followed by two lookups. Every check returned the pinned model SHA-256.
This measurement covers file verification alone.

### 2026-11-18: Qwen3-0.6B on NVIDIA L40S against llama.cpp and vLLM

All three HTTP servers ran sequentially on the same 48 GB L40S with the same Q4_K_M
GGUF and offline Hugging Face tokenizer. The stock binary was built from llama.cpp
`4227c9b`. IronMule used upstream CUDA GGML kernels with its own agent and scheduler.
vLLM 0.11.0 used its normal GGUF serving configuration. All nine server starts verified
placement and the rendered token IDs. The 27 cells covered 1, 8 and 32 simultaneous
clients, three rotated repetitions and a 32-token output limit. Values are medians
of the three observations per engine and load.

| Clients | IronMule tok/s | llama.cpp tok/s | vLLM tok/s | p95 first visible token, IronMule / llama.cpp / vLLM |
| ---: | ---: | ---: | ---: | --- |
| 1 | 376.1 | 371.6 | 314.4 | 20.2 / 18.0 / 45.7 ms |
| 8 | 928.7 | 716.8 | 772.2 | 93.2 / 83.8 / 198.6 ms |
| 32 | 1,247.6 | 1,123.7 | 1,285.1 | 392.4 / 329.3 / 566.0 ms |

IronMule's throughput led at one and eight clients. vLLM led at 32. At 32 clients
the total holdout questions answered correctly across rounds were 7/54 (IronMule),
11/54 (llama.cpp) and 8/54 (vLLM). Some reference categories registered zero correct
answers. Both competitor verdicts failed the acceptance criteria. The controller
selected a local experiment targeting first-token latency at 32 clients, then
deferred it because it could not reproduce the serving worker's native configuration.
[Redacted per-cell measurements and verdicts](../evidence/comparison/qwen3-06b-l40s-20261118.json)

### 2026-11-18: Qwen3-32B on NVIDIA L40S, identical GGUF

The same physical L40S hosted each production HTTP server in turn. The models, token
IDs, 2,048-token context, generation cap, request order within a cell and device
placement were verified in each arm. Each concurrency was measured in three rotations.
The default vLLM 0.11.0 GGUF backend was used. Each server produced 162 graded answers
across the nine cells. Every answer was correct under this short-answer protocol.

| Clients | IronMule output tok/s | llama.cpp output tok/s | vLLM GGUF output tok/s | p95 first visible token, IronMule / llama.cpp / vLLM |
| ---: | ---: | ---: | ---: | --- |
| 1 | 38.11 | 28.07 | 15.28 | 206 / 227 / 1,872 ms |
| 8 | 112.32 | 67.96 | 25.30 | 1,016 / 1,107 / 8,168 ms |
| 32 | 174.46 | 130.42 | 27.22 | 3,957 / 4,527 / 32,720 ms |

Values are medians. In each of the nine individual cells against each reference,
IronMule exceeded the 3% throughput margin, preserved request rate and quality and
had no higher p95 time to first visible token. The controller found no verified
concurrent deficit at these loads. The result applies to the bounded Q4_K_M GGUF
protocol; AWQ serving uses a different artifact and kernel path.
[Full report and per-question scores](../evidence/comparison/qwen3-32b-l40s-20261118.json)

### 2026-11-18: Qwen3-0.6B on GeForce RTX 4090

IronMule, stock llama.cpp `4227c9b` and vLLM 0.11.0 each served the same Q4_K_M
file on one RTX 4090. Each server completed nine cells with verified device placement
and rendered input IDs. The load and quality protocol matched the L40S small-model
test. The table reports medians over the three repetitions.

| Clients | IronMule output tok/s | llama.cpp output tok/s | vLLM GGUF output tok/s | p95 first visible token, IronMule / llama.cpp / vLLM |
| ---: | ---: | ---: | ---: | --- |
| 1 | 392.13 | 378.08 | 295.56 | 24.6 / 22.1 / 58.3 ms |
| 8 | 907.21 | 660.76 | 733.68 | 109.4 / 86.6 / 220.4 ms |
| 32 | 1,176.00 | 853.03 | 1,188.59 | 425.0 / 333.6 / 646.8 ms |

IronMule answered 27/162 short questions correctly, stock llama.cpp 26/162, and
vLLM 25/162. Some answers previously correct on the reference were lost, and some
reference categories scored zero. The comparison missed the acceptance criteria
against both reference servers. [Server measurements](../evidence/comparison/qwen3-06b-rtx4090-20261118.json)

In a separate on-device replay, IronMule selected the first-token latency gap against
llama.cpp at 32 clients and tested a 33-token prefill budget. Four alternating
candidate/incumbent pairs produced identical completions, with 128/128 graded answers
correct on both sides of this scheduling holdout. The candidate improved p95 first-token
time by 11.7%, 8.7%, 15.7% and 2.5%. Its throughput gains were 6.7%, 6.8%, 9.5% and
0.7%. The last pair missed the required 3% gain. IronMule recorded the trial and
retained its previous setting. [Autonomous holdout](../evidence/comparison/qwen3-06b-rtx4090-holdout-20261118.json)

### 2026-11-18: Qwen3-32B GGUF and native AWQ on one L40S

This second test measured two independently deployable quantizations on one physical
48 GB GPU. IronMule used Qwen3-32B Q4_K_M GGUF. vLLM 0.11.0 used the official
Qwen3-32B-AWQ checkpoint and resolved AWQMarlin with float16. Both received identical
rendered token IDs and followed the same performance and short-answer protocol.
All nine verified pairs matched on output lengths and stop reasons. Each server solved
162/162 graded short answers.

| Clients | IronMule GGUF output tok/s | vLLM AWQ output tok/s | IronMule p95 first visible token | vLLM p95 first visible token |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 37.91 | 32.92 | 221 ms | 203 ms |
| 8 | 107.36 | 143.24 | 1,056 ms | 905 ms |
| 32 | 165.02 | 225.11 | 4,258 ms | 3,462 ms |

Values are medians of three alternating repetitions. IronMule led in tokens/s at a single
client. The native vLLM deployment led in tokens/s at 8 and 32 clients and had a lower
median p95 time to first visible token at all three loads. The ratios describe complete
deployment configurations, including differences in weight representation and kernels.
This report is external evaluation data. [Per-round measurements and paired comparisons](../evidence/comparison/qwen3-32b-l40s-native-awq-20261118.json)

The distribution of first-token latency also matters. At 32 clients the median request
received its first visible token in 0.95 s with IronMule and 2.33 s with vLLM AWQ.
IronMule's p95 was 4.26 s and vLLM's was 3.46 s. All 32 answers finished in 6.21 s
and 4.55 s respectively. Each figure is the median of three repetitions. IronMule's
first-token latency deficit appeared in the slow end of the distribution. Distinguishing
queuing, prompt processing and token generation requires timings inside the server.

### 2026-11-18: own-traffic admission learning on an AMD EPYC CPU

The production IronMule server at `268911b` served SmolLM2-135M Q4_K_M with
`--agent on` on two CPU cores. The isolated product Python had no vLLM installation.
Neither comparison server was available on its executable search path. Ten waves of
four real HTTP requests produced 40/40 responses and 320 output tokens. From five
recurring native workload observations the idle worker selected a prompt admission
budget of 84 tokens. The driving client supplied requests and watched the service.

Across four alternating, held-out pairs the candidate delivered 4.7%, 11.5%, 7.6%
and 12.8% higher throughput with lower p95 first-token times in each pair. Both
settings returned 16/16 correct copy answers. The third pair differed on its full
output tokens or stop reasons, so IronMule retained the incumbent and recorded the
attempt. The whole run took 61.7 seconds with the existing native qualification
cache. [Product provenance, request counts, incumbent and candidate](../evidence/self-admission/smollm2-135m-cpu-20261118.json)

### 2026-11-18: own-traffic admission learning on a GeForce RTX 4090

The unmodified production server at `268911b` served Qwen3-0.6B Q4_K_M on an
independently verified physical RTX 4090. The isolated interpreter and executable
search path excluded vLLM and llama-server. Ten bursts of four HTTP requests
produced 40 responses and 320 output tokens. The 64-sequence, 2,048-token context
profile recorded nine own workload observations. The worker deferred the experiment.
No candidate/incumbent pairs or new rules were recorded. This run captured GPU
placement and the decision. The exact reason was absent from this first export.
[RTX 4090, 2,048-token profile](../evidence/self-admission/qwen3-06b-rtx4090-deferred-20261118.json)

### 2026-11-18: measuring standalone GGUF prompt processing

IronMule can process a prompt in its own native call when it cannot share the current
batch. The previous step observer timed the combined batch and missed those separate
calls. This hid prompt-processing work from the controller's cost model. The observer
now records each prompt chunk when it finishes. It also classifies placeholder rows
between active GPU streams as decode work.

On a two-thread AMD EPYC CPU, SmolLM2-135M Q4_K_M served short, long and short prompt
waves at concurrency 8 and 32. The six waves totaled 120 requests. An independent hook
counted 114 native decode calls in each run. The old observer recorded 18. The fixed
observer recorded all 114, including the 96 standalone calls that processed 4,223
prompt tokens. All 360 generated tokens and all stop reasons matched between revisions.
The experiment verifies measurement coverage. Its timings apply to this CPU workload.
[Paired measurements](../evidence/runtime/smollm2-prefill-observer-cpu.json) · [Reproduction script](../lab/portable_gpu/prefill_observer_probe.py)

### 2026-11-18: Qwen3-32B prefill observations and controller decisions on an L40S

Both engine revisions ran Qwen3-32B Q4_K_M on the same 48 GB NVIDIA L40S with all
65 layers on CUDA. At 8 and 32 concurrent requests, an independent hook counted 114
native calls across six waves. The previous observer recorded 18. The current observer
recorded all 114, including 96 standalone calls that processed 4,223 prompt tokens.
All 120 requests produced identical output tokens and stop reasons. An additional
eight-request wave exercised gaps between GPU streams. Each of two affected calls
had seven decode rows, including three placeholders that the old observer counted as
prompt tokens. [GPU placement and call counts](../evidence/runtime/qwen3-32b-l40s-prefill-observer.json)

On the same GPU, four fresh instances of the production width controller served two pairs
of native replays in alternating revision order. Each instance learned from 48 warmup
requests, then served 96 held-out copy tasks in short and document bursts. Both revisions
used the same calibration of widths 8 and 32 measured on that GPU. The harness called
the controller between waves and included that decision time in the receiving wave.
Each wave allowed up to three output tokens. This measures a different workload from
the 32-output-token HTTP server benchmark above.

The additional observations increased the number of live samples per instance from
108 to 240. In the final decision of each replay the controller estimated width 32 could
deliver 3.17% and 4.18% higher throughput after the fix. The lower bounds of those
estimates were 2.22% and 2.91%. Both fell below its 3% switching threshold, and every
instance served at width 8 throughout. The previous revision delivered 33.760 output
tokens/s over the held-out waves and the current revision 33.746. Each revision solved
192/192 copy tasks, with identical output tokens and stops across the 12 paired waves.
The controller fitted its cost parameters in memory during each replay. The measured
controller probe is available at commit `2dce04c`.
[Controller decisions and paired timings](../evidence/runtime/qwen3-32b-prefill-controller-l40s.json) · [Reproduction script](../lab/portable_gpu/controller_pair.py)

### 2026-11-18: repeating the GPU tests with Qwen3-0.6B on an A40

An NVIDIA A40 ran Qwen3-0.6B Q4_K_M with all 29 layers on CUDA. The same six waves
again produced 114 native calls. The old observer saw 18 and the revised observer saw
114. All 360 output tokens and stop reasons matched across the revisions. Both calls
that bridged gaps between GPU streams counted all seven rows as decode work after the
fix. [A40 placement and native call counts](../evidence/runtime/qwen3-06b-a40-prefill-observer.json)

Each controller instance accumulated 240 live samples after the fix, up from 108. All
four instances retained width 8. Before and after the fix, each revision solved all
192 held-out copy tasks. Output tokens and stops matched in all 12 paired waves.
Pooled throughput decreased from 195.56 to 192.49 output tokens/s (1.57%) on this
workload. In the first paired repetition it went from 195.03 to 192.27 and in the
second from 196.10 to 192.71. For the document bursts the median per-wave p95
first-token time increased from 492.0 to 498.5 ms. These measurements cover two
repetitions of a short-output workload. The model and the GPU both differ from the
L40S experiment. [A40 controller decisions and paired timings](../evidence/runtime/qwen3-06b-prefill-controller-a40.json)

### 2026-11-18: GGUF admission with a long answer and a waiting burst

The HTTP scheduler used to start a new group after its 32nd lifetime member, even when
31 members had already finished and the native engine had free sequences. IronMule now
allows up to one additional group-width of waiting requests to run beside the last
member. Only requests already waiting when the group drops to its last member qualify.
The concurrent width stays at most 32. The group retains at most 32 requests' maximum
output-token allowance (262,144 tokens). The worker also hands an oversized initial
GGUF group to the native pending queue, which fills only available sequences.

On an AMD EPYC CPU, the public HTTP test started one long answer and sent 31 requests
with varying prompt lengths and output limits. After eight short answers finished it
sent another seven. Fresh workers used the same SmolLM2-135M Q4_K_M, eight sequences,
2,048-token context, two inference threads and checked standard GGUF settings. Each
cell delivered 39 requests and 161 output tokens. Other jobs shared the host quota.

| Fresh worker pair | Baseline / final tok/s | Baseline / final last-wave p95 first visible text | Last-wave requests finished before the long answer |
| --- | --- | --- | --- |
| Final then baseline | 44.89 / 46.51 | 1.905 / 1.716 s | 0 / 7 |
| Baseline then final | 39.26 / 50.34 | 2.430 / 1.465 s | 0 / 7 |

36 and 38 of the 39 response texts matched their paired baseline byte for byte.
The prompts exercise timing and carry no semantic score. A separate late-arrival test
waited for all 31 short HTTP responses before sending the seven. Both revisions put
the seven in a new group, as intended. The long answers ended at different token
counts in that pair. A worker-level test with 16 initial requests verified that all
eight waiting rows finished before the long row in both candidate runs, against zero
at baseline. All four worker runs generated 97 tokens over 57 steps. Their total
wall times varied in both directions, and 15 of 16 token streams matched.

An earlier unrestricted refill produced 53.76 and 60.10 tok/s against 72.42 and 73.74
at baseline in an equal-token test with different cache histories. Waiting for the
last member improved the early-burst trials, but doing so for newly arriving requests
still lost throughput in both late-arrival trials on fresh workers. These observations
led to the final backlog restriction. The measurements cover this CPU configuration.
[All trials, source identities and group counts](../evidence/runtime/gguf-tail-refill-cpu.json) · [HTTP workload](../lab/ag10/http_refill.py) · [Worker workload](../lab/ag10/worker_refill.py)

### Controller training, forecasts and a completed width trial

Two REINFORCE runs each used 32,000 simulated training episodes. Both policies were
evaluated on 384 held-out episodes. Increasing the scheduling head from 14 to 30
weights reduced the learned policy's simulated spike cost by 6.01% and increased its
mean time to first token from 8.32 to 11.15 seconds. The larger head remains experimental.
[Dispatch policy](../evidence/runtime/rl4-h9-holdout.json) · [Width policy](../evidence/runtime/rl6-h9-width-holdout.json)

On 576 held-out SmolLM2-135M CPU requests, conditioning the controller's dream on
previous workload shapes reduced mean absolute log2 prediction error from 1.009692
to 0.976098. In a follow-on live test the controller selected eight slots, served 64
requests and reverted to four after 94 native step observations. Including the cost
of switching, those two trial blocks ran at 32.21 output tokens/s. Fixed widths four
and eight served them at 93.11 and 68.05. All arms answered all 64 copy requests
correctly. On the subsequent 384 requests the controller retained width four. Each
arm answered 383 correctly.
[Workload, checkpoints and raw results](../training/README.md#serving-the-proposed-width-and-testing-its-rollback)

### 2026-11-18: held-out tool-result conversations beside document jobs

The paired Qwen3-32B deployment runner can now replay a small mixed trace after
its standard timings. The trace starts two document extractions, then interleaves
eight short lookups and four two-turn agent conversations when the first visible
document output arrives. A second turn follows its actual first response and
replays a canonical tool-call history with a user-role text envelope containing
the tool result. Each deployment uses the same inputs regardless of what its
first reply said. The harness grades the first command, the final returned
value and the completed two-turn workflow. It also checks every document's
ordered extraction and every short lookup.

On a local 135M SmolLM2 GGUF with two CPU threads, the functional probe verified
native prompt lengths and streamed all 18 responses in 7.25 s. All eight short
lookups began while a document was running. None of the 18 responses met the
strict output contract. One first turn produced the requested command followed
by extra prose, and its second turn repeated the command rather than the route.
The local run establishes client behavior and carries no GPU comparison.
[Synthetic responses, stops, class timings and prompt digest](../evidence/runtime/heldout-mixed-smollm2-cpu.json) · [Paired and local invocation](../lab/portable_gpu/README.md)

### Qwen3-32B HTTP latency under load on the L40S

One new round served the same tokenized performance and factual requests as the
earlier native vLLM AWQ deployment test. All verified IronMule cells used Q4_K_M
and 32 separate KV streams. The vLLM values below come from the corresponding
seed and round on an earlier L40S allocation. Each timed response generated 32
tokens. Each load level also passed all 18 factual checks.

| Concurrent clients | IronMule output tok/s | Earlier vLLM AWQ tok/s | IronMule / vLLM p95 first visible text (ms) | IronMule p95 queue / dispatch to first token (ms) |
|---:|---:|---:|---:|---:|
| 1 | 37.74 | 32.91 | 240 / 203 | 1 / 235 |
| 8 | 113.52 | 143.29 | 1,148 / 905 | 10 / 1,128 |
| 32 | 161.13 | 224.34 | 4,406 / 3,506 | 41 / 4,320 |

The queue and worker percentiles describe separate distributions. At 32 clients,
the worker's dispatch-to-first interval dominates the delay. The grouped-prompt
deployment selected a shared KV pool during startup and produced zero verified
grouped measurements. The shared-pool trial ended with a runtime error before
it completed prompt verification. Neither arm qualified for selection.
[Server timings and attempted configurations](../evidence/comparison/qwen3-32b-l40s-prefill-http.json) · [Verified IronMule cells](../evidence/runtime/qwen3-32b-l40s-prefill-selection.json) · [Archived matched requests and vLLM results](../evidence/comparison/qwen3-32b-l40s-native-awq-20261118.json)

### Qwen3-32B CUDA kernels on a second L40S

With all 65 layers on the GPU, three matched native-engine rounds at each width
compared the stock kernel, the selected KG4 tensor-core layout and a cuBLAS
path for large Q4_K/Q6_K prefill matrices. Each arm used the same pinned Q4_K_M
weights. CUDA graphs were disabled so per-wave counters could confirm dispatch.
The engine processed alternating short and document prompts with 32 output tokens.
The native timings exclude HTTP transport and production scheduling.

| Native path | 8 clients, median output tok/s | 32 clients, median output tok/s | Correct factual answers |
|---|---:|---:|---:|
| Stock | 94.04 | 168.28 | 18/18 |
| KG4 | 106.54 | 165.60 | 18/18 |
| Large-prompt cuBLAS | 76.80 | 121.46 | 18/18 |

KG4 increased throughput by 13.38% at eight clients and reduced it by 1.59% at 32
(medians of paired ratios). The predeclared rule for one global configuration
required a gain at one width and no loss at the other. Both candidates therefore
ended at the native screening stage. In a separate probe using the original CUDA
wheel, two stock runs agreed. Grouped processing changed one of eight short
continuations and three of the 32 mixed requests. All four cold 444-token prompts
matched in an isolated run and shared a single 1,776-row native call.
[Native timings, dispatch counts and quality results](../evidence/runtime/qwen3-32b-l40s-kernel-screen.json)

### Follow-up for the Qwen3-32B L40S kernel

The earlier native screen already enabled KG4 only for Q4_K matrix products with
six, seven or eight input rows. Its local probe measured 41.36, 41.73 and
42.16 ms for those steps, against 47.51, 55.56 and 56.41 ms on stock. A
32-request wave still made 384 KG4 submissions at each of those three row
counts. A typical eight-request wave made 384, 384 and 10,752, respectively.
These counts motivated a separate test of the request load surrounding each
matrix product. [Original native screen](../evidence/runtime/qwen3-32b-l40s-kernel-screen.json)

The experimental selector remeasures those three row counts on the target L40S.
It retains a row count only if its median step time improves by at least 3%.
It enables the resulting mask while the current group has six to eight active
and pending requests. If the group ever exceeds eight, stock kernels handle
its remaining requests through the last straggler. A new group can reactivate
the mask on the resident model. A change in the measured KV settings or
sequence capacity also returns dispatch to stock. Q6_K stays on stock.

The opt-in trial uses a pinned kernel and disabled CUDA graphs. Its native arms
bracket the candidate with stock runs on held-out eight- and 32-request waves.
The trial records native submissions, first-token latencies, answers and
teacher-forced loss at each enabled width. A native pass unlocks the same
bracketing comparison through the HTTP service, which checks the serving
worker's own layer placement. [Native study](../lab/kg4/scoped_native.py) · [HTTP study](../lab/kg4/scoped_http.py)

### 2026-11-19: Qwen3-32B on an A100 SXM4 80 GB against vLLM AWQ (PK1, PK2, W4R)

Machine: RunPod secure cloud, one NVIDIA A100-SXM4-80GB (driver 595.112, CUDA 12.8 toolkit), 16 vCPU.
Model: Qwen3-32B Q4_K_M GGUF (pinned, 19.76 GB) for IronMule; Qwen3-32B-AWQ (pinned) for vLLM 0.11.0, which
resolved `awq_marlin`, float16, chunked prefill 2048, CUDA graphs. Workload: `compare.performance_prompts`
(half 33-token, half 444-token prompts), 32 output tokens, greedy; 8 requests one after another at 1 client,
8 at once at 8 clients, 32 at once at 32 clients; two repeats (`lab/pk1/http_bench.py`).

vLLM AWQ over HTTP: 51.8 / 182.6 / 271.8 tok/s at 1 / 8 / 32 clients, p95 first token 208 / 873 / 3,045 ms,
18/18 facts at every width ([results](../lab/pk1/results/a100-vllm-awq.jsonl)).

Where IronMule lost (CUPTI kernel traces through `lab/pk1/profile_engine.py`; ncu counters are locked in the
container): stock llama.cpp `4227c9b` on this GPU prefills at 1,150-1,230 tok/s (MMQ) and decodes 23.5 / 76.6 /
61 ms per step at 1 / 8 / 32 sequences, about 0.3-0.8 TB/s of the 1.6 TB/s a plain read stream reaches here.

What was changed, all in the engine and chosen on the machine:
- PK1, packed prefill: every prompt that starts in a step goes into one native call in ascending sequence order,
  so llama.cpp splits it into few rectangular micro-batches; micro-batch up to 8192 rows (`IRONMULE_GGML_UBATCH`).
- PK2 (`native/ggml_patches/pk2`): prompt matmuls from a row threshold on through dequantization + cuBLAS with
  fp32 accumulation. The engine times MMQ against cuBLAS on a packed burst at start and keeps the faster threshold
  if the teacher-forced likelihood stays within 1.005: on this A100 2.05-2.26x a burst, likelihood ratio 1.0007.
  Prefill 2,618 tok/s at 2048-row micro-batches, 2,953 at 8192 (the per-micro-batch Q4_K dequantization fell from
  430 to 112 ms of 2.4 s); the cuBLAS GEMMs themselves run at 253 TFLOPS.
- W4R (`native/kernels/w4mma.cu`, `ironmule/w4_kernels.py`): IronMule's own decode kernels for Q4_K/Q6_K x 1-32
  tokens on tensor cores. The weights are repacked once into mma-fragment tile order (a warp reads 2 KB contiguous per
  super-block, lane pieces interleaved), the tensor cores multiply 1024 + q exactly and scale and minimum are applied
  per 32 weights in fp32. Every variant is checked against a float64 decode of the format (relative error 2e-4) and
  timed on the model's own matrices; the engine keeps the library per token count where its step is faster.
  The way there, measured on the 25600x5120 gate matrix (74 MB, 46 us at the read ceiling): GGUF row-major tiles
  through shared memory 73-102 us at one token; the same with x loads removed 52 us, which showed the activation loads
  (not the arithmetic, not the mma) were the cost; tile-order repacking with register prefetch 59 us; interleaved
  pieces and a per-warp cp.async ring 55.7 / 57 / 123 us at 1 / 8 / 32 tokens, against 62.6 / 70.5 / 139 us for the
  KG kernels and about 46 us for a perfect read.

Engine-level (`lab/pk1/engine_bench.py`, same prompts, no HTTP), tok/s at 1 / 8 / 32:

| Arm | 1 | 8 | 32 | decode ms/step at 8 / 32 |
| --- | ---: | ---: | ---: | ---: |
| default engine (no packing) | 35.0 | 90.1 | 111.0 | 34 / 63 |
| PK1 + PK2, micro-batch 8192 | 37.7 | 124.3 | 215.0 | 47 / 64 |
| + KG library | 55.6 | 143.4 | 229.1 | 32 / 57 |
| + W4R library | 52.6 | 146.7 | 229.3 | 31 / 56 |

The 1-client figures move with the prompts (n-gram speculation accepts more on some): 42-68 tok/s across repeats.
Read: prefill is now faster than vLLM's (2.7 s against about 3.0 s for the 32-request burst); decode steps are not
(31 against about 17 ms at 8 sequences, 56 against about 23 ms at 32). IronMule is behind vLLM AWQ by about 20 %
at 8 and 16 % at 32 clients and level at 1 client on this GPU. What follows: the decode step, where the remaining
cost is the kernels at 8-32 tokens (0.5-1.3 TB/s), small per-layer ops and launch gaps without CUDA graphs, and the
19 MB logits copy per 32-row step (2.3 ms).

Production server over HTTP, same prompts, seeds and client as the vLLM run (`ironmule serve --agent on` with the
tuned W4R library, PK1, PK2 auto, 8192-row micro-batches; the quality gate passed with the generated kernels at a
perplexity ratio of 0.994 against llama.cpp's default, interval 0.985-1.001; SEQ1 chose 64 sequences):

| Clients | IronMule tok/s (repeat 0 / 1) | vLLM AWQ tok/s | p95 first token IronMule / vLLM | facts |
| ---: | ---: | ---: | ---: | --- |
| 1 | 44.5 / 83.4 | 51.8 / 51.9 | 285 / 208 ms | 18/18 both |
| 8 | 140.2 / 144.5 | 183.1 / 182.1 | 972 / 870 ms | 18/18 both |
| 32 | 214.3 / 214.1 | 273.0 / 270.6 | 2,986 / 3,045 ms | 18/18 both |

IronMule is level or ahead at one client (speculation decides by prompt: -14 % and +61 %), 22 % behind at 8 and
21 % behind at 32 clients. The owner's minimum (vLLM's speed) is not reached at 8 and 32 clients on this GPU.
[IronMule results](../lab/pk1/results/a100-ironmule-w4-http.jsonl) · [W4R tuning record](../lab/pk1/results/a100-w4-tuning.json)
Pod time 4.5 h, 9.92 USD. Next: decode steps at 8-32 rows (kernels at 1.3 TB/s for 1-8 tokens and 0.5 TB/s at 32,
capture-safe W4R so CUDA graphs can stay on, an on-GPU argmax instead of the 19 MB logits copy).

### 2026-11-19, second A100 session: dequant-once W4R, interleaved Q6_K, AM1, graphs kept on

Same model, workload and harness; a second A100-SXM4-80GB (RunPod secure, US-KS-2). vLLM 0.11.0 AWQ on this pod:
52.0 / 183.9 / 273.7 tok/s at 1 / 8 / 32 clients (18/18 facts), within 0.7 % of the first pod
([results](../lab/pk1/results/a100-vllm-awq-pod2.jsonl)).

Changes since the first session:
- W4R variants that dequantize each weight once to fp16 (q x S - m) and reuse it for all 8-token tiles, instead of
  scaling per tile in fp32; at 32 tokens the 25600x5120 gate matrix went from 123 to 93.5 us.
- Q6_K tiles interleaved like Q4_K: the Q6_K down matrix 82 / 86 / 122 us at 1 / 8 / 32 tokens (was 93 / 94 / 165).
- W4R is capture-safe (inside a CUDA graph capture it serves only matrices it has already repacked), so CUDA graphs
  stay on for one-row steps.
- AM1 (`native/ggml_patches/am1`): greedy steps copy only each output row's argmax from the GPU, computed by
  `ggml_argmax` over the logits' memory, instead of 600 KB per row; checked against the host argmax at start.
- GR2 (`native/ggml_patches/gr2`, opt-in): CUDA graphs for multi-row decode steps. Same tokens, no measurable gain
  (38.6 against 38.8 ms per 32-row step); left off.
- A draft model (Qwen3-0.6B Q4_K_M, DM1 widened to 8 sequences) lost everywhere (104 against 157 tok/s at 8 clients)
  and stays off.

Engine-level, tok/s at 1 / 8 / 32 (two repeats), decode ms per step at 8 / 32:

| Arm | 1 | 8 | 32 | decode 8 / 32 |
| --- | ---: | ---: | ---: | ---: |
| first session's W4R | 42.4 / 62.8 | 144.6 / 148.8 | 230.1 / 228.5 | 31 / 56 |
| dequant-once + AM1 + graphs on | 48.6 / 79.5 | 155.9 / 161.7 | 258.2 / 258.0 | 26 / 40 |
| + interleaved Q6_K | 46.6 / 80.0 | 157.0 / 163.0 | 261.9 / 261.7 | 25.7 / 38.6 |

[Engine arms](../lab/pk1/results/a100-engine-arms-pod2.jsonl). Against vLLM on this pod: -10 % / +54 % at one client
(prompt-dependent speculation), -13 % at 8, -4 % at 32 clients.

Production server over HTTP on the second pod (`ironmule serve --agent on`, the pod's own tuned W4R table including
the Q6_K output matrix, PK1 with a 20 ms arrival-gathering window from idle, PK2 auto, AM1, CUDA graphs on; the
quality gate passed at a perplexity ratio of 0.994; SEQ1 chose 32 sequences), same client, prompts and seeds:

| Clients | IronMule tok/s (repeat 0 / 1) | vLLM AWQ tok/s, same pod | p95 first token IronMule / vLLM | facts |
| ---: | ---: | ---: | ---: | --- |
| 1 | 50.2 / 85.1 | 51.9 / 52.0 | 290 / 208 ms | 18/18 both |
| 8 | 147.8 / 150.7 | 184.2 / 183.7 | 964 / 863 ms | 18/18 both |
| 32 | 238.5 / 238.8 | 273.8 / 273.6 | 3,002 / 3,013 ms | 18/18 both |

Without the gathering window repeat 0 at 32 clients was 225.4 (the first HTTP arrivals were prefilled before the rest
of the burst had come in). Against vLLM AWQ: level-to-ahead at one client (-3 % / +64 % by prompt), -19 % at 8 and
-13 % at 32 clients. The server is 8-9 % behind the engine on the same pod (238 against 262 at 32 clients): the packed
prefill takes about 3.0 s through the service against 2.7 s in the engine; the cause is not yet located.
[HTTP results](../lab/pk1/results/a100-ironmule-http-pod2.jsonl) · [W4R tuning](../lab/pk1/results/a100-w4-tuning-pod2.json)
Next: the 0.3 s service-path prefill gap, then decode steps at 8 rows (25.7 ms against vLLM's about 17).

### 2026-11-19, third A100 session: server intervals, v9 kernels for 9-32 tokens, token writer thread
Machine: RunPod A100 SXM4 80 GB (secure cloud), same software stack and Qwen3-32B Q4_K_M GGUF as the second session;
compared against that session's vLLM 0.11.0 AWQ numbers (vLLM was not reinstalled on this pod).

- The server now records each request's queue, dispatch-to-first-token and first-to-end intervals
  (`lab/pk1/http_bench.py` reads them from `/v1/ironmule/live`). They locate the earlier "server prefill gap": all 32
  requests of a burst land in **one** packed prefill (first-token times within 10 ms of each other), and that prefill
  takes 2.8-3.0 s, about what vLLM needs for the same 7,632 prompt tokens (its last first token comes at 3.0 s).
  The remaining gap is the decode step: about 40 ms per 32-row step in the server against vLLM's 23-26 ms.
- Backend client (`ironmule_product/backend.py`): requests that join a running group are forwarded every 2 ms instead
  of on the 50 ms cancel tick while the worker is silent. The intervals showed no split burst on this workload, so
  this is a latency guard, not a measured gain.
- FP fused-activation variants (no prep kernel, 1-8 tokens) lost in tuning (e.g. 69 against 55 us at one token for
  the 5120x25600 matrix); the tuner never picks them.
- Kernel profile (CUPTI, engine, 16 decode steps): at 32 rows 25.2 of 34.3 ms kernel time per step are W4R matmuls,
  2.0 ms prep_x, 0.9 ms reduce_split, 2.6 ms attention; at 8 rows 15.7 ms matmul and 6 ms of small kernels; the GPU
  is idle 2.5-3 ms per step (graph build, readback, Python).
- W4R v9 (`w4d`, `w4d6` in `native/kernels/w4mma.cu`): v7's barrier-free register prefetch with dequantize-once
  arithmetic, one or two 16-row tiles per warp, x fragments through L1 one sub-block ahead, and the sub-block scales
  and minimums formed in half2 arithmetic (1024 + s trick, exact, one rounding as before) instead of int-to-float
  conversions. Tuned on the pod, us per call, old best -> v9:

| Matrix (K x N, Q4_K) | 16 tokens | 32 tokens |
| --- | ---: | ---: |
| 5120 x 25600 (gate, up) | 74.5 -> 59.0 | 94.8 -> 78.6 |
| 25600 x 5120 (down) | 79.7 -> 70.8 | 108.4 -> 99.7 |
| 5120 x 8192 (q) | 35.4 -> 32.8 | 46.7 -> 44.7 |
| 8192 x 5120 (o) | 32.2 -> 30.6 | 46.9 -> 40.9 |

  Q6_K v9 barely helps (output matrix at 32 tokens 565 -> 547 us; down 93 -> 92 at 16, none at 32).
- Token events of a grouped run are encoded and flushed by a writer thread in the worker (`_emit_soon`); every other
  event drains it first, so the protocol order is unchanged.

Production server over HTTP (`ironmule serve --agent on`, same settings as the second session; gate ratio 0.994;
startup width measurement 876 -> 929 tok/s at 32 sequences, 566 -> 611 at 16), three repeats:

| Clients | before (repeat 0 / 1) | v9 + writer (repeat 0 / 1 / 2) | vLLM AWQ (2nd pod) | facts |
| ---: | ---: | ---: | ---: | --- |
| 1 | 50.8 / 86.9 | 50.5 / 86.8 / 88.8 | 52.0 | 18/18 |
| 8 | 148.8 / 138.6 | 148.5 / 153.9 / 155.0 | 184 | 18/18 |
| 32 | 232.2 / 235.1 | 247.4 / 247.2 / 247.5 | 274 | 18/18, 18/18, 17/18 |

The 17/18 is a grader format miss, not a wrong fact: on that seed the model answers "33 * 6" with "200 - 2 = 198 ...
**198**" instead of the number alone, identically at 1, 8 and 32 clients (the one-token path is unchanged), so the
new kernels do not cause it. Against vLLM: -10 % at 32 clients (was -13 %), -16 % at 8, level-to-ahead at one client
by prompt. [before](../lab/pk1/results/a100-ironmule-http-pod3-before.jsonl) ·
[v9 without half2 scales](../lab/pk1/results/a100-ironmule-http-pod3-w4d.jsonl) ·
[v9](../lab/pk1/results/a100-ironmule-http-pod3-w4d-h2.jsonl). Pod time 1.18 h, 2.59 USD; total RunPod spend of this
work 14.74 of the 20 USD the owner allowed.
Next: decode steps. At 32 rows the matmuls alone (about 23 ms) are near vLLM's whole step; v9 reaches about 0.95 TB/s
at 32 tokens against 1.3 TB/s at one token. Then the per-step small kernels (prep_x deduplicated for q/k/v and
gate/up, which needs a per-graph epoch from llama.cpp to be safe; reduce_split folded into the kernel; rms_norm) and
the 2.5-3 ms the GPU waits per step.

### 2026-11-19, fourth A100 session: registers, SASS and constants of the W4R kernels
Question from the owner: were PTX, SASS and the driver optimised? Before this session the kernels used inline PTX
only for `mma.sync` and `cp.async`, built with plain `nvcc -O3 -arch=sm_80`; nobody had read their SASS or register
counts, and no driver or GPU setting was touched (clock, persistence and L2 policy were never tried).

- Registers without a GPU: NVRTC and `ptxas -v` from pip (`nvidia-cuda-nvrtc-cu12`, `nvidia-cuda-nvcc-cu12`) on the
  device code. No kernel spills. The v9 variants the tuner picks at 32 tokens (two tiles per warp) use 236-245
  registers per thread, 8 warps per SM; one-token v7 uses 125.
- v10 (`w4e`): v9's arithmetic with a per-warp cp.async ring in shared memory, 71-106 registers (140 with two tiles).
  Twice the warps did not help: slower than v9 on most shapes (5120x25600 at 32 tokens 99.4 against 78.6 us), faster
  only on 5120x8192 at 16 and 32 tokens (39.5 / 48.8 against 40.3 / 54.4 us, same run). Occupancy is not the limit.
- SASS (`cuobjdump -sass` on the pod): about 300 of v9's 2,400 instructions per two-tile super-block were
  `IMAD.U32 R, RZ, RZ, UR4`: a PRMT takes one immediate, ptxas made the data constant 0x64 the immediate and rebuilt
  the selector 0x4140 / 0x4342 in a register before every PRMT (an `asm mov` of 0x64 was folded by ptxas). A 0x64 that
  ptxas cannot prove (`0x63 + blockDim.y`) makes the selector the immediate: v9 2,368 -> 2,072 instructions, IMAD
  438 -> 144. v7 converted every 6-bit scale with a quarter-rate I2F (64 per super-block); `byte_f` puts the byte into
  the mantissa of 2^23 and subtracts 2^23 (exact, PRMT + FADD at full rate).
- Precomputing 64-bit x row pointers made the SASS longer (more LEA/IADD3.X); reverted.
- A/B on the same A100, two interleaved rounds, best us per call, before -> after the constant and I2F changes:
  1 token -1 to -2 %, 8 tokens -1.4 to -2.6 %, 16 tokens -0.4 to -3.6 %, 32 tokens -1.6 to -3.8 % on all Q4_K shapes
  except 8192x5120 at 32 tokens (43.7 -> 49.6 us, +13 %, not explained). 12 % fewer instructions bought 1-4 %, so
  instruction issue is not the main limit either; the remaining suspect is memory latency with one super-block of
  prefetch per warp. No HTTP run: the expected 1-2 % is inside its run-to-run spread.
Pod time 0.41 h, 0.89 USD; total 15.63 of 20 USD.
Next for the kernels: deeper prefetch at 32 tokens (two super-blocks ahead within v9's registers, or a hybrid of v9
registers and a short cp.async ring), measured per shape on the A100; driver-side L2 persistence for activations.

### 2026-11-19, fifth A100 session: the 5120-row matrices at 32 tokens (o and down)
Correction to the fourth session's note: the +13 % outlier was the o matrix (K 8192 -> N 5120), not down; in this
session the same old variant measured 48.9 and 40.5 us in two rounds, so that outlier is run-to-run noise.
The matrices with 5120 output rows are the least efficient at 32 tokens (o about 40-48 us against about 16 us at
1.5 TB/s, down about 99 us against 49 us). Tried, A100 SXM4, best us per call, two rounds each:
- In-block K-split variants of v9 (one tile per 4-16 warps, shared-memory reduction, no reduce kernel): slightly better
  at 16 tokens (down Q4 68.5 -> 66.2, down Q6 91.3 -> 86.3), worse at 32 (down Q4 104 against 99). The GPU's
  fill (80 blocks for 108 SMs in the chosen variant) is not the limit.
- v10 with three or four tiles per warp (more x reuse per load): slower (down Q4 at 32 tokens 121 against 99).
- Diagnostic: the same kernels with every x read folded onto two super-blocks (L1-resident, wrong values) took down
  Q4 at 32 tokens from 99.3 to 86.5 us: re-reading the 1.6 MB of x from L2 for every tile costs about 13 %.
- v11 (`w4f`, `w4f6`): v9's register-prefetched weights with each super-block's x staged once per block in shared
  memory (cp.async, double buffered) and read by all the block's tiles. Down Q4 at 32 tokens 99.1 -> 92.0 us
  (variant VF(4,4,1), grid K-split 4, both rounds); Q6 down 121.8 -> 111.6-117.1. Worse on o, gate and at 16 tokens,
  where the tuner keeps the older variants.
- A grid K-split of 8 helped the older variants as well (down Q4 91.8, Q6 118.0 at 32 tokens); the tuner now tries
  1, 2, 4 and 8 (`ironmule/w4_kernels.py`).
Expected effect per 32-row decode step: about 0.4 ms of about 38 ms (1 %), inside the HTTP run-to-run spread, so no
HTTP run. Pod time 0.54 h, 1.18 USD; total 16.82 of 20 USD.

### 2026-11-19, sixth A100 session: every winner combined, with and without GR2
Arm "all": PK1 packing with the gathering window, PK2 auto, AM1, CUDA graphs for one-row steps, the token writer
thread, the 2 ms join forwarding, and a full W4R tuning on the pod with every variant so far (v7-v11, the SASS constant
and byte_f changes, in-block K-splits, grid K-split up to 8). Arm "all_gr2": the same plus CUDA graphs for decode
steps up to 32 rows (`IRONMULE_CUDA_GRAPHS_ROWS=32`). Left out on evidence: the draft model, FP prep variants.
Same pod, same client, prompts and seeds, three repeats, `ironmule serve --agent on`:

| Clients | all (r0 / r1 / r2) | all_gr2 (r0 / r1 / r2) | third session's best | vLLM AWQ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 50.8 / 86.2 / 88.4 | 50.9 / 86.2 / 88.9 | 50.5 / 86.8 / 88.8 | 52.0 |
| 8 | 148.5 / 151.8 / 151.5 | 148.8 / 152.7 / 153.0 | 148.5 / 153.9 / 155.0 | 184 |
| 32 | 246.9 / 249.0 / 247.1 | 249.0 / 250.5 / 245.2 | 247.4 / 247.2 / 247.5 | 274 |

Facts 18/18 everywhere except repeat 2 at 32 clients (17/18, the known "33 * 6" format answer).
The startup width measurement rose to 996 tok/s at 32 sequences (929 in the third session, 876 at its start), and a
32-row decode step through the server fell to about 35.4 ms (first-to-end 1,097 ms over 31 steps; 38.3 ms in the third
session). The HTTP throughput did not move: with 32-token answers about 73 % of the 32-client wall time is the packed
prefill (first tokens at 2.96-3.06 s here against 2.90-2.93 s in the third session, a different pod), so the decode
gain (about 90 ms per wave) is the size of the prefill's pod-to-pod spread. GR2 again made no measurable difference.
Pod time 0.52 h, 1.14 USD; total 17.96 of 20 USD.

### 2026-11-20, seventh A100 session: the prefill, a split burst (PK1-B) and shared fp16 activations (PK3)
Owner raised the RunPod budget by 5 USD (25 in total). With 32-token answers the 32-client wave is about 73 % prefill,
so the prefill came first.
- Engine prefill profile (32 prompts x 240 tokens = 7,680 rows, one packed call, PK2 cuBLAS): 2.56 s of kernels;
  GEMMs 1,922 ms (about 249 TFLOPS, 80 % of the A100's fp16 peak), fp32 -> fp16 activation conversion 194 ms,
  Q4_K/Q6_K dequantisation 113 ms, SwiGLU, norms, add, RoPE, attention and KV writes about 330 ms, GPU idle 5 ms.
  Without PK2 (llama.cpp's MMQ kernels) the same prefill takes 6.0 s.
- A one-line timing log per packed prefill call inside the running server (pod-only, not committed) showed why the
  server's first tokens came at about 3.0-3.1 s: a 32-request burst was split, `rows=474 prompts=2 s=0.358` followed by
  `rows=7155 prompts=30 s=2.565 since_run=0.463`. The HTTP burst reached the engine over about 50 ms and the 4 ms quiet
  gap of the gathering window closed after the first two prompts.
- PK1-B (`ironmule/ggml_engine.py`): once the window holds two requests it waits for a 25 ms gap, up to 150 ms
  (`IRONMULE_GGML_GATHER_BURST_*`); a single request still starts after 4 ms. Afterwards every 32-request wave was one
  call (`rows=7608 prompts=32`, started 28 ms into the run); one-client first tokens unchanged (290 ms).
- PK3 (`native/ggml_patches/pk3`, applied after gr2): a graph epoch; within one graph the cuBLAS matmuls that read the
  same src1 node share one fp16 copy, and the W4R library learns each src1 node (`ironmule_kg_src_node`) and skips
  prep_x for q/k/v and gate/up. Keys include the node, so another tensor at a reused address never matches (a pure
  address key would be unsafe for models whose o projection has the hidden size as input). Conversions in the
  7,680-row prefill 445 -> 254 calls, 194 -> 145 ms; the whole prefill 2.595 -> 2.576 s.
Same pod, same client, prompts and seeds; before = the code of the sixth session:

| Clients | before (r0 / r1) | PK1-B + PK3 (r0 / r1 / r2) | vLLM AWQ |
| ---: | ---: | ---: | ---: |
| 1 | - | 51.3 / 86.9 / 91.1 | 52.0 |
| 8 | - | 147.2 / 150.3 / 150.0 | 184 |
| 32 | 237.3 / 235.0 | 245.7 / 246.4 / 248.4 | 274 |

Facts 18/18 in all nine runs. At 32 clients: first token 3.10-3.19 -> 3.00-3.03 s, first-to-end 1,170 -> 1,090 ms,
+4.6 % throughput on this pod. Across pods the 32-client numbers stay at 245-250 tok/s: this pod's baseline was lower.
Open: the server's packed prefill takes 2.74 s against 2.58 s for the same rows in the engine profile (both with PK3);
the cause is not located. Pod time 1.04 h, 2.27 USD; total 20.23 of 25 USD.

### 2026-11-20, maintainer study: where vLLM's 32-client advantage comes from
Owner's note: the maintainers may study vLLM to find IronMule's bottlenecks; the agent (AG1 controller, Pilot) does not
see any of this and decides only from its own observations. vLLM 0.11.0, the same Qwen3-32B AWQ, A100 SXM4 80 GB,
same launch as before (`--max-model-len 2048 --max-num-seqs 32`), recorded with vLLM's torch profiler over one 32-client
wave of the same HTTP client. vLLM on this pod: 51.7 / 181.6 / 268.6 tok/s at 1 / 8 / 32 clients.
Its log: awq_marlin kernels, chunked prefill with max_num_batched_tokens=2048, FlashAttention backend, torch.compile
(Triton fusions), CUDA graphs PIECEWISE for mixed prefill-decode steps and FULL for decode steps. Prefix caching is on
by default: a wave repeating an earlier seed was mostly served from cache (1.56 s of kernels), so the analysis below uses a
fresh seed; the benchmark's prompts share only the chat template and a few words within a wave.
- Whole fresh wave: about 3.67 s of kernels for 7,632 prompt tokens plus 32 x 32 answers, about what IronMule's GPU
  does for the same wave (2.58 s prefill + 31 x 35 ms decode). The prefill GEMMs alone are slower in vLLM (Marlin at
  large batch, 2.63 s) than IronMule's PK2 cuBLAS path (1.92 s GEMM + 0.26 s conversion and dequantisation).
- The difference is the decode step at 32 rows (median of 34 steps; IronMule from its own profiles):

| per decode step | vLLM, 1 row | vLLM, 32 rows | IronMule, 32 rows |
| --- | ---: | ---: | ---: |
| weight GEMMs (4-bit, + fp16 output matrix) | 11.6 + 0.9 ms | 12.0 + 0.9 ms | about 19-21 ms (W4R) |
| attention (+ KV write) | 1.2 ms | 1.5 ms | about 2.6 ms |
| norms, activation, residual, RoPE | about 1.1 ms (fused Triton) | about 1.3 ms | about 6-7 ms incl. prep_x, reduce_split |
| GPU idle inside the step | about 0 (full CUDA graph) | about 0 | about 3 ms |
| total | 15.2 ms | 16.3 ms | about 35 ms |

  Marlin reads AWQ's 4.25-bit weights at about 1.35-1.4 TB/s and costs the same at 32 rows as at one; W4R reads Q4_K_M's
  4.85 bits at about 1.3 TB/s at one row but slows to about 0.95 TB/s at 32 (one-row IronMule decode is faster than
  vLLM's: about 11.6 against 15.2 ms).
Consequences for the work (maintainer side): (1) a 32-row matmul that keeps one-row speed, either a Marlin-style Q4_K
kernel (weights shuffled for lop3 dequantisation, activations shared through shared memory per block, a multi-stage
cp.async pipeline, in-kernel reduction) or Q4_K converted once into Marlin's layout with float zero points behind the
quality gate; (2) fused norm, residual, activation and RoPE kernels and a full CUDA graph for multi-row decode steps
(about 8-9 ms of IronMule's step against about 2.8 ms); (3) decode attention over one KV stream per sequence (2.6 ms
against 1.5 ms). IronMule's prefill path stays. Pod time 0.23 h, 0.50 USD; total 20.73 of 25 USD.

### 2026-11-20: correction to the vLLM study, and MQ1 (Marlin on Q4_K) measured
Correction: the vLLM steps read above as "32 rows" (1,160 kernels, 12.0 ms of Marlin) ran Marlin's eight-row variant
(`m_block_size_8`), so they were steps of at most eight rows. In the fresh-seed trace the 32-row decode steps are the
7,680 calls of `Marlin<256, 2, 16, 4>` (30 steps x 64 layers x 4 fused matmuls): 491 ms, **16.4 ms of 4-bit GEMM per
32-row step**, plus about 0.8 ms for the fp16 output matrix and about 2.5-3 ms for everything else. vLLM's 32-row step is
thus about 20 ms against IronMule's about 35 ms: the GEMMs differ by about 3-4 ms (AWQ carries about 12 % fewer bytes
than Q4_K_M), everything else by about 12 ms (fused norm, residual and activation kernels, a full CUDA graph, attention).
The fusion and graph work (point 2) is the larger lever, not the matmul.

MQ1 (`native/kernels/mq1`, commit 4a10665): vLLM's Marlin kernel, vendored unchanged apart from its torch includes,
as one more W4R tuner variant. Q4_K is converted once on the GPU into u4 values (exact), fp16 scales and fp16 float
zero points per 32-weight group (Marlin's HQQ path, group 32 instantiated by IronMule), then Marlin's repack. Correct
everywhere (relative error 8.3e-4 to 9.3e-4 against float64, bound 4e-3), but slower than W4R on every Q4_K shape of
Qwen3-32B on the A100 except one tie, best microseconds per call:

| shape (K x N) | 1 token W4R / MQ1 | 8 tokens | 16 tokens | 32 tokens |
| --- | ---: | ---: | ---: | ---: |
| 5120 x 25600 (gate, up) | 55.1 / 63.4 | 64.4 / 75.2 | 77.1 / 92.2 | 90.3 / 95.7 |
| 25600 x 5120 (down) | 59.0 / 64.1 | 70.7 / 72.3 | 79.3 / 82.1 | 105.0 / 104.0 |
| 8192 x 5120 (o) | 25.2 / 29.2 | 30.9 / 35.7 | 34.3 / 39.3 | 45.8 / 53.9 |
| 5120 x 8192 (q) | 26.9 / 28.9 | 31.8 / 35.7 | 38.7 / 39.4 | 48.1 / 48.4 |
| 5120 x 1024 (k, v) | 10.8 / 27.3 | 11.8 / 27.5 | 15.5 / 37.6 | 20.9 / 88.2 |

Q4_K's per-32 scale and minimum add about 24 % of metadata to Marlin's weight stream (AWQ: one scale and zero per 128),
and MQ1 adds an fp32 -> fp16 and an fp16 -> fp32 conversion kernel per call. MQ1 stays as a tuner variant (it is only
chosen where measured faster and within the bound); it is not a step towards vLLM's decode on Q4_K_M.
[MQ1 tuning](../lab/pk1/results/a100-mq1-tuning.json). Pod time 0.17 h, 0.36 USD; total 21.10 of 25 USD.

### 2026-11-22, A100: why the GPU idled 3.8 ms per decode step, and GR3
Host-side split of a 32-row decode step (engine, A100, Qwen3-32B, W4R table of the pod): Python around the call
0.1 ms; `llama_decode` 33.6 ms and synchronous; GPU kernel time 30.0 ms. llama.cpp's graph reuse is active (turning it
off costs 0.9 ms). Per step 1,895 `cudaLaunchKernel` calls (12.3 ms of host time under the profiler) and no CUDA graph,
even with GR2 at 32 rows: a diagnostic build showed that llama.cpp switched CUDA graphs off for the context's whole life
during the engine's warm-up (a 1-node and a 2,246-node graph alternated, four consecutive "updates"), before the first
served step, so one-row steps had no graphs either. Once graphs were kept, the first capture of a new graph recorded
llama.cpp's MMQ kernels (55.8 ms per 32-row step), because the W4R library may not allocate inside a capture.
GR3 (`native/ggml_patches/gr3`, after pk3; `IRONMULE_GR3=0` restores llama.cpp): graphs of fewer than 8 nodes stay out
of CUDA graphs, too many consecutive updates pause graphs for 32 calls instead of disabling them, and a changed graph
runs once uncaptured before it is captured (then with the W4R kernels). Decode step, wall time with the profiler on:

| rows | GR3 off | GR3 on (graphs up to 32 rows) |
| ---: | ---: | ---: |
| 32 | 33.9 ms | 33.0 ms (1 graph launch instead of 1,895 kernel launches) |
| 8 | 23.3 ms | 23.1 ms |
| 1 | 22.5 ms | 21.8 ms |

Without the profiler the engine ran 785 32-row steps in 25 s (31.8 ms per step). About 3.5 ms per 32-row step remain
between wall time and GPU time with graphs on; that host time is not located (py-spy cannot attach in the container).
Quality gate: the gate's tuning child (`autotune`, several contexts in one process) ran out of the A100's 80 GB with
MQ1's extra weight copies (the pod's table had chosen MQ1 for three shapes on noise-level ties); without them it passed
with GR3 on and one-row graphs. MQ1 is now opt-in (`IRONMULE_MQ1=1`). Graphs up to 32 rows (`IRONMULE_CUDA_GRAPHS_ROWS=32`)
were not validated through the gate: the one served run with them failed the gate's tuning with out_of_memory, but that
server had re-tuned its own table with the pod's older library that still offered MQ1, so the cause is not separated;
they stay opt-in and no HTTP numbers exist for GR3. Pod time 1.27 h, 2.78 USD; total 23.87 of 25 USD.
Next: the server A/B for GR3 (one-row graphs by default, 32-row graphs opt-in) on a fresh pod with the opt-in MQ1;
then point 2's fusions (add + RMS norm + mul, RoPE + KV write, prep_x into the norm) and the remaining host time.

### 2026-11-22, A100: GR3 served, FU1, 32-row CUDA graphs through the gate -- level with vLLM at 32 clients
One pod (RunPod A100 SXM4 80 GB), the product path end to end (`ironmule serve --agent on`, its own W4R tuning and
quality gate in a fresh state), same HTTP client, prompts and seeds as all earlier runs, two repeats, facts graded:

| Clients | GR3 on, one-row graphs | GR3 off | FU1 + GR3 + graphs up to 32 rows | vLLM AWQ (2nd pod) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 50.0 / 87.4 | 51.6 / 88.3 | 53.1 / 91.2 | 52.0 |
| 8 | 151.9 / 157.3 | 152.3 / 146.8 | 158.8 / 160.9 | 184 |
| 32 | 269.1 / 264.7 | 254.6 / 275.3 | **268.1 / 280.6** | 274 |

Facts 18/18 in every run. The quality gate passed with FU1 and multi-row graphs (perplexity ratio 0.9935, interval
0.9858-1.0001). Startup width measurement at 32 sequences: 1,015 tok/s (GR3 on) and 1,024 tok/s (FU1 + 32-row graphs).
GR3 on against off is inside the run-to-run spread on HTTP (32 clients 266.9 against 264.9 mean). At 32 clients the
last arm averages 274.3 tok/s, level with vLLM's 274 on the second pod (its second repeat +2.4 %); at 8 clients
IronMule stays about 13 % behind, at one client level to well ahead depending on the prompt.
- 32-row CUDA graphs through the gate: a fresh-state server with `IRONMULE_CUDA_GRAPHS_ROWS=32` again failed the gate's
  tuning with out_of_memory although MQ1 was already opt-in: multi-row graphs in a process that opens several contexts
  hold too much memory. The gate's children and SEQ1's measuring children now run with one-row graphs (they do not
  change tokens); the serving worker uses 32-row graphs, set by `serve` on Ampere+.
- FU1 (`native/ggml_patches/fu1`, after gr3): a residual ADD, its RMS_NORM and the weight MUL in one kernel, in
  llama.cpp's arithmetic order. Engine test with 32 real prompts and 48 greedy steps: the same tokens (hash
  d008af8928708bd7) with FU1 off/on and with one-row/32-row graphs; per 32-row step 32.96 -> 32.50 ms (FU1),
  32.96 -> 30.89 ms (32-row graphs), 30.74 ms with both.
Pod time 1.03 h by the session's ledger (RunPod's billing for the day was not complete); total 26.14 of 35 USD.

### 2026-11-22, A100: PK4 served, and vLLM on the same pod
Another RunPod A100 SXM4 80 GB pod. PK4 (`native/ggml_patches/pk4`, after fu1): the fused norm and a new SWIGLU kernel
write the fp16 copy that the next cuBLAS prompt matmul would convert, into PK3's slot under PK3's key. Engine, 7,680-row
packed prefill: conversions 254 -> 65 calls (146 -> 28 ms), prefill 2.573 -> 2.485 s; greedy tokens of 32 real prompts
over 48 steps unchanged. Also on this pod: v9 variants with a minimum of blocks per SM (fewer registers, spills) lost at
32 tokens and won the 5120 x 25600 matrices at 16 tokens (61.2 -> 57.1 us).
Served, `ironmule serve --agent on` with FU1 and 32-row graphs, fresh state (gate passed, ratio 0.9940), three repeats,
then vLLM 0.11.0 (Qwen3-32B-AWQ, AWQ-Marlin, same launch as before) on the same pod, same client, prompts and seeds:

| Clients | IronMule, PK4 on | IronMule, PK4 off | vLLM AWQ, same pod |
| ---: | ---: | ---: | ---: |
| 1 | 52.8 / 88.0 / 91.5 | 52.5 / 88.5 / 89.8 | 51.6 / 51.8 / 51.8 |
| 8 | 153.2 / 153.9 / 156.1 | 151.7 / 154.5 / 155.3 | 180.8 / 180.8 / 180.1 |
| 32 | 255.2 / 252.3 / 250.0 | 250.0 / 248.6 / 245.4 | 266.9 / 264.4 / 266.3 |

Facts 18/18 in every run of both servers. PK4 adds about 1.8 % at 32 clients (first tokens about 80 ms earlier).
Against vLLM on the same machine: -5.0 % at 32 clients, -14.5 % at 8, +2 % to +77 % at one client. This corrects the
"level at 32 clients" of the previous entry, which compared IronMule on one pod with vLLM measured on another: this
pod ran IronMule about 7 % and vLLM about 3 % slower than the earlier ones, so cross-pod comparisons carry several
percent of machine difference. Comparisons against vLLM are to be made on the same pod from now on.
[IronMule PK4 on](../lab/pk1/results/a100-ironmule-http-pod12-pk4on.jsonl) ·
[off](../lab/pk1/results/a100-ironmule-http-pod12-pk4off.jsonl) · [vLLM](../lab/pk1/results/a100-vllm-awq-pod12.jsonl).
Pod time 0.92 h, 2.01 USD; total 28.15 of 35 USD.

### 2026-11-22, A100: where a decode step's time goes, by width
Another RunPod A100 SXM4 80 GB pod, Qwen3-32B Q4_K_M, engine with the served settings (PK4, FU1, graphs up to 32
rows), the pod's own W4R tuning. Decode step wall time without a profiler (median of 40 steps, context 240):
18.8 / 20.8 / 23.6 / 30.8 ms at 1 / 8 / 16 / 32 rows. Kernel span of a step (CUPTI): 18.8 / 20.6 / 21.8 / 28.4 ms
with 0.07-0.13 ms of gaps inside, so with GR3 the GPU idles only before the graph launch (input setup, about 0.3 ms at
one row and 0.8 ms at 32) and after the last kernel (readback and Python, 0.1-0.7 ms): about 2.3 ms per 32-row step,
almost nothing at one row. Reading all argmax rows of a step in one call instead of one per row changed the step by
at most 0.2 ms and was not kept. Kernels per step:

| per step | 1 row | 32 rows |
| --- | ---: | ---: |
| W4R matmuls (449 calls) | 14.45 ms | 21.08 ms |
| flash attention + fixup (+ KV max) | 1.33 ms | 2.50 ms |
| prep_x and reduce_split (321 / 481 calls) | 0.76 ms | 1.95 ms |
| FU1 add + norm + mul (128 calls) | 0.92 ms | 0.96 ms |
| q/k norm, RoPE, KV write, SwiGLU | 1.18 ms | 1.78 ms |
| total | 18.7 ms | 28.4 ms |

The matmuls read the weights at about 1.37 TB/s at one row (vLLM's Marlin on AWQ: about 1.35-1.4) but at about 0.94
TB/s at 32 rows (Marlin about 1.2). The Q6_K matrices of Q4_K_M (half the down and v projections, the output matrix)
cost about 0.7 ms of a 32-row step against Q4_K, so requantising them would not close the gap. What follows: the
32-row matmul is the lever for +10 % over vLLM (about 6 ms per step at Marlin's 32-row efficiency); then the small
kernels (about 7 ms against vLLM's 2.5-3) and the 2.3 ms of host time around the graph.
[W4R tuning of this pod](../lab/pk1/results/a100-w4-tuning-pod13.log). Pod time 0.4 h, 0.88 USD; total 29.03 of 35 USD.

### 2026-11-23, A100: where the 32-client wave's time goes, and W8A8 prompt matmuls (I81, rejected)
Owner: the whole remaining RunPod balance for the +10 % goal. Two RunPod A100 SXM4 80 GB pods, Qwen3-32B Q4_K_M.
- Server trace (`IRONMULE_GGML_TRACE`, one line per native call; HTTP 8 and 32 clients, two repeats): 262.5 / 263.9
  tok/s at 32 clients and 155.9 / 162.6 at 8 on this pod. A 32-client wave is one packed prefill call (7,600 rows,
  2.64-2.68 s) and 31 decode calls of about 27-32 ms; between calls the server loses 0.83 ms (median). At 8 clients
  the prefill call takes 0.83-0.90 s for about 1,900 rows.
- The benchmark's prompts are 16 short (21 tokens) and 16 long (432 tokens). With one KV stream per sequence llama.cpp
  splits a call into rectangular micro-batches of consecutive sequence ids at equal token counts: two passes when the
  short prompts hold the lowest ids (the server sorts them so), one pass per long prompt when short and long
  alternate (a lab script did that: 6.4 s instead of 2.46 s). Engine prefill of the real mix, sorted: 2.46 s (32) and
  0.81 s (8; 0.69 s for the same rows at one equal length). Kernels of the 32-prompt prefill: fp16 GEMMs 1.71 s of
  2.43 s, Q4_K / Q6_K dequantisation 0.22 s (once per pass), SwiGLU 0.10 s, attention 0.08 s.
- int8 against fp16 tensor-core GEMM on the prefill shapes (torch `_int_mm` against fp16 matmul, 7,680 rows):
  1.47-1.59x, 315-386 TOPS against 214-249 TF.
- I81 (`lab/i81`, a patch after pk4, not in the build): `IRONMULE_I8=2` quantised PK2's dequantised weights per
  output row and the activations per token to int8 and multiplied on the int8 tensor cores; `=1` only rounded both
  operands. Perplexity on the gate's 16 chunks against llama.cpp's MMQ path, ratio and 95 % interval (bound: upper
  end below 1.005), and engine prefill of the benchmark mix:

| path | perplexity ratio | prefill 32 / 8 clients |
| --- | --- | ---: |
| llama.cpp MMQ (reference) | 1.000 | 5.76 / 1.50 s |
| PK2 fp16 cuBLAS (served) | 1.004 [0.998, 1.011] | 2.44 / 0.81 s |
| int8 rounding, fp16 multiply | 1.133 [1.047, 1.268] | 2.75 / 0.94 s |
| int8 everywhere | 1.090 [1.041, 1.137] | 2.13 / 0.78 s |
| int8, down projection on fp16 | 1.022 [1.014, 1.030] | 2.21 / 0.78 s |

  Per-token int8 activations cost 2-9 % perplexity: rejected (the 0.23-0.31 s it saves per 32-client wave would have
  been about +6-8 %). Activation-side fixes (per-channel smoothing, outlier channels on fp16) were not tried.
What follows: the prefill GEMMs already run at about 80 % of the fp16 peak and the decode step at the bandwidth of
its kernels, so the remaining levers are small: dequantisation once per pass (0.22 s), the server's prefill and decode
host time, and the gather window. Pod time about 0.75 h; balance 13.56 USD after these two pods.
[I81 measurements](../lab/i81/a100-i8-ppl.log)

### 2026-11-23, A100: I82 (smoothed int8 prompt matmuls, rejected) and PK5 (kept)
Owner: keep going until +10 % over vLLM. One more RunPod A100 SXM4 80 GB pod (about 1.4 USD), Qwen3-32B Q4_K_M,
engine-level, perplexity on the gate's 16 chunks against llama.cpp's MMQ path (bound: upper 95 % end below 1.005),
prefill of the 32-client benchmark mix. `lab/i82` holds the patch, scripts and logs.
- Locating the int8 error (operands rounded to int8 levels, fp16 multiply): weights per row alone 1.052
  [0.997, 1.165], activations per token alone 1.079 [1.030, 1.131]; both add error.
- Per-channel smoothing (s = sqrt(max|x|) / sqrt(max|w|), activation maxima recorded on README + RUNTIME text): a first
  run gave 0.939 [0.893, 0.989], better than the reference, which did not reproduce: with the calibration inside the
  engine, as a server would run it, smoothed int8 gave 1.086 [1.037, 1.131] (unsmoothed 1.090). Rejected; the 0.939
  is recorded as not reproduced and was not acted on.
- int8 straight from the Q4_K blocks (no fp16 copy): prefill 1.97 s against 2.33 s, but 1.155 with one chunk at
  3.34 against 2.16 nats; not investigated further once the int8 path as a whole had failed.
- PK5 (`native/ggml_patches/pk5`, after pk4): the Q4_K -> fp16 dequantisation of PK2's prompt matmuls with eight
  contiguous values and one 16-byte store per thread, the same float arithmetic as llama.cpp's kernel. Per-chunk
  perplexity identical with and without (bit-identical output); prefill of the benchmark mix 2.425 -> 2.345 s
  (32 clients) and 0.81 -> 0.76 s (8 clients). On by default, `IRONMULE_PK5=0` off.
Balance after this pod: 12.20 USD.
[I82 logs](../lab/i82/a100-i82-ppl.log)

### 2026-11-23, A100: speculative decoding with a batch draft model (SD1), and vLLM on the same pod with PK5
Owner: option 2 (bigger work for +10 %), all doors open. One RunPod A100 SXM4 80 GB pod (pod 17), Qwen3-32B Q4_K_M.
- Model of a 32-client wave (32-token answers): wall = prefill + 31 decode steps + idle. GPU work with PK5 about
  2.35 s prefill + 31 x 28.4 ms; for +10 % over vLLM the wave has to fit in 3.49 s (pod 12 numbers).
- Draft model acceptance, teacher-forced on the benchmark's prompts (k = 1, Qwen3-0.6B Q4_K_M for Qwen3-32B):
  0.660-0.676 at 32 clients (two seeds), 0.629-0.684 at 8. Step costs (`lab/sd1/sd_probe.py`): 32 rows 30.3 ms,
  64 rows 56.4 ms as two 32-row W4R calls (`IRONMULE_W4_SPLIT64`) or 81 ms on MMQ; 8 rows 20.7 ms, 16 rows 23.4 ms;
  a draft-model step of 32 / 8 rows 7.0 / 4.6 ms. At 32 clients a draft costs more than it saves (the slowest of 32
  requests still needs about 22 steps); at 8 clients it can pay once the draft step is cheap.
- Found on the way: the W4R library's token mask is one per process, and a second engine (the draft model) measured
  and overwrote it, turning W4R off for the served model (32-row step 55.7 instead of 30.3 ms). A draft engine now
  leaves the mask alone (`kernel_mask=False`); DM1's GPU results before this fix were measured with that fault.
- SD1 (`ironmule/draft_model.py` `BatchDrafter`, `IRONMULE_GGML_SD=k`, off by default): one draft per request for
  all running requests in one draft call, two tokens read per request and step. Engine waves at 8 clients:
  165.5 / 180.6 / 165.7 tok/s with SD1 (acceptance 0.64-0.70) against 176.6 / 184.3 / 178.6 without; with
  multi-row CUDA graphs on, one SD1 run produced a draft token of -1 (not located). Not a gain yet.
- Server trace on this pod: a 32-request burst reaches the server over 50 ms, the packed prefill then takes
  2.30-2.35 s (PK5), the 31 decode steps about 1.0 s; the server-side wave ends 3.45-3.51 s after the first request.
- Same pod, same client, prompts and seeds, three repeats, IronMule `serve --agent on` with PK5 against vLLM 0.11.0
  AWQ-Marlin:

| Clients | IronMule (PK5) | vLLM AWQ | difference |
| ---: | ---: | ---: | ---: |
| 1 | 51.3 / 95.0 / 100.0 | 51.3 / 52.7 / 51.8 | 0 to +93 % |
| 8 | 165.7 / 167.4 / 169.8 | 190.2 / 197.3 / 194.6 | -13.6 % |
| 32 | 293.8 / 291.6 / 291.1 | 295.5 / 291.3 / 290.9 | -0.1 % (292.2 against 292.6) |

  Facts 18/18 in every run except one IronMule run at 32 clients (17/18; the result file keeps only text hashes, so
  whether it is the known grader format miss is not checked). This pod ran both servers faster than pod 12 (vLLM
  292 against 266 at 32 clients). IronMule is level with vLLM at 32 clients on the same machine, behind at 8, and
  the +10 % goal is not reached.
[IronMule](../lab/pk1/results/a100-ironmule-http-pod17-pk5.jsonl) · [vLLM](../lab/pk1/results/a100-vllm-awq-pod17.jsonl).
Balance after this pod: 10.32 USD.

### 2026-11-23, A100: the server's own time per wave (SV1-SV4), and two more same-pod comparisons
Owner: keep going on the server overhead. Pods 18-20 (RunPod A100 SXM4 80 GB), Qwen3-32B Q4_K_M, PK5.
- Wave anatomy from the engine trace and the service's stability log, 32 clients: the requests reach the server
  over about 50 ms; the service forms the group; then **105-115 ms** pass before the prefill (pod 20 markers: the
  worker rendered the 32 prompts one by one in about 105 ms, the engine's gather window 25 ms); prefill 2.30-2.62 s by
  pod; 31 decode calls of about 31 ms with 1.06 ms between them; after the last decode call the last request ended
  75-90 ms later (33-40 ms on pod 19). The client's wall time equals the server-side wave within a few ms.
- A local model of the service's grouped streaming path (fake worker, 32 x 32 tokens, 31 ms steps,
  `lab/sv/evbench.py`) delivers a token in 1.7 ms (median) and ends 3.3 ms after the last frame, so the tail is
  outside that path; a lab thread profiler (yappi, `lab/sv/sitecustomize.py`) did not capture the serving threads.
  A shorter GIL switch interval (0.5 ms) changed nothing (pod 18).
- SV1 (`ironmule_product/worker.py`): a done frame carried a fresh engine summary and the gate record per member,
  written after a drain of the token writer; now one summary per engine step, sent through the writer. SV2
  (`ironmule/ggml_engine.py`): no gather wait once the burst fills every free sequence (pod 20: 0 ms instead of 25).
  SV3: no context-draft lookups in steps that have no row for a draft (the gaps between decode calls stayed
  1.06 ms, so this was not their cause). SV4: the group's prompts rendered with one chat-template call and one batched
  tokenization, used only after the first batch was checked equal to the one-by-one rendering (locally 3.7 against
  about 9 ms for 32 prompts). AM1: one argmax buffer per backend, and the engine recognises a fallback to full logits.
- SD1 with multi-row CUDA graphs (pod 20, after the AM1 fix): no abort and no invalid draft any more, but acceptance
  fell to 2-4 % (0.64-0.70 without graphs), so the draft model computes wrong tokens under those graphs; the answers
  stayed the target's (8/8 identical per wave). Not located; SD1 stays off.
- Same pod, three repeats, 18/18 facts in every run of both servers:

| pod | IronMule 8 clients | vLLM 8 | IronMule 32 clients | vLLM 32 | at 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 19 (SV1) | 166.7 / 168.9 / 167.7 | 197.5 / 198.7 / 196.9 | 284.6 / 286.7 / 278.5 | 293.4 / 293.4 / 292.2 | -3.3 % |
| 20 (SV1-SV3) | 160.5 / 162.6 / 165.7 | 188.0 / 189.1 / 188.9 | 264.4 / 267.3 / 265.3 | 271.6 / 272.3 / 273.6 | -2.5 % |

  Against pod 17 (level at 32 clients) the pods differ by up to 10 % for both servers. In every pod IronMule's last
  first token comes earlier than vLLM's (pod 20: 2.80 against 3.02-3.04 s); vLLM then needs about 0.72 s for the rest
  of the answers, IronMule about 1.05 s: the remaining gap is the decode phase (31 steps at about 31 ms against vLLM's
  about 23 ms) plus the server's dispatch and tail.
[pod 19](../lab/pk1/results/a100-ironmule-http-pod19-sv1.jsonl) / [vLLM](../lab/pk1/results/a100-vllm-awq-pod19.jsonl) ·
[pod 20](../lab/pk1/results/a100-ironmule-http-pod20-sv3.jsonl) / [vLLM](../lab/pk1/results/a100-vllm-awq-pod20.jsonl).
Balance after pod 20: 5.76 USD.

### 2026-11-23, A100 pod 21: SV1-SV4 against vLLM on the same pod
Same protocol as pods 19-20 (three repeats, 18/18 facts in every run of both servers): IronMule 157.7 / 159.2 / 163.1
against vLLM 182.0 / 184.4 / 183.3 tok/s at 8 clients (-12.7 %), 268.9 / 263.3 / 269.7 against 275.1 / 273.2 / 270.7
at 32 (-2.1 %), 53.8 / 91.5 / 97.7 against 51.5 / 52.1 / 51.8 at one client. The trace markers show SV4 did not
engage: rendering the 32 prompts still took about 103 ms, so the worker's tokenizer did not take the batched path (it
falls back to one-by-one rendering on any doubt; why is not checked). The tail after the last decode call was
153-166 ms on this pod. Over the four same-pod comparisons with PK5 (pods 17, 19, 20, 21) IronMule is level to 3.3 %
behind vLLM at 32 clients and 13-15 % behind at 8; the +10 % goal is not reached.
[IronMule](../lab/pk1/results/a100-ironmule-http-pod21-sv4.jsonl) · [vLLM](../lab/pk1/results/a100-vllm-awq-pod21.jsonl).
Balance after pod 21: 4.39 USD.

### 2026-11-23, hardware placement on a Linux CPU

SmolLM2-135M-Instruct Q4_K_M ran on an AMD EPYC 9V74, with affinity for five CPUs, a four-core cgroup quota,
three configured GGML threads and four sequences. A foreground chat interrupted a live paired probe, answered
“The capital of France is Paris.” and the campaign resumed. In a separate uninterrupted run the public
`ironmule hardware calibrate` command finished its 40 real cases in 75.05 s after worker startup, 79.05 s
wall time with a cached GGUF quality gate. The probes themselves accounted for 20.16 s. The single worker
kept its only route in both holdouts (completion and first-token ratios 1.00). Replaying the completed trace
fit the C++ model and evaluated the holdouts in 0.54 ms on this host. These measurements cover the controller,
the real CPU engine, foreground preemption and resume. Multi-GPU serving and speed against vLLM need target
hardware measurements. [Machine-bound trace](../lab/placement/results/smollm2-135m-cpu.json) · [Protocol and reproduction](../training/hardware-placement.md)

A separate comparison pinned two qualified replicas to one and three threads on the **same CPU**. On the two
held-out rounds the candidate's completion-time ratios were 0.553 and 0.595. One long-prompt fixture ended at
26 versus 37 tokens in the first holdout and 37 versus 64 in the second. The prespecified equal-output-count
gate rejected the candidate. A subsequent foreground request used the reference. The campaign took 100.05 s
after worker startup. [Paired measurements](../lab/placement/results/smollm2-cpu-pair.json) · [Reproduction](../lab/placement/cpu_pair.py)

A follow-up will exercise a real workload change. After the initial verdict, send 32 public foreground requests
covering 96/1,024 characters and output limits of 4/8, using the same replicas, gate and five rounds. Record both
holdouts and the route of a foreground request after the campaign. This post-hoc workload selection tests
adaptation for shorter answers. The initial comparison retains its rejection.

The 32 real requests changed the next idle campaign to 4/8 output tokens without a restart. In the subsequent
two untouched eight-case rounds the policy changed six routes per round. Its summed completion-time ratios were
0.550 and 0.530 against the shortest queue. First-token ratios were 0.514 and 0.483 and the output counts
matched for every compared route. It qualified the immediate-cost model (lookahead weight zero). A subsequent
eight-token foreground request selected the three-thread worker through the learned policy. The follow-up
monitor reported 69.05 s to completion. The result covers these short fixtures and these two CPU configurations.
[Follow-up trace and prior verdict](../lab/placement/results/smollm2-cpu-pair-short.json)

### 2026-11-24, training during short idle windows on a CPU server

SmolLM2-135M-Instruct Q4_K_M ran through the normal HTTP service on an AMD EPYC 9V74 CPU with a four-core quota, three GGML threads and four sequences. Thirteen requests asked the same public geography question six seconds apart. All 13 returned Paris. Once the controller had seen eight idle intervals, it shortened its quiet threshold from 15 to two seconds. Seven full calibration cases fit between foreground requests. One subsequent arrival interrupted a probe and restored the 15-second delay. When foreground demand ended, the controller finished its 40 cases in another 61.16 seconds. With only one worker, both held-out comparisons retained the reference. This run exercised the response-digest protocol before adding the native reward policy and multi-worker background queues. [Readings](../lab/placement/results/smollm2-cpu-idle-windows.json) · [Foreground workload](../lab/placement/idle_traffic.py)

The CPU build selected by `tools/build_ggml.py --auto` completed with the FA1, ROW1 and AM1 patches. A separate cold placement calibration on this host took 160.41 seconds from invocation to exit, including 68.02 seconds for the 40 cases after worker startup. It had an empty state directory, an already built backend, locally available weights and one eligible worker. Neither the fit time nor these CPU wall times predict GGUF throughput on a GPU.

A second experiment used independent one- and three-thread workers on the same CPU and trained both native candidates with protocol v2. The initial comparison rejected a faster route because answers differed. Following 32 short foreground requests, a new campaign selected the latency model. Both fresh rounds cut total completion time to 52.5% and 52.7% of the shortest-queue reference and matched visible responses and stops. The learned route was then used for a foreground request. This was a short CPU workload. [Complete trace, selection and both verdicts](../lab/placement/results/smollm2-cpu-reward-comparison-v2.json)

The v3 follow-up used the same two CPU workers. IronMule rejected the first campaign after 98.04 seconds because the faster routes changed responses and output counts. Then 32 short requests arrived four at a time. IronMule learned a new workload plan that included two requests ahead on one worker and one on the other. It recreated and drained the observed queues for each measured route. The second campaign took 70.05 seconds. The native reward policy and the native latency model tied on the selection set, and the controller selected the immediate latency model. In the two fresh rounds its total completion time was 48.68% and 55.47% of the shortest-queue reference. Time to first token was 46.69% and 51.38% of the reference. Visible responses, output-token counts and stop reasons matched on every selected route. A subsequent foreground request used the qualified three-thread route. Offline fitting and holdout replay of the saved trace took 0.82 ms with the native trainer already built.

Reproduce this load transition with `python -m lab.placement.cpu_pair --gguf MODEL --state-dir STATE --short-traffic --burst-size 4`. The results cover a single host and this small GGUF with short outputs. [Queue patterns, paired timings and verdicts](../lab/placement/results/smollm2-cpu-reward-burst-v3.json)

### 2026-12-11, offline NVIDIA tuning checks and local CPU smoke tests

* W4 tuning now prepares each matrix once per layout on the GPU. It rotates packed copies sized from the device L2 cache within a workspace target, validates candidate outputs, then rechecks up to three leaders in opposite orders. This follows the [CUDA best practices on host and device transfers](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device). The added 24-row measurement covers the 17–24 tile group. CUDA Toolkit 13.1.1 compiled the source for SM80, SM90 and SM100. Each library exposed 269 variants, including Q4_K and Q6_K for all four tile groups. The isolated admission worker wrote and read back four pairs of width masks in each library on the host. There was no CUDA device. Kernel correctness, device memory usage, calibration time and serving gains remain unmeasured.
* On an AMD EPYC 9V74 with a four-core quota and llama-cpp-python 0.3.16's Qwen2 vocabulary, mixed `performance_prompts` (seed 20261119 + width) took 11.172 vs 5.670 ms at eight prompts and 46.156 vs 18.764 ms at 32 prompts to render and tokenize. These are medians across 15 alternating pairs of serial rendering and the adaptive path, including its initial probe. A second 15-pair run of the checked-in harness measured 12.109 vs 4.379 ms at eight prompts and 45.591 vs 14.657 ms at 32 prompts. All token lists matched, including a separate single-core fallback check. The test only used a vocabulary. Reproduce the two mixed loads with `python -m lab.sv.gguf_render --gguf "$IRONMULE_GGML_BINDINGS/vendor/llama.cpp/models/ggml-vocab-qwen2.gguf" --chatml` after loading the GGML environment. The first burst can be slower because it measures both paths. The worker uses at most four threads and requires identical IDs and at least 20% lower encoding time on that probe.
* A synthetic two-layer random-weight GGUF on the CPU exercised the local chat launch with automatic placement and streaming limits of 8 and 32 tokens. Four admission trials on eight simultaneous 98-token prompts with a six-token output limit tried budgets of 98, 686, 588 and 490. The four pairs in each trial matched token digests but failed the copy-task quality check. No budget was adopted. In a separate installed-wheel run, four waves of eight concurrent requests completed. The idle worker tested a 113-token budget after observing four groups. The live endpoint reported a failed quality check and zero active rules. The random model tests the refusal path only.
* [Replaying the recorded SmolLM2 queues](../training/hardware-placement.md#how-much-did-adapting-to-individual-requests-help) confirmed the same fixed worker and learned routing times on both held-out rounds. The next comparison needs live workload transitions and a strong fixed configuration.

**Historical target, no new GPU run.** In the [pod 21 IronMule log](../lab/pk1/results/a100-ironmule-http-pod21-sv4.jsonl) and the [vLLM AWQ log](../lab/pk1/results/a100-vllm-awq-pod21.jsonl), the median of the three 8-client runs was 159.19 vs 183.27 output tokens/s. At equal output counts, reaching a 3% throughput lead would require cutting about 213–260 ms per wave across those three runs (`IronMule wall time − vLLM wall time / 1.03`). That is much more than the entire CPU rendering time observed here. At 32 clients the respective median throughputs were 268.92 and 273.18 tokens/s, but median first-token times were 2,753 and 1,707 ms. Concentrate the next GPU run on prefill and decode at eight clients and early first tokens at 32. The older data used different quantizations and a different protocol. It cannot qualify the current build.

### 2026-12-11, packed prompt preparation and token delivery

On the same AMD EPYC 9V74, llama-cpp-python 0.3.16 with the AM1 v2 patch ran on CPU. The model was the synthetic two-layer, random-weight Llama GGUF. These checks cover mechanics and token identity. They cannot establish answer quality, user-visible latency or a GPU serving win.

* Over 15 alternating pairs the host prepared the same mixed 36- and 444-token prompts with the row writer and the reusable column writer. Median setup fell from 1.031 to 0.087 ms at eight requests (1,920 rows) and from 4.834 to 0.384 ms at 32 (7,680 rows). The harness checked all input columns and output indices. Run `python -m lab.sv.ggml_batch --pairs 15` in the GGML environment.
* For an isolated packed test, one CPU thread ran eight cold split-KV streams, four short and four long, with a six-token output limit. Both arms used the column writer and compact results. We forced packing on CPU, disabled Pilot and speculation, warmed both arms and alternated their order for 15 pairs. Token IDs and stop reasons matched in all pairs. Run `python -m lab.sv.early_prefill --gguf MODEL.gguf --pairs 15` with an AM1 v2 build and a local Llama fixture. Timings below are medians across waves, using the median within each length group. They end at engine emission, before detokenization or HTTP.

| Engine timing (ms) | Ordinary packed | Early notification |
| --- | ---: | ---: |
| Short first token | 32.359 | 3.613 |
| Short first-to-second gap | 1.074 | 29.693 |
| Long first token | 32.363 | 32.330 |
| Last first token | 32.364 | 32.333 |
| Whole wave | 36.416 | 36.486 |

Short first tokens arrived earlier in all 15 pairs. Most of the wait moved to the next token. Keep early notification opt-in and measure visible event gaps on the target GPU before considering a default change.

* Separately, with packing disabled, the first short request was previously held behind seven independent native calls. Against revision `6f89b06` its median first token moved from 42.708 to 0.558 ms on the same mixed lengths over 15 alternating pairs. The median for all four short requests moved from 1.281 to 1.226 ms and the whole wave from 47.276 to 47.264 ms. All output IDs and stops matched, also for eight 36-token and eight one-token prompts.
* The grouped streaming bridge reused detokenization work. With a Qwen2 vocabulary, 32 scripted output tokens per member and 25 alternating pairs, median total time for eight members was 1.831 vs 1.273 ms and for 32 members 5.045 vs 3.367 ms. A repeat under concurrent CPU load gave 2.023 vs 1.409 ms and 9.588 vs 7.668 ms. Stream events matched. This excludes inference, worker IPC and the network. Run `python -m lab.sv.gguf_stream --gguf "$IRONMULE_GGML_BINDINGS/vendor/llama.cpp/models/ggml-vocab-qwen2.gguf"`.
* CUDA Toolkit 13.1.1 built the updated W4 library for SM80, SM90 and SM100. Each exposed 269 variants. Of those, 129 dequantize weights once and can omit activation sums. In the specialized preparation kernel, disassembly showed zero shuffle and one global store instruction sites versus five and three with sums on each target. This checks generated code only. Verify output accuracy, reuse across variant switches and elapsed time on a GPU.

To reproduce the native checks without downloading weights, export the two paths printed by the patched GGML builder. From the repository root, create a temporary GGUF using the bundled writer. This leaves the fixture in its own temporary directory for reuse.

```bash
model=$(PYTHONPATH="$IRONMULE_GGML_BINDINGS/vendor/llama.cpp/gguf-py" python -m lab.sv.tiny_gguf)
IRONMULE_TEST_GGUF="$model" IRONMULE_AM1_TEST_GGUF="$model" python -m pytest -n 0 \
  tests/engine/test_am1_native.py tests/engine/test_early_prefill.py tests/engine/test_ggml_batch.py
python -m lab.sv.early_prefill --gguf "$model" --pairs 15
```

The regenerated file matched the original byte for byte (SHA-256 `4a214dd78dec21b790a4f2c76fe48175443924355cd7a72cde88979a2feacbda`). Repeating the 15 packed pairs with the regenerated file during other CPU tests again matched all output IDs and stops. Median short first-token times were 33.919 and 3.750 ms, first gaps 1.441 and 30.486 ms, and whole waves 40.207 and 37.694 ms. The two runs disagree on the size and direction of the whole-wave change.

In a separate installed-wheel smoke test using the ordinary CPU server, the local HTTP comparison client received 256 output tokens across eight requests. All eight streams had usable first, last and gap timings. The median estimated time per token was 1.316 ms, while the p95 first pause was 8.935 ms. This single wave checks instrumentation under concurrent host activity. It has no comparison arm.

### 2026-12-11, CPU stress tests

Linux on AMD EPYC 9V74, Python 3.12.14, one thread per GGML engine, llama-cpp-python 0.3.16 with AM1 v2 and the synthetic two-layer GGUF above. [Reproduction commands](../tests/README.md#linux-stress-tests).

* The shared pool could stall on a legal full-context request or count the suffix it was about to replace against its own capacity. A failed decode could also strand padding in an idle KV stream. The new tests exercise recovery and check cache accounting over 4,500 seeded transitions. With the native backend, 178 requests in shuffled waves of 1, 8, 32, 64, 64, 8 and 1 streams matched isolated full-logit references for token IDs and stop reasons. A separate 512-token, single-sequence pool alternated two 504-token prompts with a common prefix and eight output tokens. All three responses matched cold runs.
* Five local HTTP launches used eight slots. Each served 16 serial references, 64 concurrent replays in waves of 8, 16, 32 and 8, four intentional disconnects and one recovery check. Across 425 requests all 320 concurrent streams matched their serial response text, usage and stop reasons. The 16 references included eight same-length pairs with different answers. No worker replacement was needed.
* The CPU controller tested 12 different budgets on queues of 16 requests. The output digests matched in all 48 alternating pairs. The random model failed the copy tasks, so no budget qualified and the thirteenth attempt was deferred. These checks cover rejection and exhaustion. Changing the controller implementation requires local requalification.
* A separate installed-wheel smoke test sent the [stress workload](COMPARE.md#harder-workloads) to IronMule alone with seed 7301, a 2,048-token context and 32 output tokens. Desktop mode rejected a request in the 32-client burst with HTTP 429. With the server queue used for comparisons, all 48 timed and 108 graded requests completed across 1, 8 and 32 clients. Another run with 64 clients and eight server slots completed 64 timed and 36 graded requests. The longest prompt used 1,496 tokens. The random model solved 0/144 tasks. No competitor ran.
* The W4 checks simulated calibration and launch failures across widths 1–32. A failed width could inherit the result of a larger width. The dispatch table now excludes explicitly rejected widths. On the host, the SM80, SM90 and SM100 builds each exposed 269 variants and passed all 2,048 round trips setting and reading complementary Q4_K and Q6_K dispatch masks. Native GPU accuracy and performance still need a device run.

### 2026-12-11, A100 IronMule only

One Runpod A100-SXM4-80GB (400 W), AMD EPYC 7742, driver 595.112.07, CUDA 12.8.93, Python 3.11.11,
llama-cpp-python 0.3.16, SM80. Qwen/Qwen3-32B-GGUF revision `938a7432affaec9157f883a87164e2646ae17555`,
Q4_K_M, 19,762,149,024 bytes, SHA-256 `efd971561896866f0e910cce52761ca77b1b138090c7f15fe284676d57d1f689`.
No vLLM process ran. The historical target is vLLM 0.11.0 AWQ-Marlin on other A100 pods, a different
quantization and no paired timing. The [archive scoring workflow](COMPARE.md#comparing-one-ironmule-server-with-the-a100-archive)
checks the legacy PK1 workload. Each server starts cold with a single warm-up request. The three timed waves
at each width share the server's growing context-draft index. The repeated prompt styles benefit from that history.
The external client alternates 33- and 444-token chats, eight requests at one or eight clients and 32 requests at 32
clients. Every measured response has 32 generated tokens. Timing covers HTTP streaming. TTFT starts at the client
and ends at the first nonempty content delta. The stress client separately requires non-whitespace content.

* W4 tried 295 variants across the search space. Of 7,104 individual timings, 7,008 succeeded, 64 returned
  code 2 and 32 returned code 3. The [40 selected entries](../lab/pk1/results/a100-w4-20261211.json) had maximum
  relative error 0.000765 or less against a 0.004 limit. The 26 new candidates won 10 of 16 one- and eight-row
  selections. Only this model's generated library and dispatch table were reused across the new server states.
* On the original 256-row cuBLAS threshold, 12 pairs of eight-request engine waves gave median decode times
  of 621.66 ms with ordinary speculation and 497.85 ms with a uniform draft window priced by the local GPU.
  Eleven of the twelve token digests matched. Each guess still needs target verification. The scheduler
  estimates progress from the traffic's acceptance rates, with extra weight on requests with the most output left.
  Only consecutive split-KV streams without new admissions or draft-model guesses are eligible.
* With three cached prefix tokens per stream, lowering the cuBLAS threshold from 256 to 128 cut median
  prefill from 812.39 to 739.05 ms at eight clients. The [FP16 cache](../lab/pk1/experimental/README.md)
  brought this to 712.98 ms but reserved 8,448 MiB. The [overlap experiment](../lab/pk1/overlap/README.md)
  gave 729.69 ms. At 32 clients with threshold 256, prefill medians were 2454.63, 2433.71 and 2448.32 ms
  respectively. The three seeds' first-token digests agreed. Neither memory experiment is enabled in the product.
* In the CUDA conversion test, both Q6_K candidates matched the original FP16 bits and guard regions for
  1, 7, 8, 9, 101, 20,480 and 512,000 blocks. For the largest case the old converter took 471.70 microseconds,
  paired reads with four half2 stores took 239.59 and a single 16-byte store took 285.63. PK6 uses paired reads.
  SV5 reuses the last compiled vocabulary regex on each thread. It retains no text or token IDs. On the pod,
  32-request adaptive rendering took 19.83 ms before and 5.99 ms after (six pairs per build). In a local
  differential check with five vocabularies, 250 inputs and two locales, all token IDs agreed across builds
  in serial and with six threads.
* The agent selected 32 streams over 8, 16 and 64. The first quality check took 476.7 s. Reusing the loaded
  weights and measured W4 plan across layouts and fixing the cuBLAS threshold reduced this to 170.6 s in the
  second run. Both completed four fresh qualification stages. The split-KV likelihood ratio was 0.994046
  over 16 chunks and both reference and candidate scored 18/18. The hardware controller made the width and
  dispatch choices. The experimenter set the draft option, cuBLAS threshold and gather interval.

All four IronMule runs used `--agent on --no-thinking`, 2,048 tokens per stream, automatic sequence count, the Pilot
and the generated W4 plan, with external admission learning disabled. The first run used the new W4 search and
the existing calibration lifecycle. The second fixed cuBLAS at 128 rows, enabled group drafts, reused a model
within each calibration search and shortened the burst quiet period from 25 to 12 ms. Two 32-client bursts split,
so the third restored the default 25 ms. It also enabled early prefill and included the SV5 and PK6 builds.
The fourth used the same build with early prefill disabled to check the first visible pause. It passed four new
qualification stages in 170.1 seconds. With the patched CUDA build active and the model file available locally, reproduce the fourth run
in a fresh state directory as follows. Keep the service on loopback with `IRONMULE_COMPARE_LOCAL_KEY` unset for this local client.

```bash
state=$(mktemp -d)
python -m ironmule_cli setup --state-dir "$state" --mode server
export IRONMULE_GGML_SEQ_CTX=2048 IRONMULE_ADMISSION_LEARN=0
export IRONMULE_GROUP_DRAFT=1 IRONMULE_CUBLAS_MIN_ROWS=128 IRONMULE_EARLY_PREFILL=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m ironmule_cli serve --gguf /models/Qwen3-32B-Q4_K_M.gguf \
    --state-dir "$state" --agent on --no-thinking --api-key-env IRONMULE_COMPARE_LOCAL_KEY --host 127.0.0.1 --port 8866
```

The numbers below are median output tokens/s and median per-wave p95 first-content latency in milliseconds.
The ranges use the four historical medians. The same seeds permit comparisons by workload only.

| Configuration | 1 client | 8 clients | 32 clients |
| --- | ---: | ---: | ---: |
| [Archived vLLM pod 21](../lab/pk1/results/a100-vllm-awq-pod21.jsonl) | 51.78 / 206.1 | 183.27 / 866.3 | 273.18 / 3022.8 |
| vLLM pods 17, 19, 20, 21 | 51.78–54.08 / 177.6–215.6 | 183.27–197.53 / 767.8–866.3 | 272.26–293.37 / 2785.3–3039.3 |
| [IronMule, initial](../lab/pk1/results/a100-ironmule-http-20261211-base.jsonl) | 100.33 / 236.8 | 166.30 / 886.0 | 272.83 / 2748.0 |
| [IronMule, group drafts](../lab/pk1/results/a100-ironmule-http-20261211-fast.jsonl) | 99.39 / 236.7 | 193.89 / 799.8 | 269.25 / 2769.0 |
| [IronMule, SV5 and PK6, early prefill](../lab/pk1/results/a100-ironmule-http-20261211-tuned.jsonl) | 100.17 / 228.8 | 192.71 / 775.3 | 278.12 / 2653.1 |
| [IronMule, SV5 and PK6, ordinary streaming](../lab/pk1/results/a100-ironmule-http-20261211-steady.jsonl) | 100.33 / 229.4 | 196.01 / 783.4 | 283.33 / 2611.3 |

The fourth configuration exceeded pod 21's median rates by 93.76%, 6.95% and 3.72%. Its first single-client wave
ran at 56.20 tokens/s, then 100.33 and 100.35 after the draft index had seen more traffic. The one-client p95
was 23.3 ms worse than pod 21. At 32 clients p95 improved, but median first-token time was 2603.9 ms against
1706.8 ms. The eight- and 32-client rates remain inside the archive range and below the fastest pod by 0.77%
and 3.42%. There is no same-device or general vLLM win here.

Each configuration answered 18/18 on all nine factual passes. The last two configurations had equal text digests
for all nine timed waves. Each server reported 307 completed HTTP requests and no failed or cancelled requests
through its main comparison. See [recorded settings and qualification](../lab/pk1/results/a100-settings-20261211.json)
and [follow-up timing and harder questions](../lab/pk1/results/a100-followup-20261211.json).

* In one fresh streaming wave per load after the harder checks (seed 774012 plus width), early prefill produced
  p95 first-to-second visible gaps of 610.0 ms at 8 and 2221.7 ms at 32. With ordinary streaming they were
  25.8 and 60.6 ms, respectively. Keep early prefill off for this mix. First tokens arrive later on short
  requests, and visible output then continues more smoothly. On the harder shared-document workload the
  ordinary mode still paused for 841.2 and 1131.7 ms at p95. Investigate staggered admissions and split prefill.
* The harder workload (seeds 7309 and 7333) scored 27/36 at eight and 28/36 at 32 clients in each configuration.
  No vLLM reference exists for that test. In a [separate diagnostic](../lab/pk1/results/a100-inventory-20261211.json)
  the six inventory questions from seed 7309 all reached the 32-token limit. At 128 tokens all six ended naturally.
  Four ended with the expected number, but none returned a valid complete answer under the original grader.
  No grade was changed. Keep strict formatting and arithmetic accuracy separate in future analysis.
* Total pod lifetime was 2,641 seconds including preparation, compilation, serving and follow-up work.
  The GPU and temporary disk cost approximately USD 1.61 at the quoted hourly rates. Termination was verified.

### 2026-12-12, A100 signed rotation and group drafts

Only IronMule ran. The comparison uses the [same four November vLLM 0.11.0
AWQ-Marlin records](COMPARE.md#comparing-one-ironmule-server-with-the-a100-archive)
and the Qwen3-32B Q4_K_M GGUF from the December 11 test
(SHA-256 `efd971561896866f0e910cce52761ca77b1b138090c7f15fe284676d57d1f689`).
One A100 SXM4 80 GB at 400 W, AMD EPYC 7713, CUDA 12.8.93, driver 595.112.13,
Python 3.11.11. The server used 28 CPU threads, 2,048 tokens per stream (1,280 for `short`, `chat` and `balanced`),
`--agent on --no-thinking`, packed prompts, PK6 and SV5, a 128-row cuBLAS
threshold (256 for `chat`) and a 25 ms burst quiet period. Admission learning was off.
Control and rotate had early first-token callbacks disabled. The later
profiles enabled them. Labels in the files identify separate fresh starts.

- **Kernel search.** The controller timed W4 candidates for this device and model.
  The search added 47 variants for 17–32 rows. New variants won all eight
  24-row shapes and two of eight 32-row shapes. Across [40 selected kernels](../lab/pk1/results/a100-w4-20261212.json)
  the largest relative error was 0.000765 or less against a 0.004 limit.
- **Drafts.** Both starts enabled `IRONMULE_GROUP_DRAFT=1 IRONMULE_GROUP_TAIL=1`.
  Spare rows in a step can check predictions from other answers, including near
  the end of a burst. The target model verifies each token. A full 32-client
  step has no spare rows. The controller measures the price of each width.
  Repeated prompt patterns can accelerate later waves, especially at one client.
- **Control.** The agent selected 32 streams after checking 8, 16, 32 and 64.
  Qualification took 182.0 s. [HTTP control](../lab/pk1/results/a100-ironmule-http-20261212-base.jsonl)
  medians were 101.43, 194.22 and 279.19 output tokens/s. At eight and 32 the
  control did not reach 10% above pod 21. On a different A100 on December 11,
  the previous build scored 100.33, 196.01 and 283.33. This comparison does
  not isolate an improvement from the new drafts or W4 choices.
- **Prefill experiment.** Unlike I81 and I82, this trial applies the same
  signed orthogonal transform to the two operands of eligible feed-forward up
  and gate projections before row-wise INT8 quantization. It keeps decode and
  output projections out of the rotation. The cache reserves 15.64 GiB and
  automatic width search stops at 32 streams. The [cuBLASLt search](../lab/pk1/results/a100-lt-20261212.log)
  selected alternatives for 42 of 75 shapes after an initial 36 of 65 probe.
  The second search includes 512 and 513 rows to exercise the scored text.
  The operator enabled both trials together. Their individual serving effects
  were not isolated. A separate GPU check compared 660,480 signed transform
  coefficients with a CPU matrix and checked 3,302,400 INT32 outputs and guard regions.
- **Rotate.** The controller chose 32 over 8 and 16 streams. The quality
  gate took 183.1 s. The split-KV run recorded 2,048 rotation and 1,024
  cuBLASLt calls during scoring. The reference had neither optimization.
  The perplexity ratio over 16 chunks was 0.993437 (95% interval 0.985060–0.999701).
  Reference, reference repeat and candidate scored 18/18. The maximum admitted
  upper bound is 1.005. This server used FP16 KV. GPU memory reached 78,169 MiB.
- **Larger experiment.** Switching to Q8_0 KV makes room to rotate the down
  projection and optionally the query projection. Initial 128-point groups
  with a rescaled 32-point remainder in the down projection failed the 16-chunk
  diagnostic both without and with query rotation (upper bounds 1.00720 and
  1.00932). These were discarded before serving. With 25 groups of 1,024
  channels, a query projection and all 25,600 down-projection channels covered,
  the diagnostic upper bound fell to 1.00148. The independent CUDA check also
  passed on 97,280 more query inputs and 230,400 down inputs, 201,728 additional
  accumulator outputs and all guards. The first server attempt dropped
  `kv_q8` from the tuning result and the gate rejected the settings before
  serving. The tuner now preserves the measured format. A regression test
  checks that the ranked settings match the measured ones.

[HTTP results for rotate](../lab/pk1/results/a100-ironmule-http-20261212-rotate.jsonl)
are medians over three waves for each load. Each wave used 32 generated
tokens per request and 1,908 input tokens per eight requests. All nine waves
scored 18/18. There were 307 requests including warmup and the factual checks,
zero errors and zero cancellations. The first single-client wave reached
58.38 tokens/s, followed by 109.14 and 109.13.

| Clients | Rotate tok/s | Gain over pod 21 | Gain over fastest archive | First text p50 / p95 (ms) | Pod 21 p50 / p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 109.13 | 110.76% | 101.79% | 110.4 / 180.9 | 135.1 / 206.1 |
| 8 | 207.32 | 13.12% | 4.96% | 646.5 / 650.1 | 864.1 / 866.3 |
| 32 | 302.14 | 10.60% | 2.99% | 2,336.3 / 2,345.2 | 1,706.8 / 3,022.8 |

At 32 clients, the median wait for first text increased against pod 21.
For a separate fresh mix, the first-to-second p95 gap was 631 ms at eight
clients and 37 ms at 32. In the [harder workload](../lab/pk1/results/a100-followup-20261212.json)
both control and rotate scored 27/36 at eight and 28/36 at 32. Both missed
all six inventory problems at each load. There is no archived comparator
for that workload. A separate [overload and recovery test](../lab/pk1/results/a100-recovery-20261212.json)
changed load through 1, 8, 32, 64, 8 and 1 on the same rotate worker with
64-token limits. All 128 generation requests reached their limits and all
108 additional short answers were correct. First visible p95 rose to 6.80 s
at 64 clients and returned to 646 ms at eight. No request failed or was cancelled.

The larger experiment initially requested the cuBLASLt plan as well. On
the scored chunks it recorded 4,096 rotated GEMMs, including 1,024 down and
1,024 query projections, but zero cuBLASLt dispatches. The new launch check
disqualified this configuration even with 18 correct answers. We started the
`wide` profile in a new state directory with the extra plugin disabled. It uses
ordinary cuBLAS for the remaining large matrices, early first-token callbacks
and Q8_0 KV. The gate still requires the three rotation counters. The
[reproduction guide](../lab/pk1/rotate/README.md) lists the available profiles.

The [wide profile, labeled full](../lab/pk1/results/a100-ironmule-http-20261212-full.jsonl)
passed the gate in 152.7 s (upper ratio 1.00148, 18/18) and selected 32 streams.
It reached 102.91, 223.36 and 291.86 tokens/s. At eight clients this is 13.08%
above the fastest archived vLLM median. At 32 the prefill median fell to 2.00 s,
but the 31 decode steps took 1.34 s instead of roughly 1.00 s with FP16 KV.
The p50 / p95 first-text wait at 32 fell to 1,173 / 2,108 ms. The p95
first-to-second gap on the separate cadence test rose to 1,784 ms. Peak observed
memory was 81,089 MiB. [Overload and recovery](../lab/pk1/results/a100-recovery-20261212-wide.json)
completed 236 requests with no failure, cancellation or factual miss. The
harder questions still scored 27/36 and 28/36. This profile missed the 32-client
rate target even against pod 21.

We tried retaining FP16 KV by computing the rotated down weights one matrix
at a time while caching the query projections. It failed the numerical
diagnostic (upper 1.01868). Removing query rotation brought the upper bound
to 1.00376 in the FFN-only probe. The `bounded` profile reserves space for
128 up and gate matrices and 20 down matrices. The other down matrices use
temporary storage on calls of at least 512 rows. This experiment also disables
prefix reuse to avoid tiny partial batches from unequal prefix matches.
Early callbacks remain on. The isolated changes have no separate HTTP result.

**Rejected after serving.** The [bounded profile, labeled mix](../lab/pk1/results/a100-ironmule-http-20261212-mix.jsonl)
passed the 180.1 s startup gate with 18/18 and an upper ratio of 1.00376.
It then missed `20263169:arithmetic-2` in the last 32-client wave, scoring
17/18. The other eight waves scored 18/18. Its medians of 98.39, 219.30
and 321.18 tokens/s do not qualify. At 32 clients the first-text p50 / p95
was 1,289 / 2,153 ms and the separate p95 first gap reached 1,660 ms.
Harder scores remained 27/36 and 28/36. A later [recovery run](../lab/pk1/results/a100-recovery-20261212-bounded.json)
completed 236 requests with 108/108 checks. That does not undo the miss.

**Shorter context.** Reducing the per-stream limit to 1,280 tokens frees
6 GiB of FP16 KV capacity at 32 streams. The [short profile](../lab/pk1/results/a100-ironmule-http-20261212-short.jsonl)
uses 23.46 GiB for all FFN projections. Prefix reuse is back on. The 151.0 s
startup check passed (upper 1.00376). Rates of 113.93, 223.35 and 327.93
tokens/s exceeded every archived median by 10%, with lower p95 first-text
latency at each load. **Rejected** because the same arithmetic answer failed
again in the last wave. The harder workload scored 27/36 and 28/36. The
separate p95 first gap reached 1,777 ms at 32. The [recovery test](../lab/pk1/results/a100-recovery-20261212-short.json)
completed 236 requests with 108/108 correct short answers.

**Larger minimum matrix.** The `chat` trial raises the cuBLAS and rotation
threshold from 128 to 256 rows. It retains the 1,280-token limit, prefix reuse,
early callbacks and FP16 KV. This keeps more small matrices on the standard
path. The rule uses matrix size only. We chose the threshold after seeing
the arithmetic miss. The [hardware plan](../lab/pk1/results/a100-settings-20261212.json)
was measured on this GPU. The W4 library and dispatch table from `short`
were reused byte for byte. All four quality stages ran again in 152.6 s.
There were 3,072 rotation calls including 1,024 down projections. Over 16 chunks
the perplexity ratio was 0.998329 (95% interval 0.991986–1.003758).
For an independent check we fixed 90 new arithmetic and 90 new extraction
prompts before the HTTP test, excluding the previous prompt texts.

The [chat profile](../lab/pk1/results/a100-ironmule-http-20261212-chat.jsonl)
completed 307 requests including the warmup and 162 graded answers.
It passed all nine factual batches. At one client, the three waves reached
60.16, 113.61 and 112.35 tokens/s. At eight the first wave reached only
178.91, below the last archived vLLM median. The following two reached
213.84 and 204.81. Medians were as follows.

| Clients | Chat tok/s | Gain over pod 21 | Gain over fastest archive | First text p50 / p95 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 112.35 | 116.98% | 107.75% | 103.2 / 164.5 |
| 8 | 204.81 | 11.75% | 3.69% | 501.2 / 721.7 |
| 32 | 321.06 | 17.53% | 9.44% | 1,203.7 / 2,130.4 |

Median first text and p95 both improved against all four archived pods.
The [cadence test](../lab/pk1/results/a100-followup-20261212.json) showed
a 468 ms first gap at eight and 1,843 ms at 32 (p95).
On the harder workload it scored 27/36 and 28/36. The separate
[overload run](../lab/pk1/results/a100-recovery-20261212-chat.json)
completed 236 requests without a cancellation, error or missed answer.
At 64 clients p95 first text rose to 6.36 s and fell back to 742 ms at eight.
All [180 additional questions](../lab/pk1/results/a100-holdout-20261212-chat.json)
passed and all answers ended naturally. These follow-ups have no vLLM records.

**Separate projection thresholds.** The `balanced` profile returns the general
cuBLAS threshold to 128 rows and keeps the 256-row INT8 threshold on the down
projection alone. This targets small prompt matrices where the higher global
threshold slowed prefill at eight clients. All prompts, output limits, grades
and seeds are unchanged. The follow-up uses the same 180 questions as `chat`.

The [balanced profile](../lab/pk1/results/a100-ironmule-http-20261212-balanced.jsonl)
passed four fresh stages in 149.1 s with the same upper ratio of 1.00376.
The native counters recorded 3,072 rotation calls, including 1,024 down
projections. Peak observed memory was 79,913 MiB. The controller chose
32 streams. All 307 requests completed and all nine waves passed 18/18.
The single-client rates were 59.65, 109.95 and 110.53 tokens/s.

| Clients | Balanced tok/s | Gain over pod 21 | Gain over fastest archive | First text p50 / p95 (ms) | Fastest archive p50 / p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 109.95 | 112.34% | 103.31% | 101.7 / 163.6 | 109.9 / 177.6 |
| 8 | 216.54 | 18.15% | 9.62% | 383.3 / 604.9 | 766.6 / 767.8 |
| 32 | 320.09 | 17.17% | 9.11% | 1,195.6 / 2,139.3 | 1,514.6 / 2,785.3 |

The three-load 10% criterion holds against pods 20 and 21. Every wave
also beat pod 21's corresponding median rate by at least 10%. Against
the fastest archive the remaining gaps are 4.04 ms per eight-client wave
and 25.94 ms per 32-client wave, within the observed timing variation.
The separate p95 first gap reached 469 ms at eight clients and 1,780 ms
at 32. The harder workload still scored 27/36 and 28/36.

The [overload run](../lab/pk1/results/a100-recovery-20261212-balanced.json)
completed all 236 requests without errors or cancellations. All 128 timed
answers reached 64 tokens and all 108 checks passed. The first-text p95
rose to 6.44 s at 64 clients and returned to 617 ms at eight clients.
All [180 additional answers](../lab/pk1/results/a100-holdout-20261212-balanced.json)
passed and ended naturally. This set was fixed before measuring `chat`
and reused unchanged for `balanced`. The two profiles share the same W4
table. Their prefill thresholds are operator decisions. The controller
did not learn these thresholds autonomously.

The trials used manually staged builds. The convenience script now reproduces
the flags and build steps. Its dry run was checked locally. A complete run
of that script from a clean checkout on a GPU remains untested.
The A100 and temporary storage ran for 3,978 seconds at USD 2.198 per hour
(approximately USD 2.43). Termination and zero running costs were verified.

### 2026-12-12, A100 shared FFN inputs

The experimental [swift profile](../lab/pk1/rotate/README.md#run-locally)
reuses a rotated INT8 input for the gate and up projections within the same
CUDA graph execution. The thresholds match `balanced`. This trial also
disabled prefix reuse and reduced the burst quiet period from 25 to 20 ms.
The operator selected these changes together. Their individual effects
cannot be separated from each other or the change of host.

One A100 SXM4 80 GB at 400 W, AMD EPYC 7763, driver 595.112.07, CUDA 12.8.93,
Python 3.11.11, 28 CPU threads. The [W4 search](../lab/pk1/results/a100-w4-20261212-swift.json)
took 41.5 s. The [settings and qualification](../lab/pk1/results/a100-settings-20261212.json)
record 1,024 shared input hits over the 16 scored chunks, a perplexity ratio
of 0.99833 (interval 0.99199–1.00376) and 18/18 facts. The server selected
32 streams with separate FP16 KV caches, flash attention and a 1,280-token
limit including the answer. Admission learning was off.

[Three HTTP waves](../lab/pk1/results/a100-ironmule-http-20261212-swift.jsonl)
per load used the same Qwen3-32B Q4_K_M GGUF and 32-token protocol as above.
The comparison uses the fastest archived vLLM 0.11.0 AWQ-Marlin medians
([pod 19](../lab/pk1/results/a100-vllm-awq-pod19.jsonl), separate A100).
Only IronMule ran in this trial. TTFT columns report the median of each
wave statistic in milliseconds.

| Clients | Output tokens/s by wave | Median | vs fastest | TTFT p50 / p95 | vLLM p50 / p95 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 53.51, 100.03, 106.75 | 100.03 | +84.97% | 118.5 / 161.3 | 109.9 / 177.6 |
| 8 | 217.42, 241.03, 257.26 | 241.03 | +22.02% | 363.3 / 579.4 | 766.6 / 767.8 |
| 32 | 329.63, 331.00, 318.42 | 329.63 | +12.36% | 1,207.3 / 2,043.1 | 1,514.6 / 2,785.3 |

The medians cleared the 10% throughput target with no p95 TTFT regression
and 162/162 short checks. The first single-client and last 32-client waves
fell below that margin. Repeated patterns help draft reuse. Three waves
do not establish a lower bound for fresh traffic.

The [separate streaming and stress tests](../lab/pk1/results/a100-followup-20261212.json)
showed p95 first gaps of 460 ms at eight clients and 1,686 ms at 32 on the
timing workload. The harder tasks scored 27/36 and 28/36, with errors on
inventory, routing and revisions. The [overload test](../lab/pk1/results/a100-recovery-20261212-swift.json)
stepped through 1, 8, 32, 64, 8 and 1 clients. All 236 requests completed
including 108 correct checks. All [180 additional arithmetic and extraction answers](../lab/pk1/results/a100-holdout-20261212-swift.json)
passed. These tests do not establish equal quality on open-ended tasks.

## 2026-12-18 · CUDA Dream on Qwen3.5-35B-A3B

The published A40 generation, evolution and TTFT summaries omit the
per-device identifier hash. The timing, grading and decision fields
remain unchanged. Use the private journal for device-bound replay.

### Compact output alone

**Decision for the first candidate.** Keep the reference. The generated
reduction raised throughput in both orders and at every tested concurrency. It regressed time to first text
(TTFT) for some loads and failed the independent [HTTP comparison](CUDA_DREAM.md).
No candidate was promoted by this study.

**Setup.** One NVIDIA A40, compute capability 8.6, driver 595.112.07, CUDA 12.8,
Xeon Gold 6342, six GGML threads, Python 3.11.11, NumPy 2.1.2, llama-cpp-python
0.3.38 source, Qwen3.5-35B-A3B Q4_K_M (22,016,023,168 bytes). The
[summary](../lab/portable_gpu/results/a40-35b-compact-20261218.json)
contains file, binary, code and workload hashes, per-load results, quality,
dispatch counts and all 17 reasons for veto. A and AA used full logits in
fresh product workers. B used the CPU-selected 256-thread, 64-part CUDA
reduction. All used the same GGUF, instrumented library, flash attention,
16 independent 1,024-token streams and greedy decoding without speculation.
This tests the product change against its own full-logit control. External
engines, other GPUs and historical lookup workloads are separate comparisons.

**HTTP results.** Each row covers 88 timed number-copy prompts in waves of
2, 4, 8, 16, 8, 4, 2 twice per load step. TTFT and end-to-end times are in
milliseconds. The final column includes another 18 separately timed questions.
Both seeds repeated the same six general facts. Counts refer to answers,
including repetitions across workers.

| Seed | Worker | Output tok/s | Median tok/s per user | Req/s | TTFT p50 | TTFT p95 | End p50 | End p95 | Correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 44021 | A | 320.40 | 40.66 | 2.67 | 254.97 | 873.37 | 2951.08 | 4250.97 | 106/106 |
| 44021 | B | 335.39 | 42.19 | 2.79 | 257.32 | 887.42 | 2843.97 | 3993.08 | 106/106 |
| 44021 | AA | 322.59 | 40.59 | 2.69 | 249.53 | 876.69 | 2956.40 | 4243.98 | 106/106 |
| 44117 | B | 335.34 | 42.46 | 2.79 | 254.01 | 877.24 | 2826.45 | 3981.96 | 106/106 |
| 44117 | A | 323.43 | 40.89 | 2.70 | 255.44 | 887.73 | 2935.01 | 4234.99 | 106/106 |
| 44117 | AA | 326.24 | 40.91 | 2.72 | 254.21 | 867.32 | 2932.96 | 4181.00 | 106/106 |

Compared with the faster control in each order, aggregate output improved
3.97% and 2.79%. At 2, 4, 8 and 16 concurrent users the weaker gains across
orders were 1.25%, 0.52%, 3.61% and 4.70%. The highest single 16-user B
rate was 481.57 tok/s. Neither that peak nor the best TTFT on another run
qualified a combined record. Aggregate p95 TTFT regressed by 14.05 and
9.92 ms against the lower control. All 212 candidate responses matched the
paired controls in answer digest, token counts and stop reason. B returned
21,262 compact rows with zero full-logit fallbacks. The separate 16-chunk
perplexity ratio was 0.99933 with a 95% bootstrap interval of 0.99653 to
1.00232. The reference, repeat and fixed option each scored 18/18 at startup.

**Calibration and recovery.** The 18 variants matched 720/720 finite rows
and returned the expected fallback on 54/54 nonfinite batches. The selected
specialization matched 40/40 and rejected 3/3 bad batches on retest. Its
geometric mean across the five calibration widths was 26.10 microseconds
versus 28.83 for the default and 25.68 for the best measured shape. It ranked
fifth on that microbenchmark. The regression and Dream score chose what
to measure, with qualification reserved for the serving comparison.

A fresh process on the A40 verified the runtime, reproduced the veto, counted
one failure and proposed 256 threads and 128 parts for a subsequent trial.
A changed device digest prevented local calibration reuse. Corrupting the
copied artifacts blocked verification and selection. Restoring the authenticated
backup recovered the journal. An exchange between the A40 host and an AMD
EPYC 9V74 CPU host kept foreign profiles advisory. The CPU host regraded all
responses from the portable export and inherited no serving permission. On that
host the offline fit, failure replay and choice over 90 rows took 0.526 ms
median and 0.997 ms p95 over 201 repetitions after 10 warmups with one
OpenBLAS thread. These are controller timings outside the token path.

**Separate CPU compatibility check.** On the EPYC host, Qwen3.5-0.8B
Q4_K_M with the same upstream bindings returned six sparse greedy IDs
identical to two separate sequence runs. Its three-stream flash attention
option scored 5/6 general facts against 6/6 in both reference passes. The
quality gate refused to start that worker despite its 1.00189 upper
perplexity ratio. This failure is independent of the 35B GPU experiment.

### Grouped prefill was rejected before the HTTP comparison

On the same A40 and 35B GGUF the first trial's wait for the first text rose
with the number of separate prefills. A follow-up tested compact output
with the existing equal-length grouped prefill. The CPU chose 256 threads
and 128 partitions from a fresh calibration. The server passed its 18
factual checks and the perplexity test. It failed the additional greedy
comparison between individual and grouped prefill. No candidate HTTP rate,
comparison or record exists for that attempt. Its first control remains
in the private archive.

[Isolated diagnosis](../lab/portable_gpu/results/a40-35b-grouped-rejection-20261218.json)
used the same eight 33-token gate prompts, eight decode positions each,
and a separate full-logit, individual-prefill reference. At each group
cap, compact output, full logits and repeated compact output agreed with
each other. At caps 8 and 4, request index 2 differed from the individual
reference after the first token. At caps 2 and 1, all eight outputs
matched. There were no compact fallbacks. This locates the discrepancy
in the change of prefill shape. Its numerical cause remains unresolved.
The next experiment limits the opt-in recurrent prefill path to adjacent
pairs, reruns the original qualification and repeats both HTTP orders.

### Paired prefill and compact output passed both HTTP orders

Same A40, GGUF, workload, fixed plan and controls. The maintainer introduced
a two-prompt cap after the failed diagnostic. The CPU model and Rust Dream
planner selected the 256-thread, 64-part reduction from a new 90-row GPU
calibration. The [measured comparison](../lab/portable_gpu/results/a40-35b-pairs-20261218.json)
covers the combination. It does not isolate a speedup due to learning or
attribute the full gain to the CUDA reduction. The unbounded grouping attempt
and the earlier compact-only veto remain separate observations.

| Seed | Worker | Output tok/s | Median tok/s per user | Req/s | TTFT p50 | TTFT p95 | End p50 | End p95 | Correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 44021 | A | 326.24 | 41.00 | 2.72 | 255.50 | 861.99 | 2927.16 | 4151.53 | 106/106 |
| 44021 | B | 355.34 | 44.89 | 2.96 | 195.24 | 578.22 | 2673.27 | 3635.30 | 106/106 |
| 44021 | AA | 326.65 | 41.06 | 2.72 | 256.82 | 919.81 | 2922.57 | 4202.16 | 106/106 |
| 44117 | B | 355.58 | 44.97 | 2.96 | 194.61 | 652.53 | 2668.16 | 3675.18 | 106/106 |
| 44117 | A | 326.07 | 40.92 | 2.72 | 258.91 | 895.62 | 2932.35 | 4194.98 | 106/106 |
| 44117 | AA | 325.95 | 41.36 | 2.72 | 255.84 | 871.32 | 2901.28 | 4168.23 | 106/106 |

Every comparison below uses the stronger same-order control for its own
metric. Percentages use unrounded values. Positive values indicate more
tokens or less waiting.

| Concurrent requests | Output gain 44021 | Output gain 44117 | Median TTFT reduction 44021 | Median TTFT reduction 44117 |
| --- | ---: | ---: | ---: | ---: |
| 2 | 5.00% | 5.15% | 9.15% | 8.99% |
| 4 | 6.25% | 6.08% | 6.55% | 7.53% |
| 8 | 7.78% | 9.27% | 20.34% | 18.30% |
| 16 | 14.14% | 13.40% | 27.90% | 24.74% |
| Aggregate | 8.78% | 9.05% | 23.58% | 23.93% |

B reached 527.41 and 521.55 tok/s at 16 users. Aggregate p95 TTFT fell
32.92% and 25.11%. Both candidate workers reported 45 paired calls for 90
prompts each, 10,631 compact rows each, and zero fallback rows. Both controls
reported zero grouped calls and zero compact rows in each order. Four pairs
passed the native 8-prompt greedy preflight. There were 212/212 correct B
answers and 424/424 correct control answers. No output digest, token count
or finish reason differed within an order. The observer found no regression
at any measured load or in the separate quality-panel latency checks.
The measured workload is primarily number copying and short answers. The
results do not establish performance on long documents or other devices.

**Local qualification.** The observer accepted both orders. A managed
candidate worker then passed the on-machine canary. A fresh process repeated
the decision from the signed local state, observed one successful trial in
Dream and verified that a different device digest could reuse neither
selection nor calibration. It rejected altered artifact bytes, recovered a
verified backup, and confirmed withdrawal after restoring a pre-withdrawal
snapshot. The CPU-side recheck of all six HTTP arms reproduced the verdict.
Offline refitting, replaying this pass and selecting the next trial took
0.523 ms median and 0.775 ms p95 on the EPYC host under the same timing
procedure as above. Exports retain evidence without the A40 authorization
pointer. A different host must run its own qualification.

**Real worker restart and rollback.** A separate process on the A40
reopened the qualified 35B worker on a private journal copy. Both canary
requests completed in one paired prefill call (298 rows). The worker
reported 246 compact rows including startup and no fallbacks. An injected
managed-session exception withdrew the candidate. Restoring the older
journal did not reinstate it. A fresh full-logit reference worker then
answered correctly with device argmax disabled, zero grouped calls and
zero compact or fallback rows. These three requests are outside the timed
comparison. This tests a controlled session failure on the same machine.

### 2026-12-18 · CUDA Dream kept its winner through three new comparisons

The [generation protocol](GENERATIONS.md) was run on another NVIDIA A40
with a different device digest, the same driver (595.112.07), GPU capacity,
Xeon Gold 6342 CPU type, Q4_K_M model digest and workload. The earlier
winner's portable HTTP archive suggested 256 threads and 64 partitions.
It carried no activation permission. The initial local calibration
contained 90 timing points. The regenerated specialization and paired
prefill had to qualify against the new machine's frozen full-logit control.

Each trial used six fresh workers and the same two independent orders.
Each comparison uses the stronger same-order control for its own metric.
G0 is the original, G1 the first promoted worker. Percentages use
unrounded times. [Machine-readable results](../lab/portable_gpu/results/a40-35b-generations-20261218.json)
retain the per-load comparisons, veto reasons, dispatch identities and
recovery checks.

| Trial | Controls | Candidate | Seed | Control tok/s | Candidate tok/s | Gain | Control TTFT p50 ms | Candidate TTFT p50 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | G0 | 256 × 64 | 44021 | 327.03 | 355.72 | +8.77% | 249.22 | 198.37 |
| 1 | G0 | 256 × 64 | 44117 | 327.27 | 356.20 | +8.84% | 249.84 | 231.74 |
| 2 | G1 | 512 × 32 | 44021 | 354.34 | 353.92 | −0.12% | 210.55 | 205.07 |
| 2 | G1 | 512 × 32 | 44117 | 355.10 | 356.08 | +0.28% | 194.34 | 195.14 |
| 3 | G1 | 128 × 64 | 44021 | 354.68 | 353.68 | −0.28% | 196.80 | 200.27 |
| 3 | G1 | 128 × 64 | 44117 | 354.76 | 356.06 | +0.37% | 183.47 | 199.84 |
| 4 | G1 | 512 × 64 | 44021 | 353.54 | 355.16 | +0.46% | 197.07 | 196.77 |
| 4 | G1 | 512 × 64 | 44117 | 355.48 | 352.51 | −0.83% | 199.54 | 217.70 |

Trial 1 passed both orders and the separate startup canary. A fresh process
resumed the same authenticated G1 decision. The three following proposals
used 180, 270 and 360 timing points and replayed the prior outcomes.
All 12 subsequent control workers loaded the same CUDA library digest as
G1 and used its compact selection and paired prefill. The original build
remained separate. All 24 timed workers completed 88 copying and 18
quality requests each, with 2,544 of 2,544 correct answers including
repetitions. There were no compact fallback rows. The copied numbers and
short quality questions do not establish general model accuracy.

The independent watcher vetoed each challenger. The required aggregate
gains before the four trials were 1%, 1%, 1.33% and 1.57%. After trial 4
the floor was 1.75%. All three challengers would also have failed the fixed
rules. These observations demonstrate that the model updated its estimates,
without establishing that its learned margin prevented an otherwise unsafe
pass. Trial 2 peaked at 526.70 tok/s at 16 users in the second order. This
vetoed peak remains distinct from the admitted G1 peak of 524.43 tok/s in
this study.

Four additional attempts were allowed after the controller restart. It
ran three and paused automatically for an hour after the third distinct
veto against G1. The paid run ended without waiting for a re-probe.
Only one generation was promoted on hardware. The separate controlled
[loop test](../tests/engine/test_generations_loop.py) verifies two successive
promotions followed by three vetoes, and rejects a failed startup canary.
The pause describes the recent search within the finite reduction family.
It cannot establish absolute hardware saturation.

**Recovery audit.** A separate process replayed the same winner and
cooldown after all four trials. On a private copy it rejected damage to
eight artifacts, recovered a verified backup and isolated a substituted
device digest. Importing the 12 trial entries into an empty journal granted
no activation. A real G1 restart completed two canary answers in one paired
call and reported 246 compact rows including startup. An injected managed
session failure withdrew G1 on that copy. Restoring the older journal
failed closed. Loading the post-withdrawal backup then started the frozen
G0 worker, which answered correctly with zero grouped calls and zero
compact or fallback rows. The live journal was unchanged. These three
answers are outside the timed comparisons.

## 2026-12-18 · Composing CUDA and scheduling changes after G1

A fresh NVIDIA A40 ran the same Qwen3.5-35B-A3B Q4_K_M workload, with
a new code and device binding. The archived pass nominated the 256 × 64
reduction. The local worker had to qualify again from G0. The
[search protocol](GENERATIONS.md#composing-strategies-on-sm86) records
the strategy space, admission rules and CPU fit. See the
[measured results](../lab/portable_gpu/results/a40-35b-evolution-20261218.json)
for both controls, thresholds, native manifests, held-out observations,
verification hashes and the rollback audit.

Every comparison used six fresh loopback workers in A/B/AA and B/A/AA
order. A and AA were the frozen immediate incumbent. Each rate below is
aggregate output tokens/s. The TTFT columns are median milliseconds to
first token. Control rates use the higher rate and control TTFT uses
the lower median independently. Percentages use unrounded inputs.

| Candidate | Parent | Seed | Control | B | Gain | Control TTFT | B TTFT | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| G1 | G0 | 44021 | 327.37 | 353.86 | +8.09% | 250.33 | 226.33 | Pass |
| G1 | G0 | 44117 | 328.51 | 355.76 | +8.30% | 250.32 | 211.94 | Pass |
| Strategy 1 | G1 | 44021 | 356.57 | 368.12 | +3.24% | 183.44 | 204.20 | Veto |
| Strategy 1 | G1 | 44117 | 356.49 | 366.52 | +2.81% | 188.08 | 216.03 | Veto |
| Strategy 2 | G1 | 44021 | 355.20 | 364.28 | +2.56% | 204.70 | 199.46 | Veto |
| Strategy 2 | G1 | 44117 | 355.47 | 365.68 | +2.87% | 199.13 | 204.79 | Veto |
| Strategy 3 | G1 | 44021 | 358.49 | 365.70 | +2.01% | 183.86 | 217.59 | Veto |
| Strategy 3 | G1 | 44117 | 356.39 | 364.16 | +2.18% | 204.39 | 231.56 | Veto |

**What Dream generated.** Each strategy inherited the qualified reduction,
paired prefill and compact selection. All used two rows per block, stock
graph settings and admission-order dispatch. The first combined an MMQ
column floor of 24, stripes of 8 and the column writer. The second used a
floor of 16, stripes of 32 and the original writer. The third kept the
original column estimate and used stripes of 8 with the column writer.
The selected strategies were proposals 14, 17 and 18 in zero-based screen
order. All three came from the combinations generated after the single
changes. Each search used newly measured costs. The three screens covered
29 distinct plans including the baseline across 60 measurements. All
matched their reference token and stop digest. Each specialized library
also matched on a separate confirmation probe.

**Decision.** All 12 subsequent A and AA workers reported the G1 CUDA
digest. All 24 timed workers returned correct answers on all 2,544 graded
requests, including repetitions, with zero compact fallbacks. Each worker
answered 88 copy and 18 quality requests. This workload does not establish
general accuracy. Every strategy cleared its aggregate throughput margin
in both orders. All three incurred latency or per-load regressions. For
example, strategy 2 improved aggregate median TTFT in the first order
while its p95 rose from 649.86 to 651.78 ms. The rule vetoes even a small
observed regression. It cannot establish that such a small difference is
statistically significant.

The best candidate aggregate rate was 368.12 tokens/s in a vetoed trial.
The two rates at G1 qualification were 353.86 and 355.76 tokens/s. At
16 requests the best B rate was 526.42 tokens/s during G1 qualification.
These records concern different loads and decisions. No G2 was admitted.

The controller accumulated 90, 180, 270 and 360 reduction calibration
points. The watcher margins entering the four trials were 1%, 1%, 1.38%
and 1.61%. After the last veto the margin reached 1.75%. Another process
asked for one more learning round. It observed three distinct vetoes
against G1 despite identical reduction shapes and paused before compiling.
The one-hour cooldown says nothing about the absolute hardware limit.

**Recovery.** The learning attempt during cooldown produced an identical
set of trial files and status. On a private journal copy the audit zeroed
five distinct stored artifacts, verified that selection failed closed,
restored the backup and isolated a substituted device identifier. This
simulated a device switch. Importing the twelve new events transferred
no activation. A real G1 restart answered both canary requests in one
paired call. An injected session failure withdrew G1. The pre-withdrawal
backup could not revive it. The restored G0 process answered the canary
with zero grouped calls and zero compact or fallback rows. The live
branch stayed intact. The canaries are excluded from performance totals.

## 2026-12-18 · Latency-targeted CUDA Dream on A40

The [results and records](../lab/portable_gpu/results/a40-35b-ttft-20261218.json)
cover one fresh SM86 binding of Qwen3.5-35B-A3B Q4_K_M. The
[latency objective](GENERATIONS.md#target-time-to-first-token-on-sm86)
was enabled with `--evolve --ttft`. A historical archive supplied the
256 × 64 reduction proposal. Its performance values were excluded.
The study measured the original and the proposed G1 again. After that
promotion all twelve A/AA controls loaded the frozen G1 CUDA image.

Each row below gives the candidate's output rate, then relative gains
against the stronger control for that metric. Positive TTFT gains mean
less waiting. Within a cell the first number is A/B/AA (seed 44021),
the second B/A/AA (seed 44117).

| Comparison | B output tokens/s | Output gain | Median TTFT gain | p95 TTFT gain | Watcher |
| --- | ---: | ---: | ---: | ---: | --- |
| G1 vs G0 | 355.34 / 354.67 | +8.86% / +8.66% | +23.53% / +13.00% | +24.04% / +26.87% | Passed |
| Candidate 1 vs G1 | 378.79 / 378.66 | +6.97% / +6.94% | +3.26% / −15.95% | +11.40% / +8.73% | Veto |
| Candidate 2 vs G1 | 378.14 / 379.87 | +6.43% / +6.95% | −4.45% / −10.78% | +14.53% / +11.93% | Veto |
| Candidate 3 vs G1 | 375.61 / 375.84 | +5.67% / +5.56% | +4.32% / −0.55% | −3.13% / −6.98% | Veto |

The first two candidates used triples and a tile floor of 24. They
differed in stripe (8 or 32), writer (packed or original) and queue wait
(2 or 0 ms). Candidate 3 retained pairs and the default tile estimate,
with stripe 8, packed writes and 4 ms. All used burst admission. During
the timed runs the first candidate waited 7 and 5 times, with 5 joins in
each order. The third waited 4 and 5 times with 4 and 5 joins. Candidate 2
never waited. These counts exclude warmup.

Each of the three screens used 17 direct probes followed by one
confirmation on the specialized library. All reproduced the reference
token and stop digest. In the first screen the nominee reached about
304 ms at width 16 compared with 363–364 ms for the incumbent. This
width-specific improvement did not predict the aggregate HTTP median.
The second HTTP order gave 229.54 ms against the better 197.96 ms
control. The per-width and short question checks also vetoed regressions.
These strict vetoes make no claim of statistical significance.

All 24 timed workers graded 88 copy and 18 quality requests correctly,
including repeated tasks (2,544/2,544 total, 432 on the quality panel).
No compact fallback occurred. This accuracy result applies only to
these tasks. The highest candidate aggregate rate was 379.87 tokens/s
and the highest width-16 rate was 569.62 tokens/s. Both are diagnostic
records from vetoed trials. The approved generation remained G1. The
controller trained on 90, 180, 270 and 360 calibration entries in turn.
Three different vetoes on the same parent triggered the one-hour
cooldown. That is a search plateau for these plans on this binding.

A new invocation observed the cooldown and produced an identical
unpacked study. The recovery audit exercised five damaged artifacts and
a simulated hardware switch (changed device digest). Twelve imported
journal entries conveyed no execution authority. On a private copy the
restarted G1 answered both canary requests in one pair. A managed-session
failure withdrew G1 and blocked a stale restore. The original G0 worker
then answered a canary with full logits and no grouped prefill. The
original study remained unchanged. No physical GPU swap was performed
in this audit.

## 2026-12-18 · Post-study diagnostics and Dream

The preceding 35B study used `ttft-v1`. After the study closed, the
same A40 ran separate direct probes on the four frozen binaries, with
G1 repeated at the end. Each of the five probes returned the same digest
of 92 token sequences and stop reasons and used 1,104 compact rows.
Reweighting the individual times to the relative frequency of the HTTP
test gave the following estimates.

| Frozen worker | Pooled median TTFT, ms | Pooled p95 TTFT, ms |
| --- | ---: | ---: |
| G1 at start | 162.00 | 583.05 |
| Candidate 1 | 202.70 | 508.55 |
| Candidate 2 | 202.52 | 507.34 |
| Candidate 3 | 161.29 | 564.38 |
| G1 at end | 161.06 | 583.66 |

The original screen favored the first two strategies at widths 4 and 16.
Pooling the individual observations exposed a median regression in both.
This motivated the [new ranking](GENERATIONS.md#target-time-to-first-token-on-sm86).
These diagnostics do not rerun HTTP, simulate queueing or retroactively
change any decision. The new ranking still needs a fresh full study.
The [kernel experiments](SYNTHESIS.md) are also separate from these records.

A CPU-only Qwen3.5-0.8B trial used the native serving learner in an
isolated state directory, 3 streams and 2 threads. The launcher
pointed the learner at its private Rust build. It served 270 requests
in 75 waves. HTTP completion counts measure delivery, not factual
accuracy. The final live snapshot recorded 84 real updates, 3,323
rollouts and 2,463 synthetic updates. Background work continued up to
shutdown. After a graceful restart the restored counters were 84 and
2,532 real and synthetic updates respectively. Pause and resume succeeded.
The rollback endpoint retained the default because no learned strategy
had qualified. Another completion brought the real update count to 85.
This exercise did not withdraw a live CPU champion.

On a copy of the 270 request records, the revised offline Dream command
evaluated 17 distinct effective schedules at capacity 3, recommending
width 3 with joining and no wait. It stored a simulation proposal in the
experience journal. Both auto and reference service restarts retained the
default despite a legacy Dream file. The proposed p95 of 1.695 s versus
2.957 s and the proposed 10.93 versus 10.71 tokens/s are **simulations**.
No part of that comparison qualifies a serving speedup.

## 2026-12-19 · Offline numerical checks for the proposed fused Q4_K layout

The [isolated MMQ test](SYNTHESIS.md#testing-the-fused-q4_k-specialization-in-isolation)
replayed all four trials of the A40 study and recovered the G1 record.
All 234 expert traces admitted a forward-checked tile reconstruction.
On Linux x86-64, NVCC 12.8.93 linked the original and generated SM86
specializations into separate test programs. Both CPU paths returned
the same bits for all 3,661,824 synthetic outputs across three patterns.
An independent calculation agreed within the documented tolerances.
Fresh-process replay rejected an altered approval flag, a changed data
byte with a valid ZIP checksum and a rehashed nonfinite output in a
rebuilt journal. The experiment grants no activation. GPU arithmetic,
GPU timings and the 35B HTTP impact of this candidate remain unmeasured.

## 2026-12-19 · Instrumented MMQ candidate and generation replay

Replaying the four historical A40 trials reproduced one promotion
across 2,544 answers. The same 117 training and 117 held-out traces
selected row bits 0, 1 and 2. The instrumented header SHA-256 is
`4390a11085f72c5ab58a07a490776eae46eb0bd2ecbe66b2f94b82cf73e8270c`.
NVCC 12.8.93 compiled the isolated Q4_K translation unit for SM86.
The object retained all 192 kernel signatures and exported the layout
digest and launch counter. The checkout was restored afterwards.
Both standalone programs linked and their CPU paths agreed on all
3,661,824 synthetic values. See the [instrumented protocol](SYNTHESIS.md#measuring-the-generated-layout-inside-dream).

A separate integration test uses synthetic device arrays, timings,
probes and HTTP responses. It runs the CPU planner and independent
watcher, restarts the journal, checks device isolation and a damaged
array, and withdraws two controlled promotions. This verifies control
flow only. No full service link, device execution or new 35B measurement
has been established for this header. G1 remains the measured winner.

## 2026-12-19 · SM86 link and restoration check

A private Release build of the llama.cpp tree from llama-cpp-python
0.3.38 used NVCC 12.8.93 with CUDA graphs and fast math. The same Ninja
build switched from the G1 reduction shape [256, 64] to the layout
screen, a fixed stripe-8 specialization and back. The instrumented
header came from the 234 recorded routing traces above. The stripe
was a compile fixture. No new plan was qualified.

All four builds linked and retained the 192 Q4_K kernel signatures.
The specialized library exported the exact plan and header digest.
The restored library lost all three experimental markers. Its only
differences from the initial CUDA library were 15 bytes in three
temporary compiler filenames in the ELF string table. Frozen images
retained their original hashes throughout. Separate processes loaded
all five libraries for each stage, read the host markers and reopened
the frozen parent. The loader used the CUDA driver stub with devices
hidden. No CUDA kernel or language model ran in this check.

The [v3 isolated programs](SYNTHESIS.md#measuring-the-generated-layout-inside-dream)
linked and produced identical CPU results on 3,661,824 synthetic values.
An independent numerical check passed. The historical 35B export
round-tripped all 69 selected files unchanged and replayed one promotion
across 2,544 answers. Reconstructing all seven metrics for both seeds
and both comparison bases reproduced the source machine's records.
A separate synthetic two-round test retained its
first winner after a controlled regression and transported a 30.9 MB
journal. Neither import granted serving authority. The new layout
still requires GPU validation and both end-to-end comparisons against
a locally qualified parent.

## 2026-12-19 · Learning from disagreement between direct probes and HTTP

A second calculation regraded 2,544 archived responses from the earlier
A40 latency study, rebuilt the two controls for each order and checked
the decisions against the original and the promoted reduction separately.
The three nominations against the same parent all received vetoes.
At width 16 their direct estimates overstated median TTFT gains by
0.158, 0.127 and 0.064 log units respectively.

A chronological diagnostic applied the [new search calibration](GENERATIONS.md)
to these three fixed nominations. The first supplies history only. For
each later nomination, only earlier decisions against its parent were
available. The older protocol provides wave summaries, so this diagnostic
averages them within each width. It cannot reconstruct individual arrivals.

| Mean absolute log error over two later nominations and four widths | Direct | With prior errors |
| --- | ---: | ---: |
| Median TTFT | 0.047799 | 0.038533 |
| p95 TTFT | 0.045337 | 0.042164 |
| Output rate | 0.034322 | 0.034419 |

The output-rate error increased slightly. The improvement for median
TTFT came mainly from width 16. These two historical cases motivated
the change and provide no independent estimate of its future accuracy.
The original rankings and recorded speed measurements remain unchanged.

A separate CPU exercise used 234 recorded routes with synthetic device
and HTTP observations. A slower successor received a veto, the parent
remained active and both comparison groups survived export and replay.
Changing a numeric zero to a Boolean in one arm file caused replay to
reject the evidence. The imported journal granted no serving authority.

## 2026-12-19 · Requalification on a fresh A40

The study used Qwen3.5-35B-A3B Q4_K_M with model SHA-256
`3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375`.
The measurement tree was `280f802696ee8b7994cb885032494cfc00eeb49d`.
It includes a strict check for a positive likelihood interval containing
the reported ratio and ending below 1.005. The new width-dependent
calibration was developed separately and was inactive during this run.

The prior proposal nominated a 256-thread, 64-part reduction. Local
requalification against the original was mandatory. Each comparison
below uses the better of the two reference workers for that metric.
Positive latency gains mean lower times. The numbers cover both order
seeds, with 88 timed copy requests and 18 quality requests per worker.

| Order | Output tokens/s, reference → G1 | Gain | Median TTFT, ms | Reduction | p95 TTFT, ms | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, B, AA | 324.329 → 353.476 | 8.99% | 253.019 → 228.603 | 9.65% | 880.769 → 658.194 | 25.27% |
| B, A, AA | 323.405 → 353.072 | 9.17% | 254.804 → 206.514 | 18.95% | 862.562 → 625.403 | 27.49% |

The six workers produced 636 correct responses including 108 quality
responses. Answers and token counts agreed across arms within each
order. A separate CPU calculation from the raw requests reproduced all
seven metrics by load and the decision. The controller replayed this
first promotion before allowing a subsequent layout trial. The local
winner was tied to the measured device and software.

### Isolated device results and nomination

The controller selected bits 0, 1 and 2 from 234 held-out and training
routing traces. NVCC 12.8.93 compiled the stock and instrumented CUDA
workers for SM86. The independent CPU check reproduced the numerical
test using the actual 3,661,824 device outputs and the hash-matched
host array. All six workers agreed bitwise within each output type.
Each candidate arm recorded 150 launches of the layout kernel.

| Order | Workload 1 time reduction | Workload 2 | Workload 3 |
| --- | ---: | ---: | ---: |
| A, B, AA | 9.927% | 7.954% | 9.017% |
| B, A, AA | 9.996% | 7.987% | 8.996% |

The isolated inputs are synthetic. These timings apply to the kernel
only and do not enter service records. After 15 direct probes including
two parent controls and finalist repeats, the CPU search nominated
stripe 8 with burst 1. The proposal referenced the exact G1 decision
and 180 calibration rows from both generations.

### Paired G2 verdict against the frozen G1

| Order | Output tokens/s, G1 → candidate | Gain | Median TTFT, ms | Reduction | p95 TTFT, ms | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, B, AA | 356.821 → 376.614 | 5.55% | 207.214 → 193.457 | 6.64% | 637.198 → 633.164 | 0.63% |
| B, A, AA | 357.994 → 376.346 | 5.13% | 188.120 → 212.237 | −12.82% | 630.862 → 604.016 | 4.26% |

The watcher vetoed this nomination with 22 reasons. At width four,
median TTFT rose from 132.44 to 149.40 ms and from 135.28 to 149.01 ms.
The p95 increased from 171.81 to 205.83 ms and from 177.12 to 205.66 ms.
Quality-panel latency also regressed. The first order lost 0.22% output
rate at width two. There was no second promotion.

A separate calculation reproduced all metrics for both baselines and
seeds. All 1,272 responses including 216 quality checks passed grading.
The worst upper endpoint of the likelihood intervals was 1.002325
rounded upward. No fallback was observed. The new comparison used fresh
G1 controls. Multiplying percentages across these two studies would not
be a measured gain against the original. The combined nomination changed
both kernel and scheduling, so these results cannot attribute a regression
to either change alone.

### Recovery and cost controls

A fresh process replayed the two decisions. The portable journal
contained seven entries. A different device digest isolated the new
branch. This check changed an identity field and did not move the study
to a second physical GPU. Corrupting six blobs together blocked use of
the test copy. Restoring a verified backup recovered it. A deliberate
session exception on a real G1 worker withdrew G1 in that copy, blocked
a stale pre-withdrawal backup and started a checked stock worker.
The live journal was unchanged throughout the audit.

Three short provisioning attempts ended before setup or measurement.
The fourth completed a single study. A local controller interruption
was recovered by monitoring the existing first job under the same lease
and provider cutoff. The provider deleted the worker after the audit.
The reservation remained blocked while its rate was still reported,
then cleared after two empty inventories with zero account spend rate.
The cumulative conservative ledger reached USD 11.03 of USD 43.50,
including earlier work. Provider billing buckets were incomplete.

### Reading the A40 veto by load wave (19 December 2026)

With four concurrent requests the two direct probes of the second
nominee reported pooled median first-token times of 116.88 and
117.54 ms. The specialized probe measured 116.85 ms. The two HTTP
orders measured 149.40 and 149.01 ms. These clocks cover different
paths. The direct probe starts with an available batch and cannot
measure arrivals through the service.

Across the six HTTP workers, 5 of 24 four-request copy waves had a
76.19–77.72 ms gap between the two earliest first tokens. In the
other 19 waves the gap was 0.07–0.64 ms. All five large gaps occurred
on the increasing sweep, three in eight nominee waves and two in
sixteen control waves. The archive cannot identify the queue state
at those instants. Four prompts of 149 tokens fit inside the ordinary
1,024-token budget. The burst option cannot widen this group, and
the nominated wait was zero.

Applying the new [search rule](GENERATIONS.md#learning-queue-waits-and-cuda-launch-geometry)
retrospectively suggested native dispatch for two columns and stripes
of 8 and 32 row blocks for four and eight columns respectively.
A private NVCC 12.8.93 build linked the SM86 parent, search library,
specialization and restored parent. Each contained the same inventory
of 192 Q4_K instantiations. In 57 fresh processes a driver stub allowed
the host launcher to be checked at column counts 0 through 32, including
all 27 search configurations and the same overrides against the fixed
specialization. Rebuilding the parent changed 11 bytes in three temporary
names in the ELF string table. The original frozen parent reopened
unchanged. No new GPU kernel ran in this check.

Separately, a local 0.8B CPU service completed one warmup and waves of
2, 4, 8, 4 and 2 requests. All 21 short answers and all completion
counts matched. A transfer test used 234 recorded routing traces with
synthetic timings and device results. It retained the first decision
after a simulated regression and rejected a mistyped HTTP counter.
Neither exercise provides a 35B measurement or authorizes the new
specialization. The second 35B nomination remains vetoed.

### Frozen MMVQ checks and column startup (19 December 2026)

NVCC 12.8.93 compiled the isolated [MMVQ worker](../lab/portable_gpu/mmvq_oracle.cu).
Three separate CPU processes loaded the generic reference, the frozen
[256, 64] predecessor and the frozen [0, 8, 32] column specialization.
A CUDA driver stub permitted loading. GGML dequantization and host
arithmetic produced identical bits across the three runs for 361,777
outputs from 20 synthetic cases. The independent integer reference
matched all unfused outputs exactly. Maximum absolute SwiGLU error
was 4.77 × 10⁻⁷. Device kernels and CUDA graphs remain untested on
this specialization. Its CPU report was rejected as GPU evidence.

A separate lifecycle test used the earlier 234 routing traces, loopback
HTTP replies and synthetic counter and timing data. The test committed
two fixture decisions, exported and replayed their journal, detected
six damaged blobs, isolated a changed device digest and reopened the
immediate predecessor on a managed failure. The startup waves went from
2 requests to 2, 4 and 8, repeated those widths on restart and returned
to 2 on rollback. A stale backup could not restore the withdrawn decision.
The test also rejected a four-column counter stuck at its earlier value.
These checks confer no new 35B performance result.

### 2026-12-19 · Replaying a column screen before an A40 trial

A local exercise used the 234 archived routing traces, Rust planner,
signed memory, loopback service and simulated timings and dispatch.
A losing mixed grid stopped before specialization. Both the journal and
the previous generation bundle remained identical. A subsequent synthetic
selection passed the exercise including restart, six damaged blobs,
a changed device identifier and rollback. None of this measures a GPU.

NVCC 12.8.93 compiled the second frozen MMVQ probe. Frozen generic,
incumbent and column-map libraries agreed on 369,121 host values
per image. Maximum absolute error against the independent integer
reference was 4.76837158203125e-7. The watcher refused this host report
as CUDA evidence. See [graph replay requirements](GENERATIONS.md).

### 2026-12-19 · A40, one requalified 35B generation and one stopped search

The measurement source was private tree
`84381eb8715854c0c285c8473be2b939a3a2b9ad`. Qwen3.5-35B-A3B Q4_K_M
(GGUF SHA-256 `3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375`)
ran on one NVIDIA A40, 46,068 MiB, driver 595.112.07, llama-cpp-python
0.3.38 and 16 slots with context 1,024. The CPU controller took the
previously qualified [256, 64] reduction as a seed. Each order used
the original worker twice, A and AA. The table uses the faster control
separately for each metric. The time columns report the median time
to first token for the 88 regular requests per arm.

| Order | Original tokens/s | G1 tokens/s | Gain | Original ms | G1 ms | Reduction | p95 reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A, B, AA | 325.724 | 353.198 | 8.435% | 249.202 | 229.665 | 7.840% | 24.391% |
| B, A, AA | 326.492 | 352.160 | 7.861% | 250.540 | 230.783 | 7.885% | 25.291% |

G1 qualified locally. An independent check reconstructed both orders
from the raw responses. All 636 answers passed, including 108 mixed
quality requests. Counts include repeated tasks across the three arms.
The journal export cannot activate a worker on another machine.

G1 left 14 and 16 regular requests unpaired. In both orders every
two-request wave paired successfully, while every 16-request wave
left two requests unpaired. IronMule proposed a 2 ms wait and generated
a column map of [0, 8, 8] from the current device timings. Both map
probes recorded 880 striped launches in each of the two four-column
and two eight-column waves. The other six waves recorded zero.
Across 17 direct probes the uniform eight-block plan with packing
and burst enabled won the repeated comparison. Its score was
-0.029447544 versus -0.026429485 for the mixed map, with lower better.
These scores are search costs. The direct probe runs with all inputs
present and cannot measure the HTTP wait.

The guard stopped the run before specialization. There was no second
HTTP comparison, frozen MMVQ device report, second promotion or live
rollback test on this lease. The original A40 was released. The
post-study controller now remembers a verified local stop across
restarts. Its effect on a new GPU experiment remains unmeasured.

### 2026-12-19 · Learning when to wait for a prefill partner

The previous A40 Qwen3.5-35B-A3B Q4_K_M G1 recordings left 14 and
16 of 88 regular prompts outside grouped prefill in the two orders.
All eight width-two waves had full coverage. Each of the four
width-sixteen waves left two prompts unpaired. At width four, four
fully paired waves had a median of wave TTFT medians of 129.44 ms.
Four waves missing a pair had 148.55 ms. At width eight just one
wave had full coverage. The logs cannot identify the initial queue
depth, the cause of a miss or the effect of a different wait.

A controlled CPU experiment supplied two matching observations of a
600 microsecond gap after three requests, with one pair missed. The
new [arrival policy](GENERATIONS.md#learning-queue-waits-and-cuda-launch-geometry)
selected 2 ms at depth three and zero elsewhere. The paired layout
used stripes [0, 8, 32] in this synthetic search. NVCC 12.8.93 linked
a private SM86 build with all 192 Q4_K instantiations preserved.
Across 57 fresh processes using a driver stub, the variable screen
followed 27 configurations and the specialized plan kept its marker
and column choices under all 27. The rebuilt parent had the same
generated source and a different library digest. The last process
reopened the actual frozen parent.

A model-free streaming backend exercised the production HTTP server,
scheduler and recorder over loopback. Each policy saw 79 requests in
20 waves. The no-wait control retired 32 groups, the proposed map 31
and the singleton-only test map 28. The learned rule waited four
times and accepted one partner. Timing depends on thread scheduling.
These checks cover queue behavior only. A random GGUF failed the
reference quality gate and supplied no training examples.

Two synthetic lifecycle runs used 234 saved routing traces, the Rust
planner and independent replay. After a rejected screen, reopening
the journal skipped its rebuild. A different controlled screen
advanced the fixture to its next generation. A rollback reopened its
immediate parent. Six damaged artifacts, a stale restore and a
changed device digest could not authorize reuse. No GPU kernel,
model accuracy or serving improvement was measured for this change.

### 2026-12-19 · Keeping a later decision after a partial restore

A synthetic journal with two local promotions still had both records
when an older signed pointer alone made the previous controller load
generation one or zero. The [revision check](GENERATIONS.md#recovering-the-active-generation)
now rejects both isolated restores. A separate test rolls back the
confirmation alone and checks revisions after a veto and an error.

Nine local subprocesses exited abruptly, one at each durable write
for a promotion, veto or withdrawal. Restart selected the side of the
swap present on disk. An interrupted withdrawal with its seal already
written blocked the old worker. Retrying an incomplete decision kept a
single journal entry for it. These are process-exit tests on the local
filesystem. They cannot establish disk behavior after loss of power or
detect a coordinated restore of all private state.

### 2026-12-19 · Recovering a Dream trial without measuring it twice

A child process exited with code 77 after appending a passing synthetic
decision and before updating the pointer. Both versions reopened
revision zero. The old report counted one trial and one record. The
[updated report](../lab/portable_gpu/generation_records.py) counted zero
of each and retained the original append. A subsequent completed trial
exported only its confirmed dependencies.

The [recovery tests](../tests/engine/test_generation_recovery.py) stop
child processes after preparation, pointer replacement, confirmation,
writing the final status and writing the portable export. After a
promotion, an interrupted veto kept the same winner, raised the watcher
threshold once and retained a separate record for the parent comparison.
A new device profile in the same directory originally failed recovery
because the controller counted the other device's trial. After the fix,
the first profile reached its second synthetic generation and the other
retained its own first. Both exports independently replayed. Tests with
reduced transport budgets kept a valid local decision available while
blocking export. The production size limits are unchanged.

Three withdrawal interruptions exercised the seal, prepared receipt
and pointer replacement. A retry reached the direct parent exactly once.
An altered withdrawal time kept the worker blocked. The receipt can
distinguish an immediate retry during a pending transition. Once a
transition is fully confirmed, another rollback is a new request.

A separate CPU lifecycle used 234 stored routing traces, the native
planner, a loopback server and synthetic device, timing and answer data.
A fresh process finished the second committed decision after an injected
interruption. The 20 existing files and private journal were unchanged.
The CPU export matched the regular 38-member ZIP byte for byte and
replayed 1,272 fixture responses without import authority. An isolated
copy rejected six damaged blobs, a stale database, a replaced pointer,
a replaced or missing revision and a changed device identity. The
managed-session failure returned to the direct parent. These tests cover
process failure and device identities. They supply no model performance,
physical hardware switch or power-loss measurement.

### 2026-12-19 · Replaying a veto and generating a different CUDA layout

The CPU replay of the archived A40 comparisons reproduced three fits
with 90, 180 and 90 calibration points. In the last study the original
prediction was `[512, 32]`. The prior experiment nominated `[256, 64]`.
Replaying the fits granted no permission to serve. For a fresh binding
the controller can recheck an earlier shape and, after qualification,
reuse routing labels. It still measures every local candidate.

On a synthetic 35B service fixture, a candidate improved aggregate throughput
but raised median first-token time at four clients from 50 to 56 ms in both
orders. The independent watcher vetoed it. A new invocation started with the
same G1 parent. Using the 234 archived routing traces it changed the Q4_K
row bits from `[0, 1, 2]` to `[0, 1, 3]` and retired the unsuccessful
2 ms wait at depth three. A fresh CPU replay recovered pass, veto, pass
across 1,908 fixture replies. These times and promotions are simulated.

NVCC 12.8.93 compiled the new expression and the stock control for SM86.
The host checks covered 3,661,824 values. The linked parent, screen,
specialization and restored build retained 192 Q4_K instantiations each.
A driver stub checked 57 separate library loads, including all 27
column configurations for the screen and specialization. These checks
exercise code generation, linking and host dispatch. They do not execute
the new kernel on a GPU.

The model-free HTTP test covered 237 requests across 60 waves. V2 samples
successful insertion under the FIFO mutex, then checks independent
coverage in both controls before proposing a longer wait. A separate
scripted service test with a real private journal withdrew a failed
worker, rejected a failed parent canary and reopened the original.
Only healthy endpoints were announced. A competing revision stopped
recovery. See [running and recovering a generation](GENERATIONS.md).

## 2026-12-19 · Hardware changes and local monitoring

The offline compiler used 90 RTX A6000 calibration timings to synthesize
three independent reduction kernels plus the finish kernel. NVRTC and
ptxas 12.8.93 compiled and assembled all four for SM80, SM86, SM89, SM90
and SM120. The checks distinguish the SM120 CUDA ELF ABI from earlier
formats. This validates generation and compilation only. The strategy
search still targets SM86.

A CPU-only CMake and Ninja test compiled a native executable, reopened
the sealed build, relinked a source change and rejected a simulated CPU
change. The read-only [study dashboard](GENERATIONS.md#watch-a-study-locally)
replayed a completed comparison and kept a pending verdict out of the
scores. Changing one byte of an HTTP control cleared the cached result.

## 2026-12-19 · RTX A6000 with Qwen3.5-35B-A3B Q4_K_M

The [aggregate evidence](../lab/portable_gpu/results/rtx-a6000-35b-20261219.json)
records two complete trials on a 48 GB RTX A6000, a different physical
device from the A40 with the same SM86 compute capability. A prior A40
result suggested a reduction shape. Fresh local calibration independently
selected the same 256 threads and 64 parts. The A6000 started with an
empty journal. Each row uses the better of A and AA separately per metric.

| Trial | Order | Output tokens/s | Median TTFT in ms | p95 TTFT in ms |
| --- | --- | ---: | ---: | ---: |
| G1 against original | A/B/AA | 373.08 → 403.15 | 223.37 → 204.21 | 772.07 → 610.15 |
| G1 against original | B/A/AA | 371.79 → 404.03 | 226.70 → 198.36 | 786.13 → 544.58 |
| G2 trial against G1 | A/B/AA | 405.65 → 423.36 | 196.05 → 169.25 | 534.37 → 569.43 |
| G2 trial against G1 | B/A/AA | 403.13 → 424.05 | 202.74 → 167.37 | 595.62 → 528.70 |

G1 passed. The two trials covered 1,272 verified answers, including 216
mixed answers. The largest upper bound on the perplexity ratio was
1.002325 rounded upward, below 1.005. G2 used 17 direct probes, a
4 ms wait at depth one, a 32-wide stripe and layout bits [0, 1, 2].
Both orders cleared the learned throughput floor of 3.004323% and the
aggregate median requirement. The watcher vetoed G2. At width eight
median TTFT regressed 3.05% and 1.60%, on mixed requests 13.14% and
7.64%. Aggregate p95 also regressed 6.56% in the first order.

In each order, 6 of 8 prompts were paired in the single partially paired
wave. Both central samples in the median over 32 requests came from that
wave. The mixed quality waves had no remapped layout calls. The earlier
FIFO clock measured submission, so it cannot establish when a neighbor
entered the queue. The original source, G1 evidence and journal prefix
matched after the veto. A restart, isolation by changed device identity,
six damaged artifacts and refusal of a stale restore were checked. On
a disposable copy the qualified worker was withdrawn and the original
worker was reopened and checked.

The hardware run used the earlier `fifo-arrivals-v1` and
`committed-trial-v1` implementation. A retrospective CPU calculation
identified width eight as a repeated loss over one percent, proposed
zero wait and selected [0, 1, 3] after excluding the prior header. The
new queue and panel logic still require fresh end-to-end qualification.
Successful compilation, retrospective scoring and model-free HTTP
traffic carry no promotion authority.

A separate CPU-only replay of three synthetic trials under the new
queue and panel policies kept the same parent after a veto. The next
nomination changed the generated layout from [0, 1, 2] to [0, 1, 3],
dropped the 2 ms wait and selected burst mode. The simulated worker
passed the fixture. The archived replay verified all 1,908 synthetic
responses without authorizing a worker. In a separate model-free
loopback run, 237 real HTTP requests covered 60 waves. The nonblocking
scan admitted 12 extra requests in the zero-wait arm and 5 in the
timed arm. No GPU or model was used for either CPU test.

## 2026-12-19 · Mixed short prompts on a fresh RTX A6000

One paired Qwen3.5-35B-A3B Q4_K_M study ran on an RTX A6000
(49,140 MiB, SM86, driver 595.112.07) with an Intel Xeon Gold 6342.
The measured source tree was `e16b704395316e0c203087d8d081c6127bf2c7b0`.
Use the better of A and AA separately for each metric in each order.
Regular throughput covers 88 copy requests per arm. The two mixed
waves contain 16 and 2 additional arithmetic, fact and extraction
requests. Mixed throughput below was recomputed from those requests.

| Trial | Order | Regular tokens/s A / AA / B | Rate gain | Median TTFT change | Mixed rate gain | Mixed median TTFT change |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| G1 vs original | A/B/AA | 374.09 / 375.75 / 405.60 | +7.94% | −4.26% | +16.27% | −17.68% |
| G1 vs original | B/A/AA | 375.75 / 376.08 / 406.30 | +8.03% | −6.74% | +14.26% | −10.12% |
| G2 vs G1 | A/B/AA | 406.16 / 403.88 / 419.14 | +3.20% | −12.68% | −9.55% | +21.95% |
| G2 vs G1 | B/A/AA | 404.69 / 403.73 / 422.49 | +4.40% | −8.23% | −8.07% | +8.06% |

G1 began with an empty local journal. The 256×64 proposal matched
the unseeded fit on 90 observations. G2 used 180 training observations
and 234 archived routing examples. The controller generated the
layout using bits 0, 1 and 2. It ran 21 direct probes including
controls and repeats, covering 14 different candidates. At the selected
decode configuration both wider short caps failed greedy and staggered
output checks on both repeats. Four also changed the ten-wave probe
digest. The HTTP candidate used pairs, stripe 32, packed input, burst
mode and no extra wait. Wider short batches never served this trial.

Each trial matched 636/636 answers, including 108 mixed. The largest
perplexity ratio upper bound was 1.0023243. G2 failed both orders on
mixed median and tail TTFT and completion latency. Median TTFT at
concurrency two also regressed twice. The veto preserved G1. On a
private copy the audit verified restart, isolation by changed device
identity, six corrupt artifacts, rollback to the original and refusal
of stale restore. No worker was imported. There was no second physical
GPU in this experiment.

The follow-up `short-prefill-v2` controller additionally protects all
three mixed throughput metrics and filters invalid staggered samples
from column synthesis. It supports switching from a long-triple parent.
When only pairs remain eligible, it checks the other burst setting at
the same decode configuration. A CPU diagnostic using the 21 recorded
observations requested one more burst-off sample. The newer policy has
CPU coverage only. No timing was filled in and no G2 was qualified.

The conservative cost was USD 0.72 including a USD 0.02 provisioning
failure before any workload. Both leases ended. RunPod billing was
partial at the time of the check.

## 2026-12-19 · Paired Burst comparison and two autonomous retries on RTX A6000

The measured source tree was `f7b3e7a369b47d0d9e3688e57bfdabf3bd6a717f`.
The RTX A6000 had 49,140 MiB, SM86 and driver 595.112.07. This host
used an AMD EPYC 7543. The earlier Intel host supplied a configuration
hypothesis only. G1 qualified locally from an empty journal with the
same Qwen3.5-35B-A3B Q4_K_M model, 256 threads and 64 parts.
Every trial used A/B/AA and B/A/AA, with B against the stronger of A
and AA independently for each metric. The first row compares against
the original. All three other rows compare against freshly measured G1.
The pairs below are in measurement order. A negative time change is faster.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 | +8.29% / +8.86% | −8.97% / −17.83% | +18.45% / +15.19% | −20.02% / −19.78% |
| Burst off, packed columns | +2.75% / +2.13% | −13.73% / +12.56% | −4.04% / +0.46% | +7.94% / +9.21% |
| Autonomous 1, burst on, packed | +4.16% / +5.23% | −11.26% / −22.92% | −3.51% / −4.77% | +24.39% / +4.73% |
| Autonomous 2, burst on, unpacked | +3.66% / +4.15% | −9.04% / −6.14% | −2.70% / −1.90% | +10.36% / +6.15% |

The first nomination was fixed. Six fresh device probes bracketed both
admission settings with G1. The ten-wave burst counters were 0, 4, 0,
0, 4, 0. Direct median TTFT differences between off and on changed sign
in both arrival splits when the order was reversed. The two short splits
do not exhaust the ordinary budget. Only the burst-off variant entered
the first HTTP comparison. Each autonomous follow-up used a new
screen, with 21 and 22 probes and both earlier vetoes available by the
last attempt. Training grew from 90 to 180, 270 and 360 observations.
All three candidates used stripe 32 and layout bits 0, 1, 2. Their HTTP
workers recorded 1,560–1,716 remapped layout calls on regular loads and
zero on mixed loads per order. A regular gain cannot be extrapolated
to the shorter prompts.

The full HTTP comparisons matched 2,544 of 2,544 responses including
432 mixed responses. The maximum perplexity ratio upper bound was
1.0023243. Separate direct probes rejected wider groups and the early
admission variant before HTTP. On both autonomous screens, each early
admission repeat exercised both splits, matched the ten-wave output
and changed the combined staggered output. The receipt cannot identify
the affected split. All three HTTP nominations failed the mixed median
in both orders. The watcher retained G1 and paused the search after
three distinct vetoes. A pause does not establish a hardware ceiling.

The subsequent `staggered-lead-v2` extension records both ordered
split fingerprints and can generate a second, depth-limited strategy
when only the shallow split repeatedly changes answers. It has CPU
coverage only. With manually enabled grouping on Qwen3.5-0.8B, 85
completed requests matched the plain, paired and unrestricted early
variants, including stop reasons. Under scripted arrivals, 10+6 needed
23 native calls versus 24 for pairs. Without later arrivals, widths 5,
7 and 15 each used one extra call. These are execution counts. The
extension has no 35B speed result or authorization to serve.

The isolation audit restored G1 after restart, checked eight damaged
artifacts, blocked missing history, isolated a changed device identity
and rolled the worker back to the original on a private copy. Stale
restore was blocked. The original journal stayed unchanged. The
provider confirmed shutdown. One rental was accounted for at USD 0.92
including a margin. Hourly billing was still partial at verification.

## 2026-12-19 · Generated short and long CUDA layouts on RTX A6000

Qwen3.5-35B-A3B Q4_K_M ran on an RTX A6000, SM86, driver
595.112.07, with a Xeon Gold 6342. The measured tree was
`605dd2f3bd2cf5d4a2ad8940aa701db1e4fe3a77`. The [paired measurements](../lab/portable_gpu/results/rtx-a6000-mixed-cuda-20261219.json)
include the model digest, raw per-load metrics and control orders.
The new journal qualified a 256 × 64 reduction locally. Prior advice and
the CPU model on 90 new calibration samples agreed on that shape.

Each cell shows the change against the stronger of A and AA in A/B/AA
and B/A/AA order. Negative time changes are faster. All successor trials
started from the same local G1. Only the first row passed.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +7.62% / +7.88% | -7.03% / -6.53% | +18.60% / +11.78% | -23.65% / -6.50% |
| Trial 1 vs. G1 | +4.68% / +4.66% | -7.27% / -8.90% | -7.96% / -2.81% | +14.08% / +3.29% |
| Trial 2 vs. G1 | +5.31% / +5.26% | -14.93% / -16.45% | -9.40% / -5.62% | +23.53% / +2.95% |
| Trial 3 vs. G1 | +4.58% / +4.56% | -19.92% / -16.68% | -5.80% / +1.18% | +9.52% / +1.51% |

The short J=8 expression changed after the mixed first-token vetoes.
The CPU used 117 training and 117 holdout traces projected to the
short fixture. Each nominated layout was built and run on the device.
Counts below refer to 16 and 2 mixed HTTP requests in each order.
The stripe vector gives the choices at 2, 4 and 8 columns respectively.

| Trial | Training rows | Probes | J8 bits | Stripe | Burst | J8 calls 1 | J8 calls 2 |
| --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| 1 | 180 | 24 | [0, 1, 2] | 32 | 1 | [390, 78] | [429, 78] |
| 2 | 270 | 24 | [0, 1, 3] | 8 | 1 | [468, 78] | [390, 78] |
| 3 | 360 | 25 | [0, 1, 4] | [0, 0, 32] | 1 | [429, 78] | [390, 78] |

The 18 isolated J8 comparisons changed median kernel time by
-4.27% to -2.00% against their faster controls.
Each arm checked 761,856 short-path values. Regular HTTP waves had
zero J8 calls. These kernel times cannot predict mixed HTTP performance.
The scheduler, column geometry and layout changed together. In all six 16-request waves, the candidate had a later earliest TTFT
than the control that finished that wave first. A useful
next comparison keeps the qualified mixed dispatch boundaries fixed
and measures the time spent after prompt processing separately.

All 2,544 HTTP answers passed, including 432 mixed responses. The maximum
perplexity ratio upper bound was 1.0023243.
A separate unrestricted early-start screen matched 2+14 and changed
10+6 outputs twice in all three trials. Those rows were ineligible.
The watcher stopped after three vetoes. Recovery checked restart,
10 damaged artifacts, missing history, a changed device identifier,
rollback on a copy and stale restore. No second GPU was used.
Shutdown was verified. The conservative charge was USD 1.29.

The later `staggered-split-v3` policy can ask for two fresh shallow-only
probes on this failure pattern. It also learns from repeated mixed
capacity losses. Offline replay requested the new probes in all three
cases. With manually enabled grouping on Qwen3.5-0.8B, the four modes
matched on 62 completed requests each across seven scripted CPU cases.
The later policy still needs local 35B qualification.

## 2026-12-19 · Native dispatch on RTX A6000

**The original worker stayed active in this fresh journal.** Qwen3.5-35B-A3B-Q4_K_M answered all 636 requests correctly. In the first order at concurrency two, G1 increased p95 time to first token by 0.45% and p95 end-to-end latency by 2.26%. Either regression vetoes the proposal. Dream stopped before any successor or native-first dispatch comparison.

The two numbers show A/B/AA and B/A/AA against the better control in each order. Negative time changes are faster.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +7.95% / +8.38% | -4.78% / -5.74% | +16.36% / +13.29% | -19.30% / -5.50% |

[Paired results](../lab/portable_gpu/results/rtx-a6000-mixed-queue-20261219.json) · The earlier qualified G1 belongs to its own device history.

In A/B/AA the two-request p95 values for A, B and AA were 110.581, 111.077 and 111.407 ms to first token, and 1106.019, 1131.046 and 1111.938 ms end to end. Only one of the eight two-request G1 copy waves had zero paired prefill calls. Its second request entered the FIFO 4.334 ms after the queue decision. This observation motivates checking late arrivals. It cannot isolate causality.

## 2026-12-19 · Worker admission on RTX A6000

**G1 passed both comparisons on this host. All three successors were vetoed.** IronMule ran Qwen3.5-35B-A3B-Q4_K_M on an RTX A6000 with an AMD EPYC 7543. G1 picked up a late arrival in four of eleven worker waits. All 2,544 HTTP answers passed the task checks. The host changed since the preceding run. These figures measure the whole configuration against controls on this host.

Each cell shows A/B/AA followed by B/A/AA. B is compared with the stronger control for that metric. A negative time change is faster.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +12.97% / +15.45% | -5.79% / -27.87% | +21.02% / +20.54% | -21.88% / -25.47% |
| Trial 1 vs. G1 | +3.52% / +2.80% | +3.96% / +2.48% | -0.45% / -7.87% | +5.38% / +13.04% |
| Trial 2 vs. G1 | +2.58% / +3.00% | +9.25% / +3.63% | -4.13% / -2.19% | -1.04% / +8.66% |
| Trial 3 vs. G1 | +3.70% / +3.90% | -1.72% / -1.49% | +4.59% / -1.32% | -0.75% / -3.13% |

Dream generated three different CUDA layouts for short prompts. Device counters recorded the short path in all 12 mixed candidate waves. Trial 3 reduced median mixed TTFT in both orders, but mixed throughput fell in the second order. With two simultaneous requests its p95 time to first token regressed in both. G1 stayed in the local journal. The private experiment ended without changing a live server.

[Paired results](../lab/portable_gpu/results/rtx-a6000-mixed-pair-20261219.json) · [Generation checks](GENERATIONS.md)

The previous Xeon Gold 6342 comparison ended in a G1 veto. This changed admission policy opened a separate journal and retested the reduction against two original controls in each order. The CPU model fit used 90, 180, 270 and 360 rows. The three successor screens evaluated 24, 23 and 23 direct probes. Split mode 3 matched both staggered streams in the direct checks, but did not satisfy the existing decode projection guard. No paired HTTP candidate used it.

A/B/AA and B/A/AA both failed the concurrency-two p95 TTFT gate for all three successors. In the last trial the excesses were 0.81% and 0.34%. The stronger comparison value can come from a different control for each metric. Successful restart and rollback checks on the study copy do not grant permission to import a worker into serving.

## 2026-12-19 · Paired dispatch on RTX A6000

**One successor improved all seven metrics at concurrency two in both orders. It did not qualify as G2.** On an Intel Xeon Gold 6342 with one RTX A6000, IronMule qualified G1 from scratch against the original Qwen3.5-35B-A3B-Q4_K_M worker. The second successor reduced p95 time to first token at concurrency two by 6.98% and 4.97% versus G1. Its p95 increased at concurrency four, and mixed throughput fell 3.22% in the second order.

Each cell shows A/B/AA followed by B/A/AA. B is compared with the stronger control for that metric. A negative time change is faster.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.81% / +9.65% | -7.04% / -11.83% | +12.90% / +12.59% | -16.48% / -20.79% |
| Trial 1 vs. G1 | +1.89% / +2.52% | -10.69% / -16.39% | -5.62% / +3.43% | +6.69% / -3.79% |
| Trial 2 vs. G1 | +3.83% / +2.39% | -18.21% / -3.60% | +5.49% / -3.22% | -12.08% / +3.75% |
| Trial 3 vs. G1 | +2.72% / +2.97% | -8.43% / -15.02% | +4.10% / -0.18% | -1.34% / +8.47% |

The search ran 77 direct probes and nominated three distinct strategies that shared one generated two-slab CUDA header. All 2,544 HTTP answers passed the task checks. The watcher rejected all three successors. G1 remained the last qualified generation in this journal. These are measurements of whole strategies on this host.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-dual-20261219.json) · [Experiment details](LAB.md) · [Verification](GENERATIONS.md)

On this host the first successor used an adaptive stripe map. The next two used a fixed stripe of 32 with packed prefill on, then off. All three kept burst on. Both J16 and J8 used bits [0,1,2]. The direct scores include a surcharge for the worst projected two-request throughput and p95 relative to the strongest corresponding controls. No direct score grants an HTTP pass.

The final B/A/AA run included a two-request copy wave where the command went out at 1.714 ms after the FIFO decision and the next request entered at 2.773 ms. Its first token reached the scheduler 50.208 ms after the first member's first frame. The HTTP p95 at this width was 111.49 ms versus the better G1 control's 80.88 ms. In trial one, all four 3+1 copy waves at width four used one prefill pair, while 2+2 and 4+0 used two. These observations motivate checking how odd initial groups admit late arrivals.

The last trial cleared its learned 2.5864% regular throughput floor in both orders but lost 0.18% mixed throughput in B/A/AA. No trial passed every panel. The audit on a copy verified restart, eight damaged artifacts, a missing revision, device digest mismatch and rollback to the original. This was a device identity test on one card.

## 2026-12-20 · Load-aware search on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule checked 2,544 HTTP answers on Qwen3.5-35B-A3B-Q4_K_M. The host used AMD EPYC 7763 64-Core Processor and one RTX A6000. The comparison covers concurrency 2, 4, 8 and 16 and a separate mixed workload. Both measurement orders must pass every panel.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +11.49% / +10.34% | -6.48% / -16.17% | +36.04% / +16.59% | -22.61% / -16.70% |
| Trial 1 vs. G1 | +2.77% / +3.67% | -6.26% / +3.29% | -7.43% / -6.50% | +2.16% / +8.05% |
| Trial 2 vs. G1 | +1.88% / +8.46% | -9.43% / -11.22% | -10.49% / +21.71% | +12.97% / -0.45% |
| Trial 3 vs. G1 | +2.75% / +2.71% | -9.50% / -7.11% | -1.14% / -6.26% | +11.96% / +25.21% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. All results are local to this workload and device.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-adaptive-20261220.json) · [Search and qualification](GENERATIONS.md#load-aware-search) · [Experiment log](LAB.md)

The previous 35B study supplied only a search order for launch shapes and packing. The parent must earn a new local qualification on each device.

Trial 1 used 24 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [8, 8, 8]. Packing was off, burst was on and late slot reassignment was disabled.

Trial 2 used 28 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [16, 16, 16]. Packing was on, burst was on and late slot reassignment was disabled.

Trial 3 used 26 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [0, 0, 32]. Packing was on, burst was on and late slot reassignment was disabled.

The final trial improved throughput at concurrency eight by 6.47% and 6.48%. At concurrency four, p95 TTFT increased by 17.53% and 18.45%. The candidate started 5 and 7 prefill pairs across four waves per order, versus 8 for each control in each order. This is an observed difference in grouping, with no causal isolation.

All three selected strategies kept burst enabled and ordinary sequence placement. The late placement did run during the isolated device probes. No comparison establishes its benefit in HTTP serving. The last trial retained the native kernel for 2 and 4 columns. Its 2.75% and 2.71% regular throughput gains fell short of the learned 3.317% floor. The watcher imposed a cooldown after three vetoes.

Recovery checks used the same device, including a simulated change of device identity. A successful replay or rollback provides no transfer authorization.

## 2026-12-20 · Staggered arrivals on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule identified a recurring arrival pattern in the previous study. Seven requests initially reached the worker, then nine more joined. This became an additional direct CUDA probe. The public HTTP comparison still follows the original workload. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.95% / +9.29% | -5.75% / -20.04% | +19.62% / +16.64% | -28.48% / -21.08% |
| Trial 1 vs. G1 | +2.52% / +2.92% | -16.24% / -23.40% | -5.26% / +2.79% | +10.87% / -0.73% |
| Trial 2 vs. G1 | +2.16% / +3.39% | -6.37% / -21.69% | -9.75% / +1.59% | +35.10% / +2.28% |
| Trial 3 vs. G1 | +2.31% / +4.28% | -6.39% / -3.24% | -0.38% / -2.72% | -2.36% / -6.63% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each individual load must also pass the watcher checks.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-stagger-20261220.json) · [Scheduling and checks](GENERATIONS.md#learning-an-arrival-split) · [Experiment log](LAB.md)

The prior study recorded 9, 4, 7, 7, 6 and 7 initially dispatched jobs in its six candidate waves of 16 mixed requests. Only seven appeared in both orders. The 7+9 direct probe uses separate prompts and releases the suffix after the first token. The live scheduler sees only the work that has already arrived.

Trial 1 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [0, 0, 32]. The compiled candidate used ordinary pairing, with packing off and burst on. The two direct 7+9 control waves formed [5, 5] pairs. The nominated probes formed [5, 5]. Actual HTTP deferrals by order and wave were [[0, 0], [0, 0]].

Trial 2 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [8, 8, 8]. The compiled candidate used ordinary pairing, with packing off and burst on. The two direct 7+9 control waves formed [5, 5] pairs. The nominated probes formed [5, 5]. Actual HTTP deferrals by order and wave were [[0, 0], [0, 0]].

Trial 3 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [8, 8, 8]. The compiled candidate used ordinary pairing, with packing off and burst on. The two direct 7+9 control waves formed [5, 5] pairs. The nominated probes formed [5, 5]. Actual HTTP deferrals by order and wave were [[0, 0], [0, 0]].

The pair-first rule triggered in 12 of 12 direct observations assigned to it. Direct timings inform ranking. Only the complete HTTP measurements can qualify the compiled policy. The paid comparison evaluates the whole configuration and cannot isolate a single scheduling change.

The recovery audit tested a modified device identity on the same GPU. Serving on another device requires a new local qualification.

All twelve direct observations with the extra pairing action agreed with one another but differed from both controls on the 7+9 output fingerprint. In each case the same configuration without the action matched. The ordinary and both fixed split checks stayed unchanged. This rejects the action before HTTP nomination. A digest alone does not identify which token changed. No end-to-end benefit is attributed to the extra pair.

The follow-up planner replays two pinned studies. The new candidate waves began with 4, 3, 7, 5, 3 and 14 requests, so the latest study alone did not support a split in both orders. The earlier evidence and fresh recurrence retained 7+9 for a separate experiment. At this stage the new search order was tested offline only.

## 2026-12-20 · Retained arrival split on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule retained the 7+9 direct probe from two studies and excluded a pairing change after twelve output mismatches. It can now test a different CUDA launch on one locally supported width while keeping the parent grid for other widths. The paired HTTP tests preserve the original arrival workload. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with AMD EPYC 7543 32-Core Processor. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +18.39% / +18.45% | -15.28% / -16.08% | +17.21% / +15.09% | -15.63% / -8.22% |
| Trial 1 vs. G1 | +4.37% / +3.98% | -14.11% / -11.08% | -3.93% / -7.69% | +18.38% / +2.45% |
| Trial 2 vs. G1 | +3.16% / +2.53% | -12.91% / +1.64% | +2.43% / -6.01% | -2.31% / +8.42% |
| Trial 3 vs. G1 | +3.23% / +3.46% | -14.95% / -2.04% | -6.60% / +2.84% | +26.51% / -8.41% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each individual load must also pass the watcher checks.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-retained-20261220.json) · [Scheduling and checks](GENERATIONS.md#retaining-a-verified-split-after-output-divergence) · [Experiment log](LAB.md)

The last study on its own observed the extra split in one order. The earlier study supported it in both. The new search kept both fixed 2+14 and 10+6 controls, the 7+9 probe and a separate output fingerprint for each. All decisions use the matched HTTP comparison against both controls on this device.

Trial 1 ran 22 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [16, 16, 16]. The compiled candidate used packing off, burst on and late placement off.

Trial 2 ran 22 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [32, 32, 32]. The compiled candidate used packing on, burst on and late placement off.

Trial 3 ran 22 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [32, 32, 32]. The compiled candidate used packing on, burst on and late placement off.

The recovery audit changed the device identity on the same GPU. Another device requires new local qualification.

The three searches ran 22 direct observations each, including two frozen controls and four no-burst measurements per search. All 60 non-control samples matched the reference output on 7+9. The fastest eligible uniform grid on width eight improved the slower repeat over the faster control by 0.846%, 0.960% and 0.583% in the respective searches. The strict 1.01 factor excluded an additional isolated map each time. The separately linked 0/0/8 binary is a build fixture only.

The HTTP scheduler independently dispatched 7+9, 14+2, 16+0, 4+12, 6+10 and 16+0 in the six candidate waves. In the 7+9 case the 16-request wave finished 27.32 ms later than the faster G1 control. Its two-request companion finished 0.79 ms sooner. The resulting mixed output rate fell 3.93%. Both waves that started with all 16 requests improved their end times. These short observations describe different HTTP runs. They do not prove that the initial split caused the result. The paired controls were free to dispatch differently.

The worker restart, ten damaged-artifact cases, a missing revision, changed device identity and rollback were checked separately. The participating hosts in the two studies used different CPUs with the same GPU model. They were qualified independently.

## 2026-12-20 · Joint decode on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule can try decoding the next token together for early and late requests once each has received its first token. The live HTTP test keeps natural arrival timing. The separate 7+9 test releases nine requests after the first token of the initial seven. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +7.74% / +9.64% | -5.64% / -8.88% | +22.31% / +14.05% | -22.52% / -18.07% |
| Trial 1 vs. G1 | +4.32% / +4.54% | -12.08% / -4.61% | -5.18% / -1.18% | +17.33% / +10.06% |
| Trial 2 vs. G1 | +5.31% / +5.63% | -24.03% / -16.17% | +5.23% / +3.31% | -9.32% / +1.42% |
| Trial 3 vs. G1 | +4.57% / +5.45% | -2.75% / -14.67% | -4.30% / -2.65% | +21.35% / +9.67% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-join-20261220.json) · [Scheduling and checks](GENERATIONS.md#joint-decode-after-staggered-arrivals) · [Experiment log](LAB.md)

The last study recorded four losses with streamed requests and two wins with full groups. The independent regrade of both orders supports trying a different first decode. It does not establish causality. Both fixed controls, 2+14 and 10+6, remain in the direct test alongside the 7+9 split.

Trial 1 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [16, 16, 16]. The compiled candidate used packing on, burst on and late placement off. This HTTP trial used the original decode schedule.

Trial 2 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [8, 8, 8]. The compiled candidate used packing on, burst on and late placement off. This HTTP trial used the original decode schedule.

Trial 3 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [16, 16, 16]. The compiled candidate used packing on, burst on and late placement off. This HTTP trial used the original decode schedule.

The recovery audit changed the device identity on the same GPU. Another device requires new local qualification.

## 2026-12-20 · Partial streaming on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule learned a cutoff for streaming short requests after a small initial group. The HTTP tests preserve natural arrival timing. Separate direct probes keep the same output checks on 2+14, 10+6 and 7+9. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with AMD EPYC 7543 32-Core Processor. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.93% / +7.92% | -17.67% / -4.97% | +17.11% / +18.64% | -22.36% / -18.86% |
| Trial 1 vs. G1 | +3.55% / +3.88% | +3.87% / -3.68% | +2.77% / -1.13% | -5.52% / +8.80% |
| Trial 2 vs. G1 | +3.41% / +3.43% | +7.90% / -6.97% | -3.80% / -0.79% | +5.39% / +2.61% |
| Trial 3 vs. G1 | +3.78% / +3.11% | -7.41% / -0.77% | +1.05% / +2.28% | -2.77% / -6.84% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-fifo-20261220.json) · [Scheduling and checks](GENERATIONS.md#streaming-a-partial-fifo-group) · [Experiment log](LAB.md)

The previous trial on the Xeon Gold 6342 recorded four slower partial waves at 6+10, twice at 7+9, and at 12+4. The full wave and 5+11 finished faster than both controls. These data guided the new search.

Trial 1 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [16, 16, 16]. The compiled candidate used packing on, burst on and late placement off. The two mixed HTTP orders recorded eligible group sizes [] and []. An empty list means no use.

Trial 2 ran 28 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [0, 0, 32]. The compiled candidate used packing on, burst on and late placement off. The two mixed HTTP orders recorded eligible group sizes [10] and [6]. An empty list means no use.

Trial 3 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [8, 8, 8]. The compiled candidate used packing off, burst on and late placement off. The two mixed HTTP orders recorded eligible group sizes [8] and []. An empty list means no use.

The recovery audit changed the device identity on the same GPU. Another device requires new local qualification.

## 2026-12-21 · Protecting long waits on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule used the previous tail latency regressions to rank programs by the slowest first replies to mixed tasks and groups of four. It could also try the original four-column CUDA path while retaining the other columns. The HTTP tests preserve natural arrival timing. Separate direct probes keep the same output checks on 2+14, 10+6 and 7+9. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with AMD EPYC 7543 32-Core Processor. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.95% / +8.57% | -23.53% / -16.23% | +17.33% / +15.07% | -14.20% / -16.98% |
| Trial 1 vs. G1 | +3.69% / +3.35% | -1.96% / -1.93% | -2.31% / +1.61% | +3.72% / -1.10% |
| Trial 2 vs. G1 | +3.91% / +3.47% | -3.43% / -8.95% | +1.46% / +5.40% | -3.18% / -6.00% |
| Trial 3 vs. G1 | +4.43% / +3.55% | -6.04% / -7.54% | -4.00% / +0.30% | +20.07% / +9.35% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-tail-20261221.json) · [Scheduling and checks](GENERATIONS.md#protecting-long-waits-while-ranking-cuda-programs) · [Experiment log](LAB.md)

The last FIFO successor on the AMD EPYC 7543 improved all throughput measures but lost mixed P95 time to first token in both orders and four-request P95 in one. IronMule used those counts to weight new local probes.

Trial 1 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [16, 16, 16]. The compiled candidate used packing on, burst on and late placement off. The two mixed HTTP orders recorded eligible group sizes [9] and [7]. An empty list means no use.

Trial 2 ran 28 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [8, 8, 8]. The compiled candidate used packing off, burst on and late placement off. The two mixed HTTP orders recorded eligible group sizes [9] and []. An empty list means no use.

Trial 3 ran 26 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [32, 32, 32]. The compiled candidate used packing on, burst on and late placement off. The two mixed HTTP orders recorded eligible group sizes [] and [11]. An empty list means no use.

The recovery audit changed the device identity on the same GPU. Another device requires new local qualification.

## 2026-12-21 · Earlier FIFO joins on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule could send new requests after the first command reached the worker and before starting the output readers. Every verified early arrival had to match the queued request in FIFO order. The HTTP tests preserve natural arrival timing. Separate direct probes keep the same output checks on 2+14, 10+6 and 7+9. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +10.29% / +9.54% | -28.15% / -22.34% | +24.09% / +15.44% | -25.84% / -22.09% |
| Trial 1 vs. G1 | +4.17% / +4.87% | -23.81% / -0.26% | +5.31% / -5.74% | +3.23% / +27.81% |
| Trial 2 vs. G1 | +4.01% / +5.00% | -6.16% / -11.13% | -5.66% / -5.43% | +11.90% / +10.33% |
| Trial 3 vs. G1 | +5.42% / +5.53% | -23.41% / -9.88% | +4.19% / +0.55% | -7.23% / -0.65% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-early-20261221.json) · [Scheduling and checks](GENERATIONS.md#earlier-fifo-joins-after-the-first-write) · [Experiment log](LAB.md)

The last tail study improved four-client P95 in all six HTTP orders. Four mixed groups held a suffix when the first command was sent. Two of these orders still lost mixed P95. The timing window suggested another experiment.

Trial 1 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [8, 8, 8]. The compiled candidate used packing off, burst on and late placement off. The two mixed HTTP orders recorded eligible group sizes [10] and []. An empty list means no use. Confirmed early joins by order were [14, 28].

Trial 2 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [16, 16, 16]. The compiled candidate used packing off, burst on and late placement off. The two mixed HTTP orders recorded eligible group sizes [13] and [12]. An empty list means no use. Confirmed early joins by order were [38, 16].

Trial 3 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [32, 32, 32]. The compiled candidate used packing off, burst on and late placement off. The two mixed HTTP orders recorded eligible group sizes [9] and [6]. An empty list means no use. Confirmed early joins by order were [9, 14].

The recovery audit changed the device identity on the same GPU. Another device requires new local qualification.

## 2026-12-21 · Odd prompt triples on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule tested a selective triple at the start of an odd run of equally long cold prompts. The same load-aware CUDA search kept the paired controls and a separate trial without burst dispatch. The HTTP tests preserve natural arrival timing. Separate direct probes keep the same output checks on 2+14, 10+6 and 7+9. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.70% / +8.50% | -6.32% / -5.73% | +15.47% / +11.04% | -23.54% / -19.13% |
| Trial 1 vs. G1 | +4.72% / +4.94% | -24.32% / -5.58% | -3.74% / +0.76% | +8.67% / -5.63% |
| Trial 2 vs. G1 | +4.25% / +5.05% | -18.97% / -23.61% | -2.86% / +1.32% | +3.88% / +4.71% |
| Trial 3 vs. G1 | +4.74% / +5.19% | -22.94% / -16.17% | -5.62% / +1.41% | +2.06% / +0.20% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-odd-20261221.json) · [Scheduling and checks](GENERATIONS.md#selective-triples-for-odd-runs) · [Experiment log](LAB.md)

In all six successor orders of the tail study the last first token of the 16-wide mixed wave determined mixed P95. Five 55-token requests were present per wave. One of them set the tail in five orders, including three regressions. The observation justified a separate experiment.

Trial 1 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [32, 32, 32]. The compiled candidate used packing on, burst on and late placement off. The two mixed HTTP orders recorded eligible group sizes [11] and []. An empty list means no use. Confirmed early joins by order were [37, 7]. The paired HTTP trial did not use the selective triple option.

Trial 2 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [16, 16, 16]. The compiled candidate used packing on, burst on and late placement off. The two mixed HTTP orders recorded eligible group sizes [10] and [11]. An empty list means no use. Confirmed early joins by order were [16, 20]. The paired HTTP trial did not use the selective triple option.

Trial 3 ran 30 direct probes. Its stripe map for 2, 4 and 8 CUDA columns was [0, 0, 32]. The compiled candidate used packing on, burst on and late placement off. The two mixed HTTP orders recorded eligible group sizes [] and [8]. An empty list means no use. Confirmed early joins by order were [1, 24]. The paired HTTP trial did not use the selective triple option.

The recovery audit changed the device identity on the same GPU. Another device requires new local qualification.

## 2026-12-21 · Replaying mixed and four-client losses after the third A6000 study

The three overnight Qwen3.5-35B-A3B A6000 studies each retained a local G1.
Across 18 successor orders, a nominee formed fewer mixed pairs than the faster
P95 control nine times. In all nine the last first token came later, with a
median difference of 22.294 ms. In ten orders the two G1 controls differed in
pair count. The one forming fewer pairs had the higher P95 in all ten.
This is a retrospective association. Each real decision still uses its own
two controls and its original accuracy and throughput requirements.

The latest complete study contained 12 failed selective triple greedy checks.
Its G1 controls supported four pairing comparisons and its nominees recorded
three complete groups at the later join. Recovery v1 suggested a single FIFO
command for that case. The timing check below supersedes that suggestion. Two earlier single-pair four-client misses coincided
with P95 losses of 195.66 versus 162.74 ms and 195.71 versus 166.96 ms.
In the last attempt one G1 control formed only seven of its eight possible
four-client pairs. That ambiguity blocked the optional poll after the first
pair. The controller recorded the abstention and kept the mixed suggestion.

A replay stopped at the first new proposal in each search. The first proposed
column map [0, 8, 8] compiled and linked for SM86. The restored image matched
the original outside the ELF string table, with three different compiler
temporary names. No GPU ran this new variant. A local Qwen3.5-0.8B CPU
fixture reproduced all 52 token sequences and stop reasons for 3+1, 7+9,
2+14 and 10+6 under grouped and separate prefill. The CPU fixture leaves
the GPU-only poll disabled. The loopback test uses a stand-in worker.
Neither result confers serving rights. See the [recovery procedure](GENERATIONS.md#choosing-a-recovery-experiment-from-rejected-mixed-studies).

### Checking the timing of the first write

In the Early and Odd studies, four complete 16-request groups were observed
at the early join. The last enqueue followed completion of the first write by
4.858 ms in Early and by 6.252, 9.851 and 9.016 ms in Odd. None supports
coalescing all 16 requests *before* that write. All four groups were missing
one possible 31-token prompt pair. This is a diagnosis from historical HTTP
traces, with no assumption about future FIFO order or savings.

For those inputs the current review withholds both the full-packet and
the four-client poll experiments. The 12 failed triple checks still exclude
that proposal. The next search can use the two- and four-client column
comparisons, the matched burst counterprobes and the mixed 7+9 checks.
The first two historical screens diverge after 20 matching rows each and
the third after one. Stop there. Later timings belong to different probes.
Recovery v2 keeps its decisions separate from v1 even on the same journal.
With the old code and receipt, the old namespace remains available.

### First-pair admission on an isolated CPU fixture

The timing review of the Odd study found support in both orders across
two rejected successors. A new lab adapter starts one already available
equal-length pair, then admits waiting requests with any tokenized arrivals.
It does not wait for an expected suffix. The following counts came from the
local Qwen3.5-0.8B Q4_K_M CPU fixture with grouped prefill explicitly enabled.
The fixture released the suffix at the first admission after any first token.

| Initial + new | Ordinary paired calls | First-pair experiment | Released only after all initial first tokens |
| --- | ---: | ---: | ---: |
| 7 + 9 | 5 | 6 | 5 |
| 10 + 6 | 4 | 6 | 4 |
| 13 + 3 | 5 | 6 | untested |
| 2 + 14 | 5 | 5 | untested |
| 3 + 1 long | 1 | 1 | untested |

All 68 request results, including stop reasons, matched separate prefill,
all-ready paired prefill and the ordinary staggered control. A repeat of
each schedule gave the same outputs. The two delayed controls also matched
their original outputs and recorded zero newcomers at the critical poll.
The first-pair path was inactive for 2+14 and long 3+1. These are scheduling
and correctness results. No TTFT, throughput or 35B gain is inferred.
See the [private protocol](GENERATIONS.md#offline-first-pair-experiment).

## 2026-12-21 · First-pair admission in the grouped CPU worker

The pinned Qwen3.5-0.8B Q4_K_M CPU worker ran two seeds in A/B/AA and
B/A/AA order. A and AA used ordinary paired prefill. B used the isolated
first-pair adapter. The live engine ran with 16 separate KV streams and two
CPU threads. Suffixes entered the worker queue at the first token callback
or after all initial requests had a first token. The engine read the queue
on its normal poll. Each cell below gives native paired calls and their
total prompt rows. Both controls agreed within each order.

| Initial + suffix | Control 44021 | B 44021 | Control 44117 | B 44117 |
| --- | ---: | ---: | ---: | ---: |
| 7 + 9 early | 5 / 404 | 6 / 456 | 5 / 406 | 6 / 458 |
| 7 + 9 late | 5 / 404 | 5 / 404 | 5 / 406 | 5 / 406 |
| 10 + 6 early | 4 / 342 | 6 / 456 | 5 / 406 | 6 / 458 |
| 10 + 6 late | 4 / 342 | 4 / 342 | 5 / 406 | 5 / 406 |
| 13 + 3 early | 5 / 394 | 6 / 456 | 5 / 396 | 6 / 458 |
| 2 + 14 early | 5 / 394 | 5 / 394 | 5 / 396 | 5 / 396 |
| 3 + 1 long | 1 / 298 | 1 / 298 | 1 / 298 | 1 / 298 |

The first full-length attempt aborted because the observer assumed a KV
slot had only one owner per run. In the late 10+6 candidate on seed 44021,
request index 7 stopped at its second token. The next admission reused
slot 1. The revised check requires that stop and reconstructs physical
adjacency from the lowest available slots. Only the two complete runs
above enter the result.

All 200 candidate answers matched both controls in token IDs, stop reason
and decoded text. Each arm scored 146/200 with repetitions. Of 35 distinct
rendered prompts, 27 were correct on every occurrence. Mixed scores were
12/16 and 11/16 per schedule. Both long copy sets scored 4/4. The small
model therefore failed absolute correctness even with perfect agreement.
No time or speed claim follows. Longer four-client requests still need a
new idea validated on actual arrivals. See the [replay procedure](GENERATIONS.md#replaying-the-isolated-cpu-worker).

## 2026-12-21 · Training with archived 35B studies on RTX A6000

The CPU fitting experiment used eleven complete Qwen3.5-35B-A3B Q4_K_M
studies with distinct GPU fingerprints. Eight studies trained the CUDA cost
prior on 2,880 timings. The last three supplied 1,080 held-out timings. For
the original ridge model, mean absolute log error fell from 0.115991 with
one training study to 0.111902 with eight. Both chose 256 threads and 64
parts. The cell-median model improved from 0.079193 to 0.070587, but its
global choice got worse relative to the per-cell optimum. Error and choice
quality must be evaluated separately.

Only seven studies included all six mirrored settings and the 7+9 panel.
Four trained the repeat predictor. Three held-out devices provided nine
blocks. Each block used the first six direct probes to predict their reverse
repetitions. More data reduced mean absolute centered log error from
0.004521 to 0.003746. A flat forecast achieved 0.003712. The pooled model
missed all nine best balanced settings. Its average excess log cost was
0.004650 versus 0.006269 for the first study alone. No ranking change was
admitted. These are repeated measurements on a fixed task suite.

An exploratory follow-up learned the persistence of local calibration
shifts. It evaluated the remaining nine grids from the same three devices
and another four from two earlier disjoint devices. On all five it chose
256 threads and 128 parts before applying the guard. The geometric mean
kernel time was 5.35% below 256/64. A fixed 256/128 choice was identical.
Of 65 width comparisons, 46 were faster, 18 slower and one tied. The
largest regression was 4.97%. Requiring agreement with the first local
grid at every width retained 256/64 throughout.

The [exact-row experiment](SYNTHESIS.md#training-an-exact-row-probe)
compiled and linked a control and an isolated eight-row specialization for
SM86. This rule followed inspection of the above data. It requires fresh
validation. No GPU ran these units. There is no new HTTP, accuracy,
throughput or TTFT result and no change to G1.

## 2026-12-21 · Profiling a prompt and checking the search policy

The [direct GGML profiler](KERNEL_PROFILE.md) separates CUDA work during
prefill, mixed calls and early decode. On a local 0.8B CPU fixture its
observer preserved all 56 token sequences and stop reasons across six
waves with ten-token limits. Two destination-index experiments for fused
Q4_K MMQ compiled for SM86. The 8- and 16-column stock and generated
workers agreed on 761,856 and 3,661,824 host values per arm respectively.
Only the target specialization changed in the device code sections.
The CUDA arithmetic and speed of those two changes remain untested.

The [archived search comparison](../lab/portable_gpu/results/rtx-a6000-search-replay.json)
replayed earlier A6000 reduction measurements. With one alternative the
ranked search saved 0.75% of isolated time versus 1.06% for a uniform
choice among eligible shapes. With two it saved 2.22% versus 1.58%.
Every proposal rank also followed from historical mean log time.
These observations do not establish an advantage at equal GPU cost.

The [35B activity capture](KERNEL_PROFILE.md#measured-a6000-profile)
recorded 369,399 kernels over 12 waves with two seeds on one A6000.
All 224 traced and untraced responses passed. For staged 7+9 the fused
Q4_K J=8 kernel accounted for 33.98% and 33.94% of summed prefill kernel
time. Compact selection accounted for 0.023% in each. For copy width
four the leading kernel used J=16. Neither of the new index treatments
ran on this GPU. The next comparison needs device arithmetic and timing
on representative shapes before any fresh G1 and G2 serving checks.

## 2026-12-22 · Routed prompt multiplication on RTX A6000

The [35B CUPTI profile](KERNEL_PROFILE.md#measured-a6000-profile) led Dream to
the eight-column fused Q4_K × Q8 path. Maintainers supplied bounded CUDA
transformations. The program generated and compiled the specializations,
checked their output against stock and CPU arithmetic, and selected among
them by the worst time saving against two controls. The normal server
keeps its existing code.

Across three A6000 devices, `share-first-k` won 177 of 180 isolated cases
and `direct-writeback` won 179 of 180. All four misses concerned 26 rows.
Both early service attempts stopped before loading the model. The two sets of
[initial medians](../lab/portable_gpu/results/rtx-a6000-j8-20261222.json)
and the [third set](../lab/portable_gpu/results/rtx-a6000-j8-repeat-20261222.json)
include both controls for every case.

A new, separately compiled specialization fixes the inner dimension at
2,048 and keeps the original descriptor grid. The new function is the
only extra SM86 code section. All 128 original sections match the stock
build. On an RTX A6000 with an EPYC 7543 and driver 595.112.07, it beat
the faster stock kernel in all 180 comparisons. The [fixed-depth
experiment](KERNEL_PROFILE.md#fixed-depth-experiment) covers the 26-row
size in all three blocks, both measurement orders and all three synthetic
distributions. Median time fell 18.32% at 26 rows and 19.00% across all
ten shapes. The smallest saving was 5.79% at 110 rows. The arithmetic
check covers 5,996,544 values per arm. Every GPU output matched stock.
Those times describe an isolated matrix multiplication. There is no
matched 35B vLLM result on this hardware.

### HTTP qualification with Qwen3.5-35B-A3B Q4_K_M

One RTX A6000, AMD EPYC 7543, driver 595.112.07, llama-cpp-python
0.3.38 bindings, 16 sequences. Every worker served one untimed warmup.
Each seed (44021 and 44117) ran two waves at each step of the client
schedule 2, 4, 8, 16, 8, 4, 2 and then two mixed waves (16 and 2).
The orders were A/B/AA and B/A/AA. A and AA were independently measured
controls. Each comparison covered 636 timed answers. The first comparison
qualified G1 against the original. The next three compared candidates
with freshly measured G1 controls. The J8 kernel was present only in
those candidates. The [HTTP record](../lab/portable_gpu/results/rtx-a6000-j8-35b-20261222.json)
preserves A, B and AA for each load and metric.

| Trial | Controls | Copy tokens/s | Mixed tokens/s | Median mixed TTFT (ms) | Watcher |
| --- | --- | ---: | ---: | ---: | --- |
| G1 | original | 409.95 / 409.87 | 109.13 / 107.44 | 189.74 / 171.44 | passed |
| Candidate 1 | G1 | 364.73 / 382.97 | 111.61 / 107.50 | 174.50 / 178.71 | veto |
| Candidate 2 | G1 | 425.57 / 429.27 | 109.72 / 103.36 | 176.23 / 203.66 | veto |
| Candidate 3 | G1 | 377.17 / 377.82 | 114.15 / 105.57 | 163.38 / 171.77 | veto |

Each search used two frozen G1 probes and checked the completions for
2+14 and 7+9 arrivals. The direct screen used the answers from those
two splits in its correctness fingerprint. Their release-relative wait
times were absent from the ranking. The host marker recorded submissions
of the new kernel in all twelve mixed candidate waves across the three
trials. No control had the marker.

Candidates 1 and 3 set a 2 ms and 4 ms join window respectively. With
four clients their p95 TTFT exceeded 1.13 s in both orders. Candidate 2
used a zero join window. It increased aggregate copy throughput by 4.29%
and 4.38% over G1, but had lower throughput at two clients and lost
9.18% on mixed tasks in the second order. The median mixed wait rose
26.64% in that order. The watcher vetoed all three and kept the journal
at G1. The controller entered a one-hour cooldown. These comparisons
measure the complete worker and cannot attribute the change to CUDA alone.

## 2026-12-22 · Two prompt kernels on one RTX A6000

Qwen3.5-35B-A3B Q4_K_M on a separate RTX A6000 with an Intel Xeon Gold
6342 and driver 595.112.07. The same 0.3.38 bindings, 16 sequences,
seeds 44021 and 44117, one untimed worker warmup, two waves at each of
2, 4, 8, 16, 8, 4, 2 clients followed by the two mixed waves of 16 and
2 clients. A/B/AA then B/A/AA. All comparisons recorded 636 correct
answers each. A and AA were fresh measurements of the original for
the first row and of this machine's G1 for every subsequent row.

| Trial | Copy tokens/s | Mixed tokens/s | Mixed median TTFT (ms) | Watcher |
| --- | ---: | ---: | ---: | --- |
| G1 | 371.96 / 366.91 | 96.05 / 91.44 | 202.18 / 216.49 | passed |
| Candidate 1 | 383.27 / 381.36 | 91.49 / 99.19 | 201.87 / 194.59 | veto |
| Candidate 2 | 383.12 / 386.25 | 96.22 / 101.06 | 204.89 / 189.44 | veto |
| Candidate 3 | 378.55 / 380.65 | 95.24 / 97.53 | 199.52 / 203.50 | veto |

The [isolated J8 and J16 tests](KERNEL_PROFILE.md#two-specializations-in-one-private-build)
qualified both functions for a service experiment. The candidate workers
submitted J8 in all 12 mixed waves and J16 in all 84 copy waves. Both
controls lacked these markers. Each search ran 15 direct probes including
two controls and finalist repetitions. It graded 2+14 and 7+9 completions
and the waiting time from each group's release. Two probes in each search
used the unordered burst option that regroups short mixed prefixes. None
of the three selected HTTP plans used it. The [arrival record](../lab/portable_gpu/results/rtx-a6000-dual-arrivals-20261222.json)
keeps the previous run's split and the three new 16-request waves per
order. It contains aggregate counts and timings only.

Candidate 2 delivered 3.75% and 4.16% more copy tokens/s than the
stronger G1 control. Its mixed throughput changed by −0.50% and +5.41%.
Mixed median TTFT rose by 4.95% and 0.95%, respectively. At two clients
its copy throughput fell by 0.19% and 0.11%. Every candidate lost at
two clients in both orders. A small miss still counts. The [complete
record](../lab/portable_gpu/results/rtx-a6000-dual-35b-20261222.json) retains the timings of both controls and the ordered
search measurements.

The independent watcher vetoed all three. The journal retained the
original and G1. The controller entered a one-hour cooldown. The
restart, corrupted-state, identity mismatch and rollback audit passed.
This host differs from the earlier EPYC host. Compare each plan with
its local controls. A matched 35B vLLM comparison is unavailable.

## 2026-12-22 — Dense decode on RTX A6000

After the second cooldown, the controller used the two 35B studies and
the earlier CUPTI capture to select dense Q8_0 decode at low concurrency.
The [isolated study](KERNEL_PROFILE.md#dense-decode-at-low-concurrency)
checked two generated variants against the original in both orders.
All 324 processes returned outputs matching the independent CPU reference.
Only 17 of 54 comparisons for `warp-owner` and 13 of 54 for `aligned-pair`
beat the faster control. Both missed the required savings at every width.
The experiment ended before model transfer. G1 remains the last qualified
generation. This study has no HTTP results or matched vLLM run.

## 2026-12-22 · The last two mixed requests on RTX A6000

V27 and V28 tested the existing J8 and J16 kernels on a Xeon Gold 6342
with driver 595.112.07. V27 stopped before the model test because the local
host reference was missing. The captured results passed replay after restoring
the file. V28 repeated all 198 isolated comparisons before serving
Qwen3.5-35B-A3B Q4_K_M. Both kernels beat the two controls throughout.

G1 reached 412.02 / 415.39 output tokens/s on copy tasks against
376.83 / 378.13 for the faster original control. On mixed tasks it reached
112.93 / 108.26 against 93.30 / 93.82. The controller tried three plans that
served the shorter of two unmatched cold prompts first. The first plan cut
the median TTFT of the last pair by 7.66% / 9.42% against fresh G1. The
26-token prompt gained time while the 55-token prompt lost time.
All 2,544 HTTP answers passed. Each trial regressed on other metrics.
G1 remains the only qualified generation. Investigate partial pairing and
two-user decode next. [Per-request measurements and limits](KERNEL_PROFILE.md#final-mixed-pair-on-the-35b-service)

## 2026-12-22 · FIFO notification on RTX A6000

V29 used Qwen3.5-35B-A3B Q4_K_M, Xeon Gold 6342 and driver 595.112.07.
G1 reached 402.21 / 404.03 tokens/s copying versus 371.77 / 373.23
for the faster original control. Mixed throughput reached 108.39 /
109.22 versus 90.75 / 90.21. All 2,544 HTTP answers matched. No G2.
One candidate improved mixed throughput by 2.00% / 3.01% versus G1
but increased median TTFT in the second order by 7.99%.
[Queue timestamps](KERNEL_PROFILE.md#notification-before-the-first-response)
put the first late arrival before the initial write completed in all six
16-client mixed groups. Check admission before sending the command.

## 2026-12-22 · Pre-send queue check and unequal prompt lengths

V30 used Qwen3.5-35B-A3B Q4_K_M on an RTX A6000 with an EPYC 7543.
G1 passed against the original. Copy throughput reached 392.75 / 390.31
tokens/s against 361.42 / 360.61. Mixed throughput reached 102.27 /
105.50 against 89.62 / 86.34. All 2,544 HTTP answers passed. Each
[pre-send plan](KERNEL_PROFILE.md#checking-the-queue-before-sending-work)
improved copy throughput for four, eight and sixteen clients in both
orders. The short pair still lost maximum TTFT in five of six comparisons.
All three plans were vetoed. The [paired-prefix follow-up](KERNEL_PROFILE.md#testing-an-equal-prefix-on-unequal-prompts)
has CPU correctness and compilation results only.

## 2026-12-23 · Recovery of the private 55/26 worker

The previous startup check accepted two equal-length requests even when
the selected prefix path had never run. The [extended check](KERNEL_PROFILE.md#checking-the-5526-worker-before-a-new-device-study)
also requires both mixed pairs. In loopback HTTP tests with simulated
device counters a missing first or second split caused withdrawal to G1.
The independent timed watcher and its thresholds are unchanged.

On the pinned Qwen3.5-0.8B CPU reference we enabled paired admission in
the fixture, kept real logits and interrupted 16 pairs across both seeds
and arrival orders. The four faults were loss of either client, failure
at first emission and interruption after the suffix decode. All 16
recurrent slots were clear after each interruption and after each retry.
All 32 follow-up answers matched the reference token sequences through EOS.
These checks confer no CUDA qualification or 35B performance result.

## 2026-12-23 · Live monitoring and recovery of prefix evidence

The supervisor previously accepted a decreasing MMQ counter after a
valid startup. The [live monitor](GENERATIONS.md) now checks the
profile on each poll. A synthetic two-generation study exercised the
real CPU planner, generated reduction source, separate watcher process,
local journal and recovery. The GPU measurements and hardware identity
were simulated. The startup requests used a loopback HTTP fixture.

Recovery rejected a substituted G1 receipt and a missing mixed pair.
With the original bytes restored, a fresh process completed the pending
export. Independent replay regraded 1,272 synthetic responses. Removing
one pair and recomputing the outer archive digest still failed. A live
prefix count of 2, then 3, then 2 caused withdrawal and a new G1 startup.
An older database backup could not reactivate the withdrawn plan.

In the admission fixture the second request could join at the first
poll. Arriving after the first token was too late for a split. If two
requests arrived first and fourteen joined later, the initial split
was visible to the counters. The timed watcher rejects prefix activity
in a sixteen-request wave. These checks leave the device study open.

## 2026-12-23 · The paired-prefix J8 veto on RTX A6000

V42 ran the isolated fixed-k kernel on one RTX A6000 (SM 8.6,
driver 595.112.07). For each of 11 row counts the worker ran three
blocks in A/B/AA and B/A/AA order. Each arm supplied 41 CUDA times
for each of three cases. The device outputs agreed with both controls
and passed the CPU reference check. An independent replay reproduced
all 198 comparisons from 24,354 times. The archive SHA-256 is
`e409c43a7287c903b577c9dd4d609ebb60244a50cc600eab63d11f33cdcb58f1`.

**194 wins, four losses, no ties.** All four losses occurred in B/A/AA.
Each row below gives the median of 41 times per arm, in microseconds.

| Rows | Block | Case | Stock A | Fixed B | Stock AA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 29 | 0 | 1 | 84.128 | 132.672 | 89.376 |
| 29 | 2 | 2 | 96.384 | 147.744 | 96.352 |
| 35 | 0 | 1 | 91.424 | 132.704 | 97.024 |
| 60 | 2 | 0 | 121.088 | 179.488 | 121.120 |

The 52-row shape won 18/18. The 29-row remainder won 16/18.
In its two losses, 40 and 41 individual candidate times exceeded
both control medians. The order association alone does not establish
a cause. The unchanged veto stopped the study before J16, G1
requalification or 35B service. No throughput, HTTP latency or vLLM
comparison follows from this panel. There was no adoption or rollback.

### Replaying the veto in Dream

From outside the checkout, place the verified private 11-size overlay
before the repository on PYTHONPATH. Run
`python -m lab.portable_gpu.profile_dream PANEL_ZIP SHA256 STATE --prefix-panel BUILD`.
BUILD must contain the pinned panel definition, kernels and CPU fixtures.
The default 10-size checkout cannot qualify a prefix panel.
Use an independently recorded SHA-256 for the ZIP. Keep STATE private.
Add `--restart` to revalidate the ZIP and reproduce the local record.

V43 used the V42 archive on CPU. It stored every control median, matched
each loss to its reverse-order counterpart and selected the launch-order
comparison, prioritizing 29 rows, then 60 and 35. A second process reproduced
the report byte for byte. Imported records cannot replace local observations.
The advice can order diagnostics only. It cannot change the measured grid,
nominate a kernel, change model weights or grant serving authority.

### 2026-12-23 — J8 bounded Y copies after the V42 veto

V44 adds one maintainer-defined transformation. The generator requires a
fresh replay of the failed panel and its local Dream checkpoint, including
a loss across several shapes and blocks. It retains the order diagnosis
for 29, 60 and 35 rows. The cause of those losses is still unknown.

With the V43 overlay and state above, the offline command is
`python -m lab.portable_gpu.profile_y_copy PANEL_ZIP SHA256 STATE BUILD LLAMA_TREE NEW_DIRECTORY`.
Use the pinned llama.cpp tree, nvcc 12.8 for SM86 and GNU objcopy.
The optional `--libraries PATH` supplies the host CUDA libraries.
The command creates a new directory and runs only the CPU reference.

For this fused Q4_K J8 path each of the two Y copies needs 256 data
words and 32 scale words. The new private helper bounds each copy at
288 words instead of copying 512. The 256 threads still meet at all four
barriers. A final tile with one live column can read 1,008 extra bytes.
The pinned routed allocator reserves 2,048 bytes for this path.
The isolated worker has more padding, so its successful host run alone
cannot establish that bound.

The first placement of the clone changed one byte in each of 42 stock
device sections and was rejected. Moving it after the line-sensitive
kernels preserved all 128 stock sections and J16 in the combined GGML
compile. J8 matched the separate build. All three native images matched
their worker binaries. The CPU outputs for 11 sizes matched across stock,
fixed J8 and bounded J8. No device ran this variant. The additional branch
cost, device accuracy, order dependence, 35B throughput and TTFT are open.
No admission, deployment or new comparison to vLLM follows.

### 2026-12-23 — Native J8 experiment and fixed J8 variability

V45 adds a separate lab protocol for the exact V44 build. The CPU
controller calls `profile_y_panel.prepare(compiled, previous, destination)`
with the archived compile directory, V42 host fixtures and a new private
directory under the verified 11-size overlay. A rebuild with different
executable hashes requires new independent review. The previous fixed J8
worker cannot be renamed as the new candidate.

The device runner requires the manifest digest, a fresh supervisor challenge
and the expected device digest. It disables CUDA JIT for both arms. Every
case retains 41 CUDA events, exact graph geometry, byte comparisons across
all launches, and a digest binding the run, control position, program,
reference, events and output. The verifier
uses its own pinned files and reconstructs every frame. Trust still depends
on the supervisor and transport. A digest alone cannot prove execution.
This protocol has no access to the service or adoption journal.

A CPU-only simulation with process launches blocked exercised 198 mock
worker calls. A tie in the last of 198 comparisons vetoed the candidate.
Thirteen negative checks included the wrong card, challenge, V42 archive,
binary changes, a relabelled session and invalid output. No device ran bounded J8.

For diagnostic context, replay of the **old fixed J8** archive from V42
used every one of the 24,354 CUDA times. Of 99 pairs matched by size,
block and case, the 95 without a loss had changes in the candidate median
from -3.49% to +4.31% between passes. In the other four it rose by 61.36%
to 92.02%. Position and time are confounded. Using the fifth and 37th
sorted events, the median relative spread (p90 / p10 minus one) was
3.08% for B, 0.59% for A and 0.57% for AA. The candidate had greater
spread than both controls in 180/198 cells. Six median wins had a worse
p95 than either control, including a 52-row case. These diagnostics do
not revise the veto or measure HTTP latency.

### 2026-12-23 — Restarting an isolated J8 review

V46 adds the local controller journal in `profile_y_session.Review`.
Use a private state directory and external SHA-256 identifiers for the
study and expected device. The controller must keep its latest record
ID separately from the journal, including across restores.

1. `begin(bundle)` claims the study once and binds the V45 manifest.
   Persist the returned ID before dispatching its three worker arguments.
2. `capture(begin_id, transport_digest)` records the separately received
   digest before the result transfer. Exactly one capture may commit.
3. `record(capture_id, archive, bundle, previous)` checks the pinned bytes
   and recomputes the verdict. The journal stores the raw archive and
   report together. Keep the final ID outside the measured worker.
4. `replay(review_id, bundle, previous)` regrades the archived bytes.
   Require the same device, study, local provenance and complete report.

After interruption, retry a transfer only for the already captured
digest. A lost external anchor requires independent reconciliation.
A local journal cannot establish freshness if an operator replaces all
its files and the external record together.

A two-process CPU simulation rejected a truncated transfer, persisted
the last-cell tie and reproduced the veto after the transfer file was
gone. No worker ran during recovery. Four concurrent capture attempts
produced one commit. Corrupted storage, foreign imports, a changed
device and an older authenticated snapshot failed closed. Restoring
the correct backup recovered the veto. No live dispatch, GPU execution,
35B measurement, service adoption or service rollback occurred.

### 2026-12-23 — Supervising the bounded J8 transfer

The lab entry point `profile_y_bridge.screen` accepts a transport and
an external checkpoint callback. Use
`profile_y_supervisor.Supervisor.claim()` once before the attempt.
Keep the study identifier, anchors, observation archives and private
review journal in separate trusted storage. A failed or interrupted
submission is never a reason to repeat it under the same claim.

The transport identifies the card before upload. The supervisor must
acknowledge the device, package and unique J8 challenge before the
first job, then the result digest before each download. Give the
transport bounded contexts for recording checkpoints and scoring.
Only a complete J8 replay with 198 strictly positive comparisons can
release the pinned J16 reader. It checks the original device before
the first launch and binds its receipt to the J8 review. Each of the
18 J16 cells must also beat its faster control. No isolated verdict
can authorize model inference or record G2.

After teardown, `Supervisor.replay()` starts from the independent
anchor chain. It requires the retained transfer files as well as the
journal. A missing, changed or substituted file invalidates the
supervised review even when the journal alone can recover its copy.
Local files alone provide no protection against replacement of every
trusted root together.

Two offline simulations used a separate supervisor process, the
packaged readers and synthetic frames. A final J8 tie stopped J16
after 12 transfer parts. A separate final J16 tie stopped the combined
screen after 19 parts. Fresh processes recovered both vetoes without
a worker. These checks cover protocol behavior only. Device execution,
service binding, real HTTP comparisons and lifecycle qualification
remain open. The independent watcher and all acceptance rules are
unchanged.

### 2026-12-23 — Reversible bounded J8 service unit

For a private build, write all five entries from
`profile_y_binding.sources()` to a new `lab/portable_gpu` directory.
Start a clean interpreter with the new directory's project root ahead
of the source tree. Pass its `profile_y_native` module, the pinned
llama.cpp source and an absent destination to
`profile_y_binding.build(editor, tree, destination)`. No service or
device is started. The previous prefix editor stays in place. The
new editor recognizes its predecessor's marker only for rollback.

A local CUDA 12.8 build linked the instrumented Q4_K unit in isolation.
The native SM86 image inside the shared object contains 128 unchanged
original code sections and exactly two added kernels. The bounded J8
and fixed J16 code sections match the respective isolated builds. The
host exports two distinct submission counters and the new marker.
Submissions include graph capture. They cannot establish graph replay,
device completion, accuracy, TTFT or throughput.

After hard process exits, a fresh process restored both the previous
and the bounded version to the original source. Corruption of the
marker, source unit, header, rollback copy or editor stopped recovery
and preserved the evidence. The two linked units rejected each other's
marker. This tests recovery of build sources only.

The unchanged prefix-v1 watcher pins the earlier header and manifest.
In synthetic HTTP replay it rejected the new header, the new manifest
and the combination separately. The existing protocol therefore cannot
admit this candidate. Do not substitute the historical identifiers or
spend a lease on this path. No new 35B service result or G2 follows
from this build.

### 2026-12-23 — Learning from both mixed waves

V49 replays the archived A6000 Qwen3.5-35B-A3B Q4_K_M studies
[short](../lab/portable_gpu/results/rtx-a6000-short-35b-20261222.json),
[wake](../lab/portable_gpu/results/rtx-a6000-wake-35b-20261222.json) and
[before](../lab/portable_gpu/results/rtx-a6000-before-35b-20261222.json).
Use the original private bundles in chronological order for the full check.

```sh
python -m lab.portable_gpu.profile_front short/last.zip wake/last.zip before/last.zip --store local-review
python -m lab.portable_gpu.profile_front short/last.zip wake/last.zip before/last.zip --store local-review --restart
```

All three original-to-G1 comparisons passed. All nine successors failed.
Of the 18 order-specific comparisons, 11 lost mixed output throughput.
For each of those 11 use the faster G1 over the **entire** mixed period
as the control for both waves. The first 16 requests contributed 163.19 ms
of the 179.89 ms net excess wall time. The 55/26 pair contributed 16.70 ms.
The first wave accounted for more time in nine losses. In 12 of all 18
comparisons the maximum TTFT of the final pair regressed. Completion time
minus the last first-token time is a group interval. Its endpoints may
come from different requests. It includes transport and scheduling.

Only the second V30 proposal improved both the first wave and overall
mixed throughput against both controls in both orders of the pre-send
study. It failed the final pair's maximum TTFT and the two-client
throughput checks. The local search retains its stripe and packing as
an experimental starting point. The veto stands.

Set `IRONMULE_PROFILE_FRONT=mixed-rows-v1` before local G1 qualification
and keep the same scope through replay. This opt-in requires the original
prefix-v1 identity and both fresh isolated panels. It adds one- and
four-row MMVQ variants to the two-row search. Both new probes must produce
matching outputs. The ordinary controls, repeated finalists, confirmation
and two HTTP orders are retained. The generation journal requires a
separate device receipt for the original, G1 and finalist with 20 inputs
per image including CUDA graph replay. It checks the reference values,
device, launch geometry, frozen images and local origin again on restart.
The unchanged HTTP watcher must also pass.

NVCC 12.8 compiled the three SM86 MMVQ units locally. Each contained 317
identical code sections plus six row-specific kernels. CPU fixtures cover
the new gate, synthetic promotion, interruption, device change, corruption
and withdrawal. No new device execution has been observed. The specialized
path handles two to eight active columns. Prove its actual use within
each HTTP wave before attributing a speedup to it. V42's 194/198 J8 veto
still stands. There is no new G2 or matched vLLM measurement.

### 2026-12-23 — Scalar MMVQ execution by mixed wave

V50 adds a device counter to the *frozen* one- and four-row variants
from [the mixed search](#2026-12-23--learning-from-both-mixed-waves).
The screen, original, G1 and other builds keep their former kernels.
In the selected image, the first thread of the first block increments
one counter per striped grid execution. This places the increment in
the kernel body, including execution through CUDA graph replay. The
generated code checks the eight-block stripe, row count, number of
slices and actual width. A single-slice fallback gives no credit.

The service reads the histogram from the mapped CUDA image. For each
order, `profile_scalar.audit(archive)` returns two nine-bin differences
for the selected challenger. Slots 2 through 8 give actual column
counts. Slots 0 and 1 must be zero. The first difference starts at the
last copy snapshot. The final pair starts at the end of the first
mixed wave and must advance only slot 2. Both differences must be
positive in total. The final snapshot must agree exactly. Neither
control may advertise these counters. The ordinary HTTP watcher also
has to pass with all prior accuracy, throughput and TTFT gates.

The generation journal repeats this check on readback. Each 55/26
startup pair requires new width-two activity. A live counter reset
also triggers the existing managed withdrawal path. A synthetic
HTTP rollout tested this failure in isolation, including reopening G1.

NVCC 12.8 compiled and linked the two standalone MMVQ translation units
for SM86. Each embedded image matched its standalone build. All 317
unrelated code sections matched V49 and the six specialized functions
changed. The reader ABI and counter expression were exercised on CPU
with simulated CUDA intrinsics. No GPU ran these units. The counter
does not measure kernel time or distinguish prompt processing from
generation within a wave. Its cost must remain in the measured service.
There is no new 35B result, G2, or comparison to vLLM.

### 2026-12-23 — Private mixed worker preflight and native checks

The V42 transfer lacked both new mixed-search modules and the V28 and
V30 wave files. The V51 packager keeps the original private assets,
regenerates the four prefix-v1 overlays from pinned templates and
requires all six 35B and wave sources. Both setup and every generation
stage now select the same mixed search before qualification. The
ten-size historical imports remain separate from this eleven-size
worker. A changed runtime requires a new reviewed source manifest.

With the local private template and pinned input files, run the following
from the repository root. The check neither stages a remote service nor
calls a provider. The optional controls take a raw archive and a directory
containing its matching CPU host arrays for each panel.

```sh
python -B -m lab.portable_gpu.profile_worker "$V42_PAYLOAD" --overlay "$PREFIX_OVERLAY" --build worker.tgz
python -B -m lab.portable_gpu.profile_worker "$V42_PAYLOAD" --check worker.tgz \
  --history "$SHORT_ZIP" "$WAKE_ZIP" "$BEFORE_ZIP" \
  --controls "$V42_J8_ZIP" "$J8_HOST" "$V30_J16_ZIP" "$J16_HOST"
```

The private archive contains 301 files (3,499,265 bytes in this build).
An isolated Python process checked 109 local imports without editable
installs or checkout fallback. It restored a synthetic Rust planner
checkpoint and replayed three existing 35B archives. The original J8
veto reproduced at 194/198. The earlier J16 receipt reproduced at
18/18. These receipts belong to different runs. The real admission
function rejected the combined historical inputs at J8 and left the
runtime unassigned. No setup, device measurement or serving trial ran.

Each native inventory check now runs one bounded `readelf -d` over the
frozen libraries. All file hashes and dependency, SONAME and alias
checks remain mandatory. Missing, duplicated, reordered or malformed
sections fail closed. In 60 alternating local pairs with four actual
llama.cpp CPU libraries, median wall time per verification was 14.22 ms
before and 9.82 ms after. The grouped check was faster in 56 pairs.
The median of the paired differences was 3.78 ms. This measures local
verification overhead only. There is no new GPU throughput, TTFT, G2
or matched vLLM result.

The operator that supervised V42 pins its original inventory and
cannot send this package. The private payload and its offline checks
give no spending or admission authority. Reconcile all outstanding
charges and prove the full time and shutdown bounds before any lease.

### 2026-12-23 — Independent replay of mixed study transfers

The receiver in `lab/portable_gpu/profile_contract.py` derives the expected
runtime from the sealed V51 package, the pinned bindings, the two isolated
receipts and the device observed by the supervisor. For this release it
expects Python 3.11.11, as recorded in V28 through V30. Check the image
before any paid study. The host can run another interpreter. The observer
gets its own private source copy and a separate process. The receiver
checks where that process resolves the Watcher and regrades the seed.

Run `python -m lab.portable_gpu.profile_contract TEMPLATE PACKAGE --device DEVICE_SHA256 --panel ZIP SHA256 FIXTURES`
on the private study host. Supply the original V42 template, the complete
V51 transfer and independently captured digests. Append
`--pair ZIP SHA256 FIXTURES` after J8 passes. Append one
`--bundle ZIP SHA256` for G1 and one for each subsequent transfer in order.
Use the digests captured during the supervised session. A hash computed
from a submitted file alone cannot prove freshness or common provenance.

The receiver replays every bundle through the original Watcher. The
first transfer must match the expected protocol even if its own journal
is internally consistent. Each successor must extend the previous
transfer by exactly one comparison, preserve the earlier trial files
and use the freshly qualified G1 as parent. The final 55/26 dispatch,
both orders, the first mixed wave and the scalar counters for selected
one-row or four-row strategies get separate checks. A two-row winner
would give no evidence of those new geometries. The receiver returns a
review report only. It cannot grant serving, import or rental authority.

Local replay of all twelve successive historical transfers reproduced
three G1 passes and nine vetoes. All twelve had older protocol identities.
The real V42 J8 evidence stopped at the isolation veto. A synthetic
two-generation chain exercised the separate observer, restart and
rollback path. No new GPU experiment, speed result or G2 was obtained.

## 2026-12-23 · Checking mixed probe images

V53 checks the frozen CUDA library **before** each mixed discovery,
confirmation and HTTP launch. The G1 control, multi-route screen and
selected specialization have distinct export and embedded plan checks.
The one- and four-row variants must also export their scalar counter.
The bounded ELF inventory scan reads the dynamic table and symbols in
one process. Incomplete symbol tables invalidate the inventory. These
checks do not prove execution. The live counters, output checks and
independent Watcher remain mandatory.

Mixed discovery saves a broken mandatory scalar result and stops before
loading another model. A valid search still needs both geometries, the
controls and the finalist repeats. The confirmation must match the
selected plan. The V53 worker and external receiver have new release
pins. The old V51 transfer cannot be substituted. Keep the historical
operator and its payload unchanged.

One synthetic probe schedule now tokenizes a given repeat and request
index once per tokenizer. Only an immutable prefix is reused, with a
fresh mutable request on each wave. Warm-up, 55/26 prompts, model
state and timed work stay separate. With a local Qwen3.5-0.8B tokenizer
the same 94 requests and 10,444 input tokens required 34 encodes instead
of 94. In 24 alternating CPU pairs the median preparation time fell from
262.42 to 96.79 ms. This result measures no model inference, TTFT,
35B throughput or GPU billing. The V42 J8 isolation veto still stands.

## 2026-12-23 · Loading the mixed worker

V54 starts the independent backend SHA-256 read alongside the vocabulary
and model load for each mixed HTTP arm. The launcher assigns the same
mode to the original, G1 and any successor. The CLI still calculates its
own revision before launch. The worker opens one regular local GGUF and
uses a Linux descriptor path for both native readers. The background
reader bypasses the normal process cache. A mismatched revision, read
failure, invalid gate, changed descriptor or changed path stops startup.
The final pathname check follows the reader join and descriptor close.
This does not protect the file against later changes while serving.
The original serial path remains the default outside this experiment.

The local CPU study used Qwen3.5-0.8B in separate backend processes.
Each pair used the same worker source, a synthetic gate, 16 sequences
and a 1,024-token context per sequence. Order alternated between pairs.
Startup telemetry includes model loading and warm-up. It excludes the
CLI, network transport and time to the first token. The control and
overlap arms consumed the same complete model file. The two 55/26
pairs from seeds 44021 and 44117 were also run sequentially after
startup. Both arms returned identical token IDs and stop reasons.
All four answers per arm passed the original question grader.

Across 12 pairs the final worker's median startup fell from 6.829 to
6.632 s. The overlapping load was faster in 8 pairs, four of six in
each order. Peak RSS increased by 1.66 MiB between medians. A preliminary
version was faster in all 12 pairs but omitted a final path recheck. An
adversarial test replaced the file during cleanup and exposed that gap.
Do not pool the two versions. No timing here establishes a 35B service
gain, lower TTFT or a safe reduction of the rental allowance.

A separate replay of V28 through V30 found that a request with 55 input
tokens finished last in every first wave of the nine rejected successors
and both G1 controls in both orders (54 waves). The 35-token request
ended after two output tokens, compared to six for each 55-token request.
For a fully admitted cold wave, moving the short-lived block to either
edge could keep more remaining sequence IDs contiguous. Enumerating all
168 within-length output orders for the two repeated shapes predicted
fewer contiguous decode groups in 148 cases and no change in 20. The
archives do not record actual physical slot order. No slot assignments
were changed in V54. Test this hypothesis only with free slots before
prefill and preserve the original pairs, arrival rules and per-stream
tokens. The V42 isolation veto and all mixed-study gates still apply.

## 2026-12-23 · Cold slot placement for a full first wave

V55 is a private CPU experiment. It does not change the V54 worker, the
generation protocol or the Watcher. The offline learner reads lengths from
the two G1 controls in both orders of the first rejected proposal in V28.
For a paired cold prefill it considers moving one whole equal-length block
to the left or right edge of a fully empty set of 16 KV slots. It requires a
positive mean reduction in contiguous groups for each training shape, with
no worse ordering among equal-length requests. It uses no test answers.
The learner chose the 35-input-token block at the right edge.

With a local Qwen3.5-0.8B model, we explicitly enabled the paired prefill
fixture on CPU. Only fresh physical slot IDs changed. The 16 requests,
sequence of prefill calls, six pairs, 12 paired prompts, 456 or 458 paired
rows and every output token including EOS matched the controls. Both
control orders were exercised for both seeds. A separate native diagnostic
confirmed that llama.cpp split the decode steps into 25 versus 24 groups
for seed 44021 and 19 versus 17 for seed 44117. The outer step counts
were unchanged. A fresh process reproduced the entire numerical trace.

The timed processes had native debug logging disabled. Across two runs
of four comparisons each the proposed placement exceeded both controls
in throughput four times. Median paired elapsed time was 18.11 ms longer
than the faster control. Median paired differences against the better
control for each metric were +2.33 ms for TTFT p50 and +11.68 ms for
TTFT p95. Each arm answered 12/16 and 11/16 correctly on the two seeds.
The small model failed the absolute quality requirement. This is a
negative CPU result. No change was adopted or sent to a GPU.

The all-at-once queue is an important limitation. In the 36 historical
A6000 G1 control waves for the nine vetoed successors in V28–30, the
first group before streamed joins contained just one request 27 times,
and never 16. The median fraction of total wave time until every request
had its first token was 68.90%. Initial service group depth cannot
establish which streams the engine had claimed by the first native call.
Investigate incremental admissions and prefill in the service before
drawing conclusions from the CPU split counts.

Reproduce in dedicated processes with the private V28 last transfer, an
absolute path to the recorded 0.8B GGUF and the matching CPU GGML bindings.
Use the isolated CPU settings in the study evidence. The first command
records only numerical split data. Do not mix debug and timed samples.

```bash
LLAMA_BATCH_DEBUG=1 python -m lab.portable_gpu.profile_slots_worker "$model" "$archive" --diagnose >native.json
LLAMA_BATCH_DEBUG=0 python -m lab.portable_gpu.profile_slots_worker "$model" "$archive" >timed.json
LLAMA_BATCH_DEBUG=0 python -m lab.portable_gpu.profile_slots_replay "$model" "$archive" native.json timed.json
```

## 2026-12-23 · Dream replay of rejected CPU queue experiments

V56 staged 15 more requests before the first worker poll or inside the
first native prefill of one request. A separate producer and the local
Qwen3.5-0.8B CPU worker ran the 16-request quality wave for both seeds and
each distinct leading length. A fresh process repeated the cases in
reverse order. With 31 or 26 tokens first, the 15 late prompts formed
five full pairs, down from six. Each of those two lengths occurs an
even number of times in these workloads. The four other lengths each
occur an odd number of times and retained all six pairs. The historical
A6000 traces are consistent with this mechanism when the first service
group had one member. They cannot establish actual GPU admission order.

V57 tested a shared call on the two residual prompts whose lengths
differed by one token. The live stream stayed at slot 0. The longer
prompt occupied slot 1 and the shorter prompt slot 2. They kept
independent state. The first call produced one output for slot 2.
The last input of slot 1 ran beside the next decode row of slot 0
after the other singles. Two controls retained the original schedule
and another control moved the slots only. All emitted tokens matched
V55. The 0.8B model still answered only 12/16 and 11/16 correctly.
One fewer native call translated into higher throughput than both
ordinary controls in only three of eight comparisons and lower p95
TTFT in two. Median paired p95 TTFT increased by 148.05 ms. Eight
interruptions after real KV writes left all slots empty. Each retry
matched the reference through EOS. The private CPU worker explicitly
enabled paired prefill. These trials did not exercise HTTP or CUDA.

V58 replays all three immutable evidence ZIPs as data. Build the
existing Rust planner first and set ARCHIVES to the directory holding
the three original IronMule-V55, V56 and V57 Nachweise ZIP files.
Use a private state directory on Linux.

```bash
cargo build --release --manifest-path native/experiment_planner/Cargo.toml
python -m lab.portable_gpu.profile_queue_dream "$ARCHIVES" "$STATE"
python -m lab.portable_gpu.profile_queue_dream "$ARCHIVES" "$STATE" --restart
```

The planner registers only the elapsed times of rejected timed B arms
as failures in its own namespace. Eight come from cold placement and
four from each staggered leading length. The 48 V56 diagnostic groups,
native debugging, controls and recoveries supply no training events.
The V55–57 files lack the original CPU identity. The checkpoint binds
the **replay** host, source, model, input order, native library digests,
analysis code and Rust planner. It cannot provide a hardware profile,
an optimization win or a serving decision. Restart reconstructs the
observations and validates the locally stored report, cells and native
planner state. A simulated host change, imported state, foreign backup,
three damaged blobs and three altered ZIPs were rejected. A local
authenticated backup restored each damaged copy.

The private planner declined repeats of all three failed arms. The
diagnostic rule selected the 31-token leader on both seeds and in both
orders. The combined native calls took a median 29.17 ms longer than
the better unmodified control but 13.28 ms less than the control with
the same changed placement. The longer partner waited an extra
659.88 ms versus the better original control. The 405.43 ms median gap
between calls includes useful work on other requests. It is not a
predicted saving.

A separate component probe followed this recommendation with a real
0.8B CPU context and four threads. It kept the first stream active,
isolated only the 30/31 pair and the next row of that stream, and tried
all six orders of three layouts for each seed. The two controls ran
separate calls at the original or moved slots. The third layout combined
the two prefixes and finished the longer prompt immediately beside the
active row. No other prompt intervened. Each configuration produced
the four expected picks including the lead's first token and the same
per-stream final positions. The probe cleared all 16 slots each time.

The combined layout beat both controls on **summed native call time**
in 12/12 comparisons, then 11/12 in a separate process. Median paired
differences were −30.92 ms and −26.74 ms. The shorter prompt's logits
became available later in all 24 cases, by median differences of
+107.21 ms and +109.01 ms in native execution time. This probe measured
neither complete responses nor HTTP TTFT. No new load policy, GPU
measurement, 35B qualification or vLLM result follows from it.

## 2026-12-23 · J8 timing runs and live columns

[The offline experiment](../lab/portable_gpu/profile_live_y.py) reopens
the rejected V42 receipt and its V43 journal through the original
eleven-length prefix overlay. It recomputes all 198 comparisons, checking
the complete ordered median table against the journal. Each series has
41 retained timings after warmup. The three arms ran separately. For
diagnosis only, count B times strictly above the larger of the two control
medians. Keep the smaller median for the existing decision.

| Rows | Block | Case | B above both | Longest run | Live / padded columns |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 29 | 0 | 1 | 40 | 40 | 232 / 336 |
| 29 | 2 | 2 | 41 | 41 | 232 / 352 |
| 35 | 0 | 1 | 27 | 8 | 280 / 400 |
| 60 | 2 | 0 | 36 | 8 | 480 / 512 |

All four losses were in B/A/AA, always the second order tested. In the
opposite order in each matching block the count was zero. Among the 194
wins the largest count was six and the longest run was two. Each affected
row/case pair won the other five comparisons. Every shape and case has
partial expert tiles. Neither the order effect nor the cause of the
slowdowns can be isolated from this trace. The 29-row case models a
possible suffix of 55/26. It does not measure that HTTP wave.

V59 adds a bounded, maintainer-written generation rule for this diagnostic
pattern. It copies nine aligned 16-byte vectors per live column from the
Q8 activation into shared memory. The SM86 copy predicate zero-fills
unused columns. After issuing the first group the kernel can load the X
tile before waiting. Both halves wait before the CTA barrier and their
consumers. The launch requires 16-byte Y alignment and retains the stock
fallback. Column counts describe requested source data per row tile and
half. They do not measure memory traffic or predict a speedup.

The offline entry point is `profile_live_y.build(archive, digest, store,
previous, tree, destination, libraries=...)` under the same verified
prefix overlay as V44. It requires the complete raw archive, prior host
fixtures and local verified journal. It writes a new directory. Its two
reports have zero new device measurements and no serving authority.

NVCC 12.8 cross-compiled SM86. The embedded J8 image matched the
standalone image. The combined GGML unit kept all 128 stock text sections
and J16 byte-identical. Eleven host fixture outputs matched the archive
and arithmetic oracle. The CPU test instruments the generated pointer and
predicate expressions, replacing the PTX copy with checked host operations.
It covers widths 1 to 8, both halves across eight K blocks, the last
descriptor and shared guard words. Hardware execution, asynchronous
ordering, numerical results on SM86, performance and serving remain open.
The V44 worker and all admission rules are unchanged.

## 2026-12-23 · Live Y broadcast routing

The [V60 lab build](../lab/portable_gpu/profile_live_routes.py) addresses a
scope ambiguity in V59. Both 29 tokens with eight selected experts and
58 with four produce 232 compact slots and 285 descriptors. The previous
guard admitted both contiguous shapes. In the pinned routed `mmq.cu`
initializer, the Q8 channel stride is 576 words per input channel and
the sample stride is this value times the token count. The new guard
requires broadcast, eight selected experts, contiguous weight and output
strides, aligned Y and the previous eleven slot counts. Other calls fall
through to the existing dispatch. This limits the proposed qualification
scope. No production memory error was observed.

The CPU harness uses the pinned `mm_ids_helper<8>` body and its packing,
division and output expressions. A serial warp model collects ballots and
rank sums, fills an exact-sized compact store and then emits the maps.
Unique top-eight routes imply at most one match per token for any expert,
so the allocation of n + 128 words permits one sync at these sizes.
The harness checks that assumption. It runs the routed argument
initializer and the old and new branch conditions with controlled launch
parameters. Input rows use both packed and padded ID strides. Tags replace
the quantized values in a separate check of the scatter addresses and both
Y base expressions for all 16 K halves.

We exercised 39 **synthetic** maps at each of 11 lengths. All 161,304
destinations and inverse indices matched the independent stable-sort
oracle. Each length covered empty descriptors, every width from one to
eight and all eight start offsets. The 29-row singleton case places one
slot in each of 232 experts, leaving the last 24 tails empty at column
232. Tests rejected wrong owners, reordered ranks, changed inverse maps,
damaged seams and tails, invalid selections, corrupted source and reused
output. Ordinary and address/undefined-behavior sanitized host runs agreed.

NVCC compiled the complete temporary Q4_K unit including its host side.
Its embedded SM86 image matched the V59 combined image, including all
128 original text sections, J16 and live J8. The isolated panel image also
matched. This does not establish that the 35B service reaches the branch
or that device execution is correct or faster. No serving path changed.

For the isolated build use the V59 private eleven-grid overlay and the
verified V42 archive and V43 journal, with a new output directory. The
command reruns the original veto and sanitized checks before writing a
compile receipt. The full translation unit was checked separately.

```bash
python -m lab.portable_gpu.profile_live_routes "$ARCHIVE" "$DIGEST" "$STORE" "$PREVIOUS" "$LLAMA" "$NEW_DIR"
```

## 2026-12-23 · Live Y graph witnesses

The earlier lab worker already sent its controlled arguments through
`launch_mul_mat_q`. It compared the captured kernel function with the
expected one inside the process. Geometry alone could not distinguish
the stock and live kernels in a stored frame.

The [V61 build](../lab/portable_gpu/profile_live_build.py) now compiles
two separate executables. It checks V60's route report, the original
fixture hashes, both generated programs, the native SM86 sections and
their embedding. The two builds originally differed in PID-dependent
local ELF symbol names. Removing the symbol table before hashing and
running the programs made both executables byte-reproducible here.
The device images still match the stock and live images. Both programs
returned the archived host bytes for all eleven lengths.

The [new isolated protocol](../lab/portable_gpu/profile_live_panel.py)
requires a single kernel node and the actual function match. For live Y
the guarded launch hook must count two successful submissions per case,
one direct and one during graph capture. Stock must report zero uses of
the hook. The eight warmups and 41 checked graph replays are separate.
Each case returns a 56-byte witness after its checked output. It includes
the observed function tag, case index, submission count, protocol counts
and a challenge derived from the session, shape, executable, input and
control position. The receiver verifies the device UUID hash as before.
No process address or raw UUID is retained. The controller reconstructs
each response body and all witnesses on replay.

Use the same verified prefix overlay as V60. Starting with the completed
V60 build directory and pinned V44 control metadata, the offline steps
are `profile_live_build.compile_workers(tree, prior, baseline, previous,
compiled, libraries=...)` and `profile_live_panel.prepare(compiled,
previous, bundle)`. Both destinations must be fresh. Compare the returned
manifest with `profile_live_review.PIN`. The [review journal](../lab/portable_gpu/profile_live_review.py)
keeps the manifest, study and designated device together. Keep the latest
record ID and received transport digest independently on the supervisor.
The worker does not receive this journal. The four controller operations
are `begin`, `capture`, `record` and `replay`. The earlier bounded-Y
protocol, journals and Watcher remain unchanged.

A CPU-only simulation with process launches and network calls blocked
made the last AA control alone veto the candidate. A new process reached
the identical veto. Replacing the GPU identity, study, graph witness,
binary, archive or journal data was rejected. This tests the trusted
worker protocol. A hostile host could fabricate data. There is no
hardware attestation, measurement of this candidate, serving submission
or G2 result here.

## 2026-12-23 · Live Y paired prefix submissions

An aggregate of 78 J8 submissions cannot distinguish two serial prompts
of 26 and 55 tokens from the paired prefix. The latter consumes the first
26 tokens of *each* prompt in the same 52-row call, then processes 29
more rows for the longer prompt. Each prefill traverses 39 routed layers.
The [V62 private binding](../lab/portable_gpu/profile_live_binding.py)
retains the aggregate and the separate J16 counter and adds a histogram
over the eleven guarded J8 shapes. The linked unit also identifies the
exact V61 graph study manifest. Both original and G1 controls must be
free of all five profile exports.

In the private prefix build, write the six files from
`profile_live_binding.sources()` together in an empty overlay and start a
fresh interpreter with that overlay first. Call
`profile_live_binding.build(profile_live_native, tree, worker, destination)`
with the pinned llama.cpp tree, the complete V61 worker directory and a
fresh disposable destination. This checks the worker sources and files
before and after compilation. A separate SM86 compile of the original
Q4_K translation unit supplies the 128 control code sections. The linked
experimental unit must preserve each one and add exactly the isolated
live J8 and fixed J16 device functions. Verification includes the host
image, the single embedded SM86 image and the generated unit. A killed
build can be recovered with the new editor using the original marker
and matching files from the prefix, bounded or live generation. Preserve
the old editors for their own builds.

The [host test](../tests/engine/test_profile_live_binding.py) uses the
upstream argument initializer, actual dispatch predicate and generated
counter implementation. It substitutes a CPU launch status and exercises
wrong strides, failure returns, all eleven bins and the real prefix batch
builder. For a future synchronized direct probe, take
`snapshot(image, candidate=True)` before the wave and after **each**
native call. Pass the three samples to `check_prefix`. It requires
exactly 39 new submissions in bin 52, then exactly 39 in bin 29.
Other bins and J16 must stay fixed. A rollback, reset, serial 26/55
fallback, reversed order, missing submission or changed image marker
invalidates the evidence. Use `candidate=False` on each pinned control.

The hooks count submissions after a successful CUDA launch check.
Graph capture can increment them. Graph replay and completed output
require independent observations. This local build covers one translation
unit. The complete serving library, actual 35B trace, fresh J8 and J16
screens, candidate selection, performance and answer checks remain open.
The production watcher and deployed engine are unchanged.

## 2026-12-23 · J16 after the live Y screen

The [follow-up controller](../lab/portable_gpu/profile_live_chain.py)
limits each locally journaled live-Y experiment to one J16 follow-up.
The supervisor supplies its externally saved study, device, J8 review
ID and J8 transport digest. The controller replays the original J8
archive and checks each of 198 positions against both controls before
creating any J16 journal. A tie, loss or absent case blocks the start.
An earlier 18/18 on another card or under another study cannot fill
this slot.

The [separate build](../lab/portable_gpu/profile_live_pair_build.py)
reuses the pinned 298-row fixture, host oracle and both device functions.
It adds a graph check and an untimed challenge to the two executables.
After each case's direct launch, capture, eight warmups and 41 event
measurements, the worker changes the destination map. It rotates each
of 149 groups of 16 destinations by a nonzero offset derived from the
challenge, then runs the captured graph once more. This replay never
enters the speed comparison. The native code checks every destination
and both guard regions. It returns 32 sampled values per case for an
independent inverse lookup, along with the function tag, case, nonce
and submission count. The challenge varies with the J8 review and
receipt, board, study, program, block, order and control position.

The [paired reader](../lab/portable_gpu/profile_live_pair.py) rechecks
these samples against the ordinary scattered result, the raw clock
bytes and the independent CPU oracle for all 3,661,824 values. All 54
event series must be distinct. Each of the 18 paired comparisons must
beat both controls. These checks assume a trusted worker and a separate
transport digest. The reader samples the extra replay and cannot attest
a hostile GPU host.

Use the same private prefix overlay as V62. Build into a fresh path with
`profile_live_pair_build.compile_workers(tree, previous, destination,
libraries=...)`, using the pinned legacy J16 directory as `previous`.
Then run `profile_live_pair.prepare(destination, worker)` and compare
the result with `profile_live_chain.PIN`. Keep the old 298.host with
the supervisor. Construct `Followup` with that directory as `fixture`,
the new paired `worker`, and the J8 bundle, host directory, study,
device, receipt and review ID. Persist the anchor returned by `begin`
independently before using its six worker arguments. Capture the
supervisor's separate digest before opening the archive. Keep the IDs
returned by `capture` and `record` independently. `replay` verifies
both journals, including after process restart. No provider or serving
operation is part of these calls.

Two CPU-only cross-builds produced identical stripped binaries and
device images. The [focused tests](../tests/engine/test_profile_live_chain.py)
exercise the generated C++ probe on a CPU substitute. The [offline
fixture](../tests/engine/_live_chain_sim.py) blocks real subprocess
and network calls and synthesizes the device frames. In fresh processes
it tested a final J8 loss, a final paired tie and a complete synthetic
pass. Even the pass denied serving. A deliberately wrong last float
shared by every arm failed the arithmetic oracle despite consistent
frame digests. These are control-flow tests only. No new GPU timing,
35B service result or G2 was obtained.
