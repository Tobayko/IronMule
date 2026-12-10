# Optimization playbook

What earlier optimization work established about where IronMule's speed comes from, which levers moved it, which did
not, and how to measure. Read it before performance work on any model or card. Measurements and their raw data live
in [LAB.md](LAB.md); this file keeps the conclusions and points to the entries. Add to it whenever a session settles
something new.

## Standing rules for performance work

- **Goal (owner):** at least +10 % tokens per second against vLLM on the same model and card, at every benchmark
  width (1, 8 and 32 clients over HTTP), time to first token no worse. More is better. The owner wants this pursued
  with full effort until it is reached.
- **Same model:** IronMule serves the GGUF the owner chose (for Qwen4-35B-A3B: Q4_K_M plus its Q8_0 MTP sidecar);
  no requantization such as NVFP4. vLLM serves its usual checkpoint (FP8).
- **Correct answers:** every arm passes the factual check (18/18). Output-changing paths need the quality gate
  (AGENTS.md); exact paths keep their engine digests identical, check that first.
- **vLLM is measured only where no data exists for the conditions:** a new host or data center, a new power limit,
  or a changed vLLM build. Compare IronMule against vLLM on the same host only. RTX PRO 6000 hosts differ by up to
  25 % between data centers (sessions 5-9), more than most code changes.
- **Budget:** RunPod credit is there but is spent sparingly.
  - Prefer one pod session that runs several prepared scripts in a row.
  - Terminate the pod as soon as its results are fetched, and verify with list-pods.
  - Never leave a pod running while waiting on anything. Session 9 lost about 5 USD to a pod that sat idle for
    over two hours.
- **Fast mode** (AGENTS.md): experiments live in `lab/`, results in `lab/q4/results/<card>_s<n>/`, a short entry
  in LAB.md per session.

## How to measure

| what | tool | notes |
| --- | --- | --- |
| HTTP, the goal's number | `lab/pk1/http_bench.py` | 1/8/32 clients, 3 repeats, medians, `--quality` at 8 |
| engine without the server | `lab/pk1/engine_bench.py` | digests per wave: equal digests mean equal tokens |
| per-step kernels | nsys + `lab/q4/step_kernels.py` | longest pass (prompt) and steady decode step |
| host gaps and API calls | nsys + `lab/q4/graph_steps.py`, `lab/q4/pass_api.py` | idle GPU before and inside a pass |
| llama.cpp host stages | `lab/q4/q4p1_decode_prof.diff` | `LLAMA_DECODE_PROF`, `GGML_SCHED_PROF` timers |
| request timelines | `IRONMULE_GGML_TRACE` + `http_bench --timeline` | seen, gather, prefill, first token per job |

Further rules:

- Log the enforced power limit before every arm (`nvidia-smi --query-gpu=enforced.power.limit`): it changed from
  600 to 450 W in the middle of session 5.
- Alternate the arms of an A/B, and keep downloads and builds out of measured windows.
- A decision rule needs at least 3 repeats per arm, and a threshold above an arm's own spread between repeats
  (session 12: 2 repeats picked a 2 % "gain" that the confirmation run did not show).
- Start every traced server on a warm state directory, so that the agent's start-up probes stay out of the trace.
- A test of a CUDA kernel change runs `test-backend-ops -o <OP>` on the pod, plus equal engine digests.
- Compile-check `.cu` changes locally before a pod session, with the scratchpad's CUDA 12.8 nvcc and
  `-arch=sm_120a`.

## Where the time goes (Qwen4-35B-A3B, RTX PRO 6000, sessions 2-9)

- **Decode** per token is on par with vLLM (8 requests about 9.7-10 ms a step, 32 requests about 16-18 ms).
  - Decode is launch-bound: 2,000-3,000 kernels a step at about 3-4 us each.
  - The weights alone would take about 1.3 ms at 1 request.
  - MoE expert matmuls already run near memory bandwidth.
- **The prompt pass** is the gap at 8 and 32 clients: about 0.48-0.50 s for a 32-request burst (7,632 tokens)
  against vLLM's about 0.23-0.27 s first token. It splits into:
  - **Two passes:** llama.cpp's equal split for recurrent (GDN) layers runs mixed prompt lengths as two passes
    (32 x 33 then 16 x 411 rows). The recurrent kernels (`gdn_single`, ssm_conv) need equal tokens per sequence.
  - **Idle GPU before each pass:** about 13 ms of graph build and, before Q4F6, 8-18 ms of input setup.
  - **About 245 ms of bandwidth-bound kernels per 6,576 tokens:** four f32 hyper-connection streams of 2,048 per
    token are read and written several times per sublayer, plus norms and MoE helpers. They already run at about
    1.6-1.85 TB/s, so only fewer bytes help.
  - **MMQ matmuls:** about 139-145 ms.
- **HTTP path:**
  - The service hands a burst to the engine over a few ms.
  - The engine's gather window then waited 25 ms of quiet (fixed by GA1).
  - At 1 client each request pays a 4 ms quiet gap and the service's own overhead (about 10-20 ms).
  - At 32 clients a decode step costs 19.1 ms over HTTP against 17.6 ms in the engine: 0.6 ms more host time between
    calls and 1.1 ms more GPU time, not from the sequence context or the loaded MTP model (session 11). Open.
- **Recurrent state gather:** any sequence that starts in a step (llama.cpp's `rs_z >= 0`) makes every recurrent
  state of the step go through a gather instead of in place, +4.8 ms on a 32-request step. Placeholders no longer do
  that (PK8); a new request joining a running step still does.

## Levers that worked

| lever | what it does | effect (card) | exact? |
| --- | --- | --- | --- |
| PK1 packed prefill (`IRONMULE_GGML_PACK=1`, `UBATCH=8192`) | one native call for a burst's prompts | beats llama.cpp's own prefill path | yes |
| PAD4 | early-finished requests no longer split a step | 30-request step 1.696 -> 1.431 s | yes |
| Q4U1 (upstream PRs on 0c602eb) | fused conv state, small kernels | small gains, exact | yes |
| Q4F2 | #33868's fused conv state for prompts too | with Q4F3: 8 clients 406.7 -> 427.2 tok/s HTTP | yes |
| Q4F3 kpool_pad 64 -> 512 | stable graph shape, CUDA graph kept at 32 requests | -0.5 to -0.9 ms a 32-request step | yes |
| Q4F4 split argmax | long-row argmax across blocks | 32 requests 917-925 -> 958-965 tok/s | yes |
| Q4F5 hc_pre/hc_post v4 | four columns a thread | hc_post -9 %, hc_pre at bandwidth | yes |
| Q4F6 prefetch bound | no per-row madvise for > 4,096 rows | input setup 18.3 -> 1.4 ms (32 requests) | yes |
| GS2 MTP drafts per band (`IRONMULE_GGML_MTP_KS=1:3,2:0`) | 3 drafts at 1 request, none from 2 | +19 % engine at 1 request | yes |
| GA1 adaptive gather (`IRONMULE_GGML_GATHER_ADAPT=3`) | burst window ends at 3 x widest gap, at least 6 ms | first token at 8 clients 190 -> 170 ms | yes |
| Q4F8 hc_post + RMS norm fused (on; `GGML_CUDA_HC_POST_NORM=0` off) | hc_combine and the next mix's norm in one kernel | engine +0.7 / +2.8 / +1.4 % at 1 / 8 / 32 requests | yes |
| PK8 parked placeholders (on; `IRONMULE_GGML_PARK=0` off) | a recurrent model's placeholder stream continues instead of restarting each step | a 32-request step with one ended request 22.0 -> 17.2 ms; that wave 810 -> 870 tok/s | yes |
| Q4U2 MoE ids counting sort (port of unslothai/llama.cpp PR #264; `GGML_CUDA_MM_IDS_SORT=0` off) | the expert ids of a MoE matmul sorted with a counting sort | engine +0.4 / +0.9 % at 8 / 32 requests, prompt pass 469 -> 462 ms, digests equal (session 13) | yes |

The same build measured 1.02 / 0.94 / 0.67x on US-NC-2 (session 10), where vLLM itself runs about 10 % faster:
host choice moves the ratio as much as most code changes. With Q4F8 and PK8, US-NC-2 measured 1.06 / 0.92 / 0.66x
(session 11, against session 10's vLLM there).

The best same-host HTTP result so far is session 9 (US-NE-1, 600 W), with Q4F2-Q4F6, GS2 1:3,2:0 and GA1:

| clients | IronMule against vLLM |
| --- | --- |
| 1 | 1.15x |
| 8 | 1.08x |
| 32 | 0.74x |

## Why the levers worked, and how they combine (2026-12-08)

On this card and model the GPU rarely runs out of arithmetic. Most of the time goes to **fixed costs per pass, per
kernel and per step**:
- Decode steps are launch-bound: 2,000-3,000 kernels of 3-4 us, against 1.3 ms for the weights.
- A burst's prompts ran as two passes, each with host preparation in front of it.
- The f32 hyper-connection streams are read and written several times per sublayer.

Every lever that worked removed one of these fixed costs, or made a step yield more tokens at almost the same cost.
Every lever that failed added work to a step that was no longer free.

| class | lever | the cost it removed | why it does not get in another lever's way |
| --- | --- | --- | --- |
| fewer, larger passes | PK1 + UBATCH 8192 | one native call per burst instead of one per prompt: per-call graph build and small, badly tiled matmuls | acts before the step loop; the kernels inside the call are the Q4F ones below |
| | PAD4 | an early-ended request split a step into two passes; 28-30 rows ran slower than 32 | only on steps with gaps; leaves full steps alone |
| | PK8 | a placeholder that restarted at position 0 every step pushed all recurrent states through a gather (+4.8 ms a step) | only on placeholder streams, which compute no logits |
| | Q4F3 | k-pool count padded to 512: the graph keeps its shape, so its CUDA graph is replayed at 32 requests | shape only; same arithmetic |
| fewer kernels and less host time | Q4U1, Q4F2 | fused conv-state and prologue chains (decode, then prompts) | inside the recurrent layers only |
| | Q4F6 | no per-row madvise before a prompt pass of more than 4,096 rows (18 ms of host time at 32 requests) | host side, before the pass |
| | Q4F8 | 80 launches a pass fewer, and one read of each 215 MB residual | starts at the hc_combine gate, ahead of the (unused) Q4F1 match; MTP digests equal |
| fewer bytes or better parallelism | Q4F5 | hc_pre/hc_post: four columns a thread, no 64-bit division | the same arithmetic per element, so Q4F8 can keep it exactly |
| | Q4F4 | argmax of a 248,320-wide row split across blocks instead of one block (1.45 ms of a 17 ms step) | output identical |
| less waiting | GA1 | the gather window waited 25 ms of quiet after a burst whose arrivals were 3 ms apart | shortens the time to PK1's call; no effect on a lone request |
| more tokens a step | GS2 1:3,2:0 | at 1 request a 4-row verify step costs about a 1-row step (launch-bound), so 2.47 tokens a step | off from 2 requests on, where rows stop being free (session 10: a verify step of 2x the rows costs 1.35x a plain one) |

Where levers failed, the same reason shows from the other side:
- MTP at 8 and 32 requests, LP1 and MF1 add rows or longer calls to steps that are no longer launch-bound.
- DH2 and Q4F1 add host threads or kernels that cost more than they save.

The table therefore also says what to try next: remove a fixed cost that is still there, or add work only where a
step has room for it.

**QS1** (`ironmule/serving_stack.py`) turns the measured combination into the default for qwen4exp on CUDA:
- KG and W4 off, PK1 with UBATCH 8192, and GA1.
- With an MTP sidecar, also GS2 with MAX_ROWS 128.
- Before QS1 these were environment variables that only the benchmark scripts set, so `ironmule serve` without
  them had no packed prefill.
- The kernel levers (Q4U1, Q4F2-Q4F8) are in the build. PAD4, PAD5, PK8 and the device argmax are on by default.
- Anything the caller sets wins. `IRONMULE_SERVING_STACK=0` turns the stack off.
- Session 12 confirmed it: a server started with only the MTP sidecar and the context set got the full stack by
  itself (facts 18/18, 1.07 / 0.89 / 0.68x vLLM on that host).

## Levers that did not work (do not retry without a new mechanism)

| lever | result | why |
| --- | --- | --- |
| MTP drafts at 8 and 32 requests (GS2 1:3,4:1), even after Q4F4 and with LP1 (all requests drafting) | -2 to -8 % | separate draft calls 2.5 ms a step; MTP catch-up of the prompt about 30 ms; a 56-row verify step costs 24 ms against 17.75 for 32 rows, which eats the 1.48x fewer steps (session 10) |
| MF1 merged catch-up + first draft (`IRONMULE_GGML_MTP_MERGE`) | no change at 1 request | one call fewer, but the merged call is longer |
| 4 drafts at 1 request | slower | acceptance 0.42 against 0.55 |
| DraftChoice exploring per band | lost | alternating steps make drafted steps look expensive; fixed counts (GS2) win |
| DH2 emitter thread | slower at every width | |
| Q4F1 hyper-connection mix fusion | slower | stays off |
| Q4F7 MMQ tiling for MoE | no change | MoE products already tile; the 259 stream-k fixups a 32-request step belong to dense products, where tiling would leave SMs idle |
| 10 ms burst quiet gap (instead of GA1) | noise | |
| PLE table on the GPU, chunked GDN for sm_80 (A100) | no change | |
| GGML_CUDA_GRAPH_OPT concurrent streams | no gain | |
| CPU threads beside the GPU engine: `IRONMULE_GGML_POLL=0`, `IRONMULE_GGML_THREADS=4` | within noise over HTTP, equal on the engine (session 12) | the busy-waiting threads were not shown to slow the server |

## Open levers, by expected size (Qwen4-35B-A3B)

0. **The KV length crossing 256** (session 13; closed by session 20).
   - The step cost after it is the expert matmuls growing over the wave (32 requests) and the QSA indexer starting
     (8 requests), not KV padding. Graph caches in `llama_context` (Q4G1, Q4G2) removed the uncaptured steps and the
     rebuild but not the time: the scheduler's split and allocation per shape change remain (about 3-4 ms twice a
     wave). See LAB s20.

1. **One prompt pass for mixed lengths.**
   - What: ragged-sequence variants of the GDN and ssm_conv kernels, and of qwen4exp's reshapes.
   - Expected: about -40 ms a 32-request burst, -25 ms at 8.
2. **Host prep of a pass overlapped with the previous pass.**
   - What: build the next ubatch's graph while the GPU runs. The shared compute buffer forces a sync before
     allocation, so only the graph build itself can overlap.
   - Expected: up to -25 ms a burst.
3. **16-bit hyper-connection streams.**
   - What: about 100 ms of the bandwidth-bound passes at half the bytes.
   - Output-changing, so it needs the quality gate.
   - Expected: about -50 ms per 6,576 tokens.
4. **Faster prompt matmuls.** MMQ runs at about 25-35 % of the int8 peak.
5. **MTP at 32 that pays.**
   - LP1 already lets all requests draft. It still needs a verify step of 2x rows that costs well under 1.35x a plain
     one; that cost lies in the expert and dense matmuls.

6. **A grouped MoE GEMM on tensor cores for the prompt pass** (sessions 21-22).
   - llama.cpp's MMQ runs the 32-request pass's expert matmuls at about 13 % of the int8 peak (144 ms against about
     18). MXFP4 on the FP4 tensor cores is no faster (s21). FP8 batched GEMMs at the same shape take 0.91 ms a layer
     against MMQ's 3.6 (s22 probe), before sort, quantization and scatter.
   - Needs FP8 expert weights (resident copies or vLLM's FP8 checkpoint), a grouped GEMM and the quality gate.
   - Expected (simulator L8): 0.99x vLLM at 8 clients and 0.83x at 32 alone; 1.08x and 0.94x with 1-5.

Status after session 22 (`lab/q4/sim_budget.py`): no combination of measured or estimated levers reaches 1.10x at
32 clients on this card; the 32-row decode step is the other half of that gap.

Even 1-5 together reach only about 0.96x at 32 clients by the session 8 arithmetic. 1.10x at 32 needs the prompt
pass about 3x faster, which means a prompt path built for this architecture: fused, in 16 bits, a single pass.

## Checklist for a new model or card

1. Run the HTTP benchmark for IronMule and vLLM once on the same host, with the power limit logged.
2. Split the wave into gather, prompt pass, decode steps and delivery using the trace timelines (`jobs_http.txt`).
3. Profile the steady decode step and the longest prompt pass with nsys, and rank the kernels by time.
4. Check for:
   - kernels at bandwidth (only fewer bytes help);
   - launch-bound steps (fuse, use CUDA graphs, keep graph shapes stable);
   - host gaps before passes (input setup, graph build, syncs).
5. MTP or a draft model: measure the draft calls' cost per step against the steps saved, per load band. It pays
   where a verify step costs about as much as a plain one (1 request), rarely from 8 requests on.
6. Keep exact changes exact (equal digests), and gate the rest.
