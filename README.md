<div align="center">

  <a id="ironmule"></a>
  <h1>IronMule · Local LLM inference</h1>

  <p><strong>Run a language model on your own hardware. Chat in a browser or connect an app through an OpenAI-compatible API.</strong></p>

  <p>IronMule can learn how to group and schedule requests on your CPU or GPU.<br>
  It tunes how the model runs and leaves the model weights unchanged.</p>

  <p><a href="#quick-start">Start a local chat</a> · <a href="#what-changes-when-the-server-learns">Turn on learning</a> · <a href="#how-much-faster">See the benchmarks</a> · <a href="#cuda-dream">Explore CUDA Dream</a></p>

  <a href="https://raw.githubusercontent.com/Tobayko/IronMule/main/docs/assets/ironmule-flow.mp4">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/ironmule-flow.jpg">
      <img src="docs/assets/ironmule-flow.webp" width="640" alt="Watch IronMule batch 32 requests on one GPU">
    </picture>
  </a>

  <p><a href="https://raw.githubusercontent.com/Tobayko/IronMule/main/docs/assets/ironmule-flow.mp4">Download the 15-second video (MP4, 8.4 MiB)</a> · German audio · English and German subtitles</p>

  <p>
    <a href="https://github.com/Tobayko/IronMule/actions/workflows/ci.yml"><img src="https://github.com/Tobayko/IronMule/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <img src="https://img.shields.io/badge/Python-3.10+-38bdf8" alt="Python 3.10+">
    <a href="LICENSE.md"><img src="https://img.shields.io/badge/License-Apache_2.0-facc15" alt="License: Apache 2.0"></a>
  </p>

</div>

[Connect an app](#connect-an-app) · [Hardware support](#hardware-support) · [How the Pilot learns](#the-pilot) · [Benchmarks](#how-much-faster) · [HTTP API](docs/HTTP.md)

## Quick start

On **Apple Silicon or Linux**, run the [installer](install.sh) and start a local chat.

```bash
curl -fsSL https://raw.githubusercontent.com/Tobayko/IronMule/main/install.sh | sh
ironmule start
```

If your shell cannot find `ironmule`, open a new terminal. On first use, confirm the suggested model download. Later starts use the first registered model.

The chat opens at [http://127.0.0.1:8080](http://127.0.0.1:8080) after the hardware checks. Press `Ctrl+C` to stop the server. If the port is busy, use `ironmule start --port 0`.

**Already have a GGUF file?** With the [GGML backend installed](#serve-a-gguf-on-linux-cpu), pass the file directly. This skips model registration and download.

```bash
ironmule start --gguf /path/to/chat.gguf
```

## Choose what IronMule does

| Goal | Start here | What happens |
| --- | --- | --- |
| Chat or serve an app | [Quick start](#quick-start) | A local server exposes the chat UI and API. A single GGUF worker starts with its scheduling agent off. |
| Adapt scheduling | [`--agent on`](#what-changes-when-the-server-learns) | The CPU controller tests settings for the current model and machine. |
| Learn from live traffic | [`--learning active`](docs/LIVE_LEARNING.md) | A separate, opt-in scheduler learns from recent requests. A candidate has to pass replay checks before serving. |
| Experiment with GPU code | [CUDA Dream](#cuda-dream) | A dedicated process generates, compiles and tests CUDA variants. Starting a normal server never launches this search. |

For example, a single chat may benefit from an immediate reply. When several clients arrive together, the scheduler can group their requests to use the hardware more efficiently. The [live dashboard](http://127.0.0.1:8080/live) shows the queue, first-token times and the controller's decisions.

Choose one scheduling mode per worker. The [experience journal](docs/EXPERIENCE.md) keeps local observations across restarts. Imported results can suggest an experiment. A new machine needs its own successful comparison.

## How much faster?

### Qwen3-32B on one A100 against vLLM

IronMule served **241 tokens/s with 8 clients** and **330 tokens/s with 32 clients**. That’s **22.02% and 12.36% more throughput** than the fastest archived vLLM run. With 32 clients, the median wait for the first text fell from **1.51 s to 1.21 s**.

| Clients | IronMule | Last vLLM | Change | Fastest vLLM | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100.03 | 51.78 | +93.18% | 54.08 | +84.97% |
| 8 | 241.03 | 183.27 | +31.52% | 197.53 | +22.02% |
| 32 | 329.63 | 273.18 | +20.66% | 293.37 | +12.36% |

**Median time to first text** in milliseconds, measured against the fastest archived vLLM run by throughput. Lower is better. With a single client, vLLM started replying 8.6 ms sooner.

| Clients | IronMule | vLLM |
| ---: | ---: | ---: |
| 1 | 118.5 | 109.9 |
| 8 | 363.3 | 766.6 |
| 32 | 1207.3 | 1514.6 |

**What that means for a chat app**

- **Faster first replies.** With eight clients, the median wait for the first text was **363 ms** versus **767 ms** for the fastest archived vLLM run.
- **Room for bursts.** IronMule handled a [load test up to 64 clients](lab/pk1/results/a100-recovery-20261212-swift.json) with **236 completed requests** and zero errors or cancellations.
- **Checked answers.** All **162 short-answer checks** in the comparison passed, along with [180 additional arithmetic and extraction questions](lab/pk1/results/a100-holdout-20261212-swift.json).

**How we measured.** The [December 12 IronMule run](lab/pk1/results/a100-ironmule-http-20261212-swift.jsonl) used Q4_K_M GGUF and the optional [`swift` profile](lab/pk1/rotate/README.md#run-locally) with a 1,280-token limit per prompt and answer combined. The table shows median total output tokens/s across three HTTP waves with 32-token answers. Repeated prompt patterns helped later waves. The first single-client wave reached 53.51 tokens/s.

The comparison uses four earlier vLLM 0.11.0 AWQ-Marlin runs on separate A100 SXM4 80 GB machines. [Pod 21](lab/pk1/results/a100-vllm-awq-pod21.jsonl) was the last and [pod 19](lab/pk1/results/a100-vllm-awq-pod19.jsonl) the fastest. IronMule led all four runs by at least 10% at every load.

[Full results, streaming pauses and harder tasks](docs/LAB.md#2026-12-12-a100-shared-ffn-inputs) · [Compare performance profiles](lab/pk1/rotate/README.md)

From the checkout, recalculate the result and preview the build without a GPU. The normal installer leaves the experiment off.

```bash
python -m lab.pk1.score_archive lab/pk1/results/a100-ironmule-http-20261212-swift.jsonl --summary
python -m lab.pk1.rotate.prepare --profile swift --output ./a100-trial --dry-run
```

[Archive scoring guide](docs/COMPARE.md#comparing-one-ironmule-server-with-the-a100-archive)

### RTX A6000 lab test with Qwen3.5-35B-A3B Q4_K_M

**vLLM comparison for 35B on the RTX A6000** — No matching vLLM run is available. All percentage gains below use the faster of two IronMule controls for throughput and the lower time for latency. The [A100 comparison](#qwen3-32b-on-one-a100-against-vllm) uses a different model and GPU.

#### 23 December 2026 · Mixed requests with 26 and 55 tokens

**G1 remains the last qualified configuration.** In an [isolated RTX A6000 test](docs/LAB.md#2026-12-23--the-paired-prefix-j8-veto-on-rtx-a6000), the candidate beat both controls in 194 of 198 comparisons. The four losses ruled it out. Two occurred on the 29 rows left after processing the first 26 tokens of each prompt together.

The [new CUDA variant and follow-up checks](docs/LAB.md#2026-12-23--j16-after-the-live-y-screen) have local build and CPU test evidence only. There is no new 35B service measurement or matched vLLM result. The latest measured G1 rates for mixed requests remain **102.27 and 105.50 output tokens/s** in the two test orders below.

#### 22 December 2026 · A second queue check before sending work

**G1 is still the qualified configuration.** On this A6000 it reached **102.27 / 105.50 output tokens/s** for 18 mixed requests, versus 89.62 / 86.34 for the faster original control. Copy throughput reached **392.75 / 390.31 tokens/s** versus 361.42 / 360.61. Both test orders together across G1 and three proposed successors returned 2,544 correct answers.

Checking the queue again without waiting let the three successors form **138 of 144** possible pairs at four and eight copy clients. The better-paired G1 control in each comparison formed **122** in total. Starting the 26-token prompt first reduced the median wait in all six 55/26 comparisons. The longer prompt waited more, and the maximum rose in five. The best mixed-throughput candidate across both orders gained 3.46% / 6.47% over G1 and lost 0.72% in each two-client copy test. **No G2 qualified.**

**vLLM comparison.** There is no matched 35B run on this GPU. [HTTP results](lab/portable_gpu/results/rtx-a6000-before-35b-20261222.json) · [Queue counts and follow-up CPU experiment](docs/KERNEL_PROFILE.md#checking-the-queue-before-sending-work)

#### 22 December 2026 · When do late requests reach the worker?

**No G2 qualified.** On a fresh RTX A6000, G1 achieved **402.21 / 404.03 tokens/s** on copy tasks versus 371.77 / 373.23 for the faster original control. Mixed throughput reached **108.39 / 109.22** versus 90.75 / 90.21. All 2,544 HTTP answers passed.

The second successor gained **2.00% / 3.01%** on mixed throughput against fresh G1. Its median time to first token rose **7.99%** in the second order. The new queue notification missed the first arrivals in all six 16-client mixed comparisons. All three plans improved the median for the 55- and 26-token pair in both orders. None held its maximum in both.

**No matched vLLM run** is available for this configuration. [Service results](lab/portable_gpu/results/rtx-a6000-wake-35b-20261222.json) · [Isolated tests and queue timing](docs/KERNEL_PROFILE.md#notification-before-the-first-response)

#### 22 December 2026 · Shorter waits for the 26-token request

**G1 remains the last qualified generation.** The controller tried three plans for the final 55- and 26-token prompts. All 2,544 HTTP answers passed. Each plan reduced the pair's median time to first token (TTFT) in both orders. Only the first also held the maximum in both. The 26-token request started in **33.09 / 33.16 ms** instead of 66.25 / 67.53 ms. The 55-token request waited longer, **66.11 / 66.31 ms** instead of 41.17 / 42.29 ms. Mixed throughput fell in one order and two-client throughput fell in both. **No G2 qualified.**

| Workload | Fresh G1 tokens/s | Faster original control | G1 gain |
| --- | ---: | ---: | ---: |
| Copy, all loads | 412.02 / 415.39 | 376.83 / 378.13 | +9.34% / +9.86% |
| Copy, 2 clients | 230.62 / 230.87 | 218.54 / 218.92 | +5.53% / +5.46% |
| Copy, 4 clients | 313.78 / 321.51 | 293.66 / 297.38 | +6.85% / +8.11% |
| Mixed tasks | 112.93 / 108.26 | 93.30 / 93.82 | +21.04% / +15.39% |

Values follow A/B/AA and B/A/AA order. **No matched vLLM run** exists for this 35B model, quantization, GPU and workload. [HTTP results](lab/portable_gpu/results/rtx-a6000-short-35b-20261222.json) · [Isolated CUDA checks](lab/portable_gpu/results/rtx-a6000-short-20261222.json) · [How the controller chose](docs/KERNEL_PROFILE.md#shorter-prompts-in-the-last-mixed-pair)

#### 22 December 2026 · Two more decode kernels tested in isolation

**G1 remains the last qualified generation.** All six 35B successors below lost throughput with two clients in at least one measurement order. IronMule used the earlier GPU profile to target a dense Q8 decode kernel. In [isolated RTX A6000 tests](docs/KERNEL_PROFILE.md#dense-decode-at-low-concurrency), both variants matched the CPU reference bit for bit. `warp-owner` beat both controls in **17/54** comparisons and `aligned-pair` in **13/54**. Neither qualified for a new 35B run. These synthetic inputs give no HTTP throughput, TTFT or vLLM comparison.

#### 22 December 2026 · Combined CUDA trial with Qwen3.5-35B-A3B

**G1 remains the last qualified generation.** On this RTX A6000 with a Xeon Gold 6342, G1 passed all checks against both original controls. All three proposed successors failed at least one check against fresh G1 controls. All **2,544 timed HTTP answers** passed the task checks.

| Workload | G1 tokens/s | Stronger original tokens/s | Gain | G1 median TTFT |
| --- | ---: | ---: | ---: | ---: |
| Copy, all loads | 371.96 / 366.91 | 339.69 / 340.37 | +9.50% / +7.80% | 220.01 / 224.03 ms |
| Copy, 2 clients | 210.39 / 208.06 | 199.03 / 199.22 | +5.70% / +4.44% | 83.73 / 85.17 ms |
| Copy, 4 clients | 291.27 / 276.81 | 268.31 / 270.50 | +8.55% / +2.34% | 143.87 / 144.27 ms |
| Mixed tasks | 96.05 / 91.44 | 84.04 / 83.16 | +14.29% / +9.96% | 202.18 / 216.49 ms |

Each pair follows the two measurement orders A/B/AA and B/A/AA. The second successor reached **383.12 / 386.25 tokens/s** on copy tasks. With mixed requests it reached **96.22 / 101.06 tokens/s**, versus **96.71 / 95.87** for its stronger G1 control. Median time to first token (TTFT) increased in both mixed comparisons. All three successors also lost throughput at two clients in both orders.

Both new kernels ran in the service trials. In [isolated tests](docs/KERNEL_PROFILE.md#isolated-results-on-a-fifth-a6000) J8 saved **17.75%** of kernel time at the median and J16 saved **0.58%**. The controller tried regrouping staggered requests in direct probes. It selected plans without that option for HTTP. [Complete service results](lab/portable_gpu/results/rtx-a6000-dual-35b-20261222.json) · [Experiment log](docs/LAB.md#2026-12-22--two-prompt-kernels-on-one-rtx-a6000)

**vLLM on 35B.** No comparison on the same model, quantization, GPU and workload is available. The comparison with vLLM on Qwen3-32B above uses an A100.

#### 22 December 2026 · 35B service test with the new CUDA kernel

**G1 qualified. All three proposed successors failed.** On an RTX A6000 with an AMD EPYC 7543, all 2,544 HTTP answers passed the task checks. Each column below compares G1 with the stronger original control for that metric. Lower time to first token (TTFT) is better.

| Workload | G1 tokens/s | Original tokens/s | Throughput gain | Median TTFT, G1 | Median TTFT, original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Copy, all loads | 409.95 / 409.87 | 344.86 / 344.59 | +18.87% / +18.94% | 192.20 / 204.57 ms | 219.17 / 220.16 ms |
| Copy, 4 clients | 321.13 / 320.76 | 272.31 / 271.66 | +17.93% / +18.08% | 114.46 / 113.87 ms | 136.89 / 137.40 ms |
| Mixed tasks | 109.13 / 107.44 | 92.60 / 93.21 | +17.86% / +15.27% | 189.74 / 171.44 ms | 221.43 / 217.67 ms |

The two values follow **A/B/AA** and **B/A/AA** order. The fastest successor reached **425.57 / 429.27 tokens/s** on copy tasks. In the second mixed comparison, throughput fell from **113.82 to 103.36 tokens/s** and median TTFT rose from **160.82 to 203.66 ms** against the better G1 control. The watcher kept G1. [All trials and both controls](lab/portable_gpu/results/rtx-a6000-j8-35b-20261222.json) · [Experiment log](docs/LAB.md#2026-12-22--routed-prompt-multiplication-on-rtx-a6000)

**vLLM on 35B.** No matching run exists for this GPU, model and workload. The A100 results above use Qwen3-32B.

#### 22 December 2026 · Faster prompt matrix multiplication

The [new fixed-depth kernel](docs/KERNEL_PROFILE.md#fixed-depth-experiment) used **19.00% less GPU time** at the median on an RTX A6000. It won **180/180** comparisons against the faster of two original controls, including **18/18** at the previously problematic 26-row size. The smallest saving was **5.79%**. The kernel outputs matched the original byte for byte. These are isolated CUDA timings with synthetic expert routing. The 35B trials above measured the full service, including a scheduling change. No vLLM kernel was timed here.

#### 22 December 2026 · Two CUDA kernels on three RTX A6000 cards

In [isolated tests](docs/KERNEL_PROFILE.md#mixed-prompt-kernel-timings-on-22-december), `direct-writeback` reduced median kernel time by **2.73% and 3.13%** on the first two cards. It beat both original controls in **120/120** comparisons. `share-first-k` saved **4.83% and 5.06%** at the median but lost three 26-row cases on the second card. IronMule stopped that trial before serving. Both kernels matched the original GPU output byte for byte on all tested inputs.

A [third A6000](lab/portable_gpu/results/rtx-a6000-j8-repeat-20261222.json) exposed one loss for `direct-writeback`. Across all three devices, `direct-writeback` won **179/180** comparisons and `share-first-k` won **177/180**. All four losses involved 26 rows. Neither kernel advanced to the HTTP trial.

The tests used ten prompt sizes observed in the 35B profile and three synthetic routing patterns. The percentages describe kernel time only. There is no matched 35B vLLM measurement.

#### 21 December 2026 · Where the A6000 spends time on a prompt

The [35B CUDA profile](docs/KERNEL_PROFILE.md#measured-a6000-profile) found that one fused Q4_K matrix multiplication took **33.98% and 33.94%** of summed prefill kernel time for staged 7+9 requests. The two token-selection kernels together took **0.023%** in each pass. With four parallel copy requests the leading multiplication used a different tile size and took **29.94% and 30.06%**. All 224 responses passed the task checks across the profiled and untraced runs.

Dream nominated the eight-column kernel for isolated tests. The profile measures shares of GPU work. It shows no new HTTP speedup, G2 qualification or matched 35B vLLM result.

#### 21 December 2026 · A6000 requalification with Intel Xeon E5-2683 v4

**The first generation failed on this host.** All 636 responses matched, including both controls and repeated tasks. The candidate improved regular throughput, but mixed throughput fell 9.18% in the first order. Median time to first token increased at two and four clients in both orders. IronMule kept the original and stopped before the new 2+14 and 7+9 scheduling candidate could run.

| Original → attempted G1 | A, B, AA | B, A, AA |
| --- | ---: | ---: |
| Regular output tokens/s | 354.72 → 382.75 (+7.90%) | 355.97 → 379.07 (+6.49%) |
| Mixed output tokens/s | 79.38 → 72.10 (−9.18%) | 76.38 → 77.34 (+1.26%) |
| Four clients, median time to first token | 150.07 → 154.37 ms | 149.74 → 162.89 ms |
| Mixed P95 time to first token | 538.14 → 486.20 ms | 542.31 → 461.88 ms |

The separate eight-row CUDA reduction took 5.44% and 19.92% less time than the faster control. No G2 used it in the 35B service on this host. A matched 35B vLLM comparison remains unavailable.

#### 21 December 2026 · Load-dependent CUDA reduction on A6000 with AMD EPYC 7543

**G1 qualified again. All three G2 candidates were rejected.** IronMule checked 2,544 responses across four trials, including both controls and repeated tasks. All matched. Each column below uses the stronger original control for that metric. There is no matching 35B vLLM result.

| Original → local G1 | A, B, AA | B, A, AA |
| --- | ---: | ---: |
| Regular output tokens/s | 348.77 → 410.56 (+17.71%) | 343.40 → 407.31 (+18.61%) |
| Four clients, output tokens/s | 278.10 → 320.13 | 271.57 → 318.94 |
| Mixed output tokens/s | 88.85 → 110.30 (+24.15%) | 93.60 → 107.56 (+14.92%) |
| Mixed P95 time to first token | 488.32 → 378.86 ms | 484.27 → 369.48 ms |

The first candidate improved mixed throughput by 5.86% and 3.77% against its own G1 controls. It regressed at two and eight clients and cut the overall median time to first token by only 0.59% in one order. The other candidates lost mixed throughput in both orders. All three cut four-client P95 time to first token by 2.06% to 3.06%.

The isolated CUDA reduction took 6.16% and 6.00% less time at exactly eight output rows. The new path ran during eight-client copy requests and never fired in the mixed workload. The mixed gains cannot be attributed to that kernel.

#### 21 December 2026 · Selective prompt triples on A6000 with Intel Xeon Gold 6342

**G1 remains qualified.** IronMule tested whether grouping three short prompts could reduce the wait for the last first token. The 35B test has no matching vLLM run. See the [separate 32B comparison on A100](#qwen3-32b-on-one-a100-against-vllm).

| Original control → G1 | A, B, AA | B, A, AA |
| --- | ---: | ---: |
| Regular output tokens/s | 344.31 → 374.28 (+8.70%) | 344.66 → 373.96 (+8.50%) |
| Four clients, output tokens/s | 271.40 → 295.06 (+8.72%) | 273.30 → 294.20 (+7.65%) |
| 16 clients, output tokens/s | 490.14 → 547.86 (+11.78%) | 487.95 → 549.06 (+12.52%) |
| Mixed output tokens/s | 83.97 → 96.96 (+15.47%) | 85.33 → 94.75 (+11.04%) |
| Mixed P95 time to first token | 540.75 → 402.89 ms | 535.77 → 401.74 ms |

| Successor vs. local G1 | Regular tokens/s | Mixed tokens/s | Four-client P95 TTFT | Mixed P95 TTFT |
| --- | ---: | ---: | ---: | ---: |
| 1 | +4.72% / +4.94% | -3.74% / +0.76% | -2.73% / -2.39% | +7.04% / -7.44% |
| 2 | +4.25% / +5.05% | -2.86% / +1.32% | -0.32% / +17.22% | +8.13% / +5.58% |
| 3 | +4.74% / +5.19% | -5.62% / +1.41% | -2.57% / -2.93% | +1.78% / -3.81% |

Each pair follows A/B/AA and B/A/AA relative to the better control in each order. Lower time to first token (TTFT) is better. All 12 direct triple probes failed a separate greedy check, so the three HTTP nominees used pairs. All 2,544 HTTP answers passed. Each nominee lost mixed throughput in the first order. The third also lost 0.88% throughput at four clients in that order. None qualified as G2.

#### 21 December 2026 · Earlier queue dispatch on A6000 with Intel Xeon Gold 6342

**G1 remains qualified.** IronMule tried sending waiting requests to the worker before starting the output readers. Each figure uses the stronger of two controls in its own order. The 35B test has no matching vLLM run. See the [separate 32B comparison on A100](#qwen3-32b-on-one-a100-against-vllm).

| Original control → G1 | A, B, AA | B, A, AA |
| --- | ---: | ---: |
| Regular output tokens/s | 342.07 → 377.27 (+10.29%) | 342.94 → 375.66 (+9.54%) |
| Four clients, output tokens/s | 268.18 → 295.78 (+10.29%) | 271.83 → 295.16 (+8.58%) |
| 16 clients, output tokens/s | 484.07 → 552.01 (+14.04%) | 485.56 → 551.56 (+13.59%) |
| Mixed output tokens/s | 82.09 → 101.86 (+24.09%) | 85.57 → 98.78 (+15.44%) |
| Mixed P95 time to first token | 543.39 → 402.75 ms | 533.29 → 415.15 ms |

| Successor vs. local G1 | Regular tokens/s | Mixed tokens/s | Four-client P95 TTFT | Mixed P95 TTFT |
| --- | ---: | ---: | ---: | ---: |
| 1 | +4.17% / +4.87% | +5.31% / -5.74% | -1.97% / -2.63% | -0.21% / +9.52% |
| 2 | +4.01% / +5.00% | -5.66% / -5.43% | +20.23% / -2.28% | +2.27% / +2.85% |
| 3 | +5.42% / +5.53% | +4.19% / +0.55% | -3.03% / -3.10% | -6.41% / +5.78% |

The pairs above follow A/B/AA and B/A/AA. Lower time to first token (TTFT) is better. The third successor improved four-client P95 and mixed throughput in both orders. It lost mixed P95 in the second order and two-client throughput in both. All 2,544 HTTP answers passed the task checks. None of the three successors qualified as G2.

#### 21 December 2026 · First-token latency on A6000 with AMD EPYC 7543

**G1 remains qualified.** The original control → G1 figures below use the better control in each order. Throughput is total output tokens per second. There is no matching 35B vLLM result on this GPU.

| HTTP workload | Order 1 (A, B, AA) | Order 2 (B, A, AA) |
| --- | ---: | ---: |
| Regular, all loads combined | 380.29 → 414.32 (+8.95%) | 378.81 → 411.29 (+8.57%) |
| Four concurrent requests | 301.37 → 322.34 (+6.96%) | 300.65 → 320.02 (+6.44%) |
| 16 concurrent requests | 543.15 → 615.51 | 538.31 → 608.66 |
| Mixed tasks | 92.90 → 109.00 (+17.33%) | 94.69 → 108.96 (+15.07%) |
| Mixed median time to first token | 220.37 → 189.08 ms | 218.54 → 181.43 ms |

The search gave more weight to slow first replies. All three successors reduced four-client P95 time to first token in both orders, by 1.56% to 4.10% against G1. The second successor improved mixed throughput by 1.46% and 5.40%, but mixed P95 rose by 0.97% in the second order. Regular throughput gains of 3.91% and 3.47% also missed the 5.57% minimum set by the watcher after the controls varied. All 2,544 HTTP answers passed the task checks. No successor qualified as G2.

#### 20 December 2026 · Partial streaming on A6000 with AMD EPYC 7543

**G1 remains qualified.** IronMule retested the original and G1 on this host. Each cell shows the better original control → G1. Rates are total output tokens per second. These gains are relative to IronMule’s original configuration. A 35B comparison with vLLM is still open.

| HTTP workload | Order 1 (A, B, AA) | Order 2 (B, A, AA) |
| --- | ---: | ---: |
| Regular, all loads combined | 379.64 → 413.52 (+8.93%) | 380.65 → 410.81 (+7.92%) |
| 16 concurrent requests | 541.38 → 610.16 | 542.21 → 609.53 |
| Mixed tasks | 94.96 → 111.21 (+17.11%) | 93.92 → 111.43 (+18.64%) |
| Mixed median time to first token | 216.95 → 168.44 ms | 220.15 → 178.62 ms |

IronMule tried starting a small group while letting other short requests join in arrival order. The rule ran in three of six mixed HTTP trials. In separate direct tests with seven requests followed by nine more, all 82 candidate probes matched the reference output. None of the six HTTP trials reproduced an exact 7+9 split.

All 2,544 HTTP answers passed the task checks. The third successor improved mixed throughput by 1.05% and 2.28% over G1, but the 95th percentile of time to first token rose by 3.48% and 0.56%. It also slowed first replies at four concurrent requests in the first order. None of the three successors qualified as G2.

#### 20 December 2026 · A6000 with Intel Xeon Gold 6342

IronMule requalified its first configuration (G1) on this host. Each cell shows the better original control → G1. The throughput is total output tokens per second. Lower time to first token (TTFT) is better.

| HTTP workload | Order 1 (A, B, AA) | Order 2 (B, A, AA) |
| --- | ---: | ---: |
| Regular, all loads combined | 345.35 → 372.07 (+7.74%) | 340.34 → 373.15 (+9.64%) |
| 16 concurrent requests | 488.58 → 545.04 | 483.87 → 548.11 |
| Mixed tasks | 84.76 → 103.66 (+22.31%) | 84.07 → 95.88 (+14.05%) |
| Mixed median TTFT | 243.50 → 188.67 ms | 243.95 → 199.87 ms |

**G1 remains qualified.** The closest of three successors raised mixed throughput by 5.23% and 3.31% over G1. It lost throughput at two concurrent requests in one order and increased mixed median TTFT by 1.42% in the other. All 2,544 HTTP answers passed the task checks.

In a separate test, nine requests joined after the first token of an initial seven. All 12 probes that synchronized the next decode step changed the expected output. IronMule excluded that option before HTTP selection. This is a lab experiment.

#### 20 December 2026 · A6000 with AMD EPYC 7543

On 20 December 2026, IronMule’s first qualified configuration (G1) delivered **407.92 and 408.38 output tokens/s** across the regular workload on one RTX A6000 with an AMD EPYC 7543. That’s **18.39% and 18.45% more throughput** than the faster original run in each test order.

Each cell shows **original → G1** in total output tokens/s across concurrent requests. A and AA are independent runs of the original IronMule configuration. B is G1. We calculated the gains before rounding.

| HTTP workload | Order 1 (A, B, AA) | Order 2 (B, A, AA) |
| --- | ---: | ---: |
| **Regular, all loads combined** | **344.55 → 407.92 (+18.39%)** | **344.78 → 408.38 (+18.45%)** |
| 2 concurrent requests | 201.98 → 226.55 (+12.16%) | 202.11 → 226.65 (+12.14%) |
| 4 concurrent requests | 273.82 → 319.29 (+16.60%) | 271.29 → 318.77 (+17.50%) |
| 8 concurrent requests | 343.33 → 415.93 (+21.15%) | 345.57 → 416.54 (+20.54%) |
| 16 concurrent requests | 502.67 → 599.63 (+19.29%) | 503.64 → 601.82 (+19.49%) |
| **Mixed tasks** | **92.33 → 108.22 (+17.21%)** | **92.00 → 105.88 (+15.09%)** |

At 16 concurrent requests, the median per-request rate was **37.74 and 37.89 tokens/s**. Across the regular workload, median time to first token fell from 220.67 to 186.95 ms and from 222.27 to 186.53 ms, using the lower control time in each order.

Each run included 88 number-copy requests and 18 short arithmetic, extraction and factual questions. All 636 answers in the G1 comparison passed. **G1 remains the qualified configuration.** Each of the three proposed successors lost mixed-task throughput in at least one order. This experiment uses a separate lab build. The public server’s `--agent on` option does not run it.

<details>
<summary>Earlier RTX A6000 comparison from 19 December 2026</summary>

On 19 December 2026, a separate lab build compared its first qualifying variant (B) with the original (A) and a repeat (AA). Each percentage uses the stronger control for that metric.

| Run order | Output tokens/s (A / AA → B) | Change | Median time to first token in ms (A / AA → B) | Change |
| --- | ---: | ---: | ---: | ---: |
| A, B, AA | 373.08 / 369.14 → 403.15 | +8.06% | 223.37 / 226.71 → 204.21 | −8.58% |
| B, A, AA | 371.79 / 360.62 → 404.03 | +8.67% | 226.70 / 240.44 → 198.36 | −12.50% |

All 636 answers passed the checks, including 108 on mixed tasks. The public server’s `--agent on` option does not run this experiment.

**The second candidate did not qualify against the first generation.** All 636 additional answers passed. In the two orders above, throughput rose by 4.36% and 5.19% and overall median time to first token fell by 13.67% and 17.45%. Median waits increased by 3.05% and 1.60% at eight concurrent requests and by 13.14% and 7.64% on mixed tasks.

</details>

<details>
<summary>More performance highlights on CPU and NVIDIA GPUs</summary>

<a id="what-the-pilot-found-on-an-a100"></a>

- **Faster startup on A100.** Across six paired cold starts, the first 32 answers finished in a median of **51.06 seconds**, down from 55.29 seconds, with identical tokens. [Calibration experiment](https://github.com/Tobayko/IronMule/blob/4b6971e5ba59f0fb74bf56cf7a4249b5d88fb9d5/lab/pk6/local-calibration.md)
- **Local chat on four Intel Xeon vCPUs.** Qwen3-4B Q8_0 delivered **10.1 tokens/s** in IronMule versus 8.0 in llama-server and 8.6 in Ollama. Each scored 49/50 in this single run. [CPU measurements](docs/LAB.md#2026-11-13-cmp1-ironmule-against-llamacpp-ollama-and-lm-studio-on-this-cpu-same-gguf)

<a id="single-gpu-inference-against-vllm"></a>

- **Same GGUF on NVIDIA L40S.** At 32 clients, IronMule served Qwen3-32B at **174.5 tokens/s** versus 130.4 in llama-server. [Same-file comparison](docs/LAB.md#2026-11-18-qwen3-32b-on-nvidia-l40s-identical-gguf) · [Native AWQ comparison with vLLM](docs/LAB.md#2026-11-18-qwen3-32b-gguf-and-native-awq-on-one-l40s)

</details>

<details>
<summary>Apple Silicon and NVIDIA GPUs (MLX path)</summary>

On MLX, IronMule checks that exact mode matches stock MLX token by token before use.

| Model (4-bit) | Apple M1 Max | NVIDIA Tesla T4 | T4, opt-in `--compute-dtype float32` |
| :-- | --: | --: | --: |
| Gemma 3 1B | **1.61× · +61%** | **1.82× · +82%** | — |
| Gemma 3 4B | **1.27× · +27%** | 1.05× · +5% | **1.91× · +91%** |
| Gemma 3 12B | **1.11× · +11%** | 1.03× · +3% | **2.04× · +104%** |

Each device is compared with stock MLX on that device. The float32 column uses different arithmetic and requires a quality check. Results for six more model families, native kernels and server batching are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

</details>

## Choose your backend

### Serve a GGUF on Linux CPU

You need Python 3.10 or newer, a C/C++ toolchain, CMake, Git, `patch` and a local GGUF with a chat template. This example uses Python 3.12. Replace the model path in the last command.

```bash
git clone https://github.com/Tobayko/IronMule.git
cd IronMule
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cpu]'
python tools/build_ggml.py --env-file .venv/ggml.env
source .venv/ggml.env
ironmule setup --mode server
ironmule serve --gguf /path/to/Qwen3-4B-Q8_0.gguf --agent on
```

In a new shell, source both `.venv/bin/activate` and `.venv/ggml.env` before serving again. For a GPU build, see [hardware support](#hardware-support).

### Run an MLX model

To pick an MLX model explicitly, use the quick start installer or install from a checkout with `python -m pip install -e .` on Apple Silicon or `python -m pip install -e '.[cuda]'` on supported NVIDIA systems.

```bash
ironmule doctor
ironmule setup --mode server
ironmule models add mlx-community/gemma-3-1b-it-4bit --download
ironmule serve --model mlx-community/gemma-3-1b-it-4bit
```

### Connect an app

Open a second terminal. Use the model ID from the first command in the second request.

```bash
curl -sS http://127.0.0.1:8080/v1/models

curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gguf/Qwen3-4B-Q8_0","messages":[{"role":"user","content":"What is continuous batching?"}],"stream":true}'
```

Point your client at `http://127.0.0.1:8080/v1`. See the [HTTP API](docs/HTTP.md) for supported routes, authentication and TLS.

<a id="gguf-controller-decisions-during-load-changes"></a>

## What changes when the server learns?

By default, `ironmule start --gguf MODEL.gguf` uses one worker with the agent off. Add `--agent on` to test local scheduling settings. For MLX models, the agent can also change the engine and arithmetic, which may change answers.

Use automatic placement to let IronMule choose between available CPU and GPU workers on Linux.

```bash
ironmule start --gguf /path/to/chat.gguf --placement auto
```

Automatic placement checks the workers and enables their agents. Pass `--agent off` to keep routing active with the worker agents disabled. A learned route requires a tested combination of prompt length, reply limit and queue load. Try a **Reply limit** of 64 tokens in the chat. The default 1,024-token limit uses the shortest queue.

Open [the live dashboard](http://127.0.0.1:8080/live) to see active requests, queue length, first-token times and agent decisions. The chat shows the last route across the server. [Hardware placement guide](training/hardware-placement.md)

## Hardware support

| Hardware | How to run |
| --- | --- |
| Linux x86-64 CPU | Use the GGUF build above or MLX for Linux CPU. |
| NVIDIA GPU | Use MLX with CUDA or add `--auto` to the GGML build command with the CUDA toolkit installed. Automatic builds can fall back to CPU. Check `/health` or target an A100 explicitly with `--cuda 80`. |
| Apple Silicon | Use MLX with Metal. Published tests include the M1 Max. |
| AMD Radeon | Experimental GGUF support. Build with `--rocm` or `--rocm gfx1100`, source the environment file and run `ironmule doctor --ggml rocm`. Serving performance remains unmeasured. |
| Google TPU | [Research and calibration](docs/TPU.md) only. HTTP serving is unavailable. |

Tested model families include Qwen 3, Gemma 3, Llama 3 and Mistral. See [runtime](docs/RUNTIME.md) and [limits](docs/LIMITS.md) for supported configurations.

## The Pilot

The Pilot is a small scheduler that runs on the CPU. It reads 20 inputs, including queue length, available cores and recent timings. It can choose thread count, batch size, how many prompt tokens to process and whether to use a draft model.

The shipped weights were trained with reinforcement learning on simulated servers using measured hardware costs. The full training simulator and recipe are private. [CPU weights](ironmule/pilot_weights.npz) · [GPU weights](ironmule/pilot_weights_gpu.npz) · [Implementation](ironmule/pilot.py)

### What does the controller learn on your machine?

- **CPU threads.** While idle, the agent can replay recent traffic and test settings. Repeated trials must preserve the tokens and improve decode time. Set `IRONMULE_PILOT_LEARN=0` to disable [local thread learning](docs/LAB.md#2026-11-18--from-scratch-hardware-model-two-concurrent-decodes).
- **Prompt budget.** The agent tests how much new work to accept while replies are streaming. [How admission learning works](docs/AGENT.md#learning-a-prompt-budget)
- **Batch size and routing.** The controller tests settings on fresh requests and can [restore a proven configuration](training/README.md#serving-the-proposed-width-and-testing-its-rollback).

### Keep your own experiment history

From a source checkout, use the [local journal](ironmule/experience.py) to record observations from your own experiments. Give each observation a scope, such as a model and device. You choose which data to store.

```python
from pathlib import Path
from ironmule.experience import Memory

journal = Memory(Path.home() / ".ironmule" / "experience")
trial = journal.append("example", {"model": "demo", "device": "cpu"}, {"threads": 4})
print(trial, journal.verify()["entries"])
```

`python -m ironmule.experience --help` lists the verification, import and backup commands. Imported records stay marked as imported and cannot change the active server. Treat exports as private because they include the original records and attached files. Keep the local key for restoring authenticated backups.

## CUDA Dream

**An opt-in experiment for a dedicated Linux GPU.** Dream uses measured timings to select and combine CUDA implementations for a pinned Qwen3.5-35B-A3B GGUF. The generator can change how the GPU selects tokens and processes groups of prompts within a defined set of operations. It builds each candidate in a private checkout and tests it in isolated workers.

An independent watcher compares the candidate with two fresh runs of the last qualified worker. It checks answer quality, throughput and latency, including time to first token. A pass sets the starting point for the next trial. A veto keeps the current worker. Dream preserves the original and its successors for rollback.

After a hardware switch, previous results can suggest a first candidate. The new GPU must qualify it locally. When both comparison orders show a repeatable first-token slowdown at the same load, Dream can generate another CUDA layout. The [generation guide](docs/GENERATIONS.md) explains how to inspect a run or reopen a verified predecessor after a failure.

The [GPU kernel profiler](docs/KERNEL_PROFILE.md) separates prompt processing from early decoding. It can nominate a repeated bottleneck for isolated CUDA experiments. An [offline comparison with random search](docs/KERNEL_PROFILE.md#does-the-trained-ranking-beat-random-search) found no consistent advantage for the existing reduction ranking. Neither measurement changes serving.

Watch completed comparisons and pending trials in the [local Dream dashboard](docs/GENERATIONS.md#watch-a-study-locally). Run `python -m lab.portable_gpu.dashboard "$WORK/generations"` and open the loopback address it prints.

[Latest A6000 results, rejected configurations and the post-veto CUDA probe](docs/WIDTH_HANDOFF.md)

### Odd prompt triples on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule tested a selective triple at the start of an odd run of equally long cold prompts. The same load-aware CUDA search kept the paired controls and a separate trial without burst dispatch. The HTTP tests preserve natural arrival timing. Separate direct probes keep the same output checks on 2+14, 10+6 and 7+9. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.70% / +8.50% | -6.32% / -5.73% | +15.47% / +11.04% | -23.54% / -19.13% |
| Trial 1 vs. G1 | +4.72% / +4.94% | -24.32% / -5.58% | -3.74% / +0.76% | +8.67% / -5.63% |
| Trial 2 vs. G1 | +4.25% / +5.05% | -18.97% / -23.61% | -2.86% / +1.32% | +3.88% / +4.71% |
| Trial 3 vs. G1 | +4.74% / +5.19% | -22.94% / -16.17% | -5.62% / +1.41% | +2.06% / +0.20% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](lab/portable_gpu/results/rtx-a6000-mixed-odd-20261221.json) · [Scheduling and checks](docs/GENERATIONS.md#selective-triples-for-odd-runs) · [Experiment log](docs/LAB.md)

### Earlier FIFO joins on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule could send new requests after the first command reached the worker and before starting the output readers. Every verified early arrival had to match the queued request in FIFO order. The HTTP tests preserve natural arrival timing. Separate direct probes keep the same output checks on 2+14, 10+6 and 7+9. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +10.29% / +9.54% | -28.15% / -22.34% | +24.09% / +15.44% | -25.84% / -22.09% |
| Trial 1 vs. G1 | +4.17% / +4.87% | -23.81% / -0.26% | +5.31% / -5.74% | +3.23% / +27.81% |
| Trial 2 vs. G1 | +4.01% / +5.00% | -6.16% / -11.13% | -5.66% / -5.43% | +11.90% / +10.33% |
| Trial 3 vs. G1 | +5.42% / +5.53% | -23.41% / -9.88% | +4.19% / +0.55% | -7.23% / -0.65% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](lab/portable_gpu/results/rtx-a6000-mixed-early-20261221.json) · [Scheduling and checks](docs/GENERATIONS.md#earlier-fifo-joins-after-the-first-write) · [Experiment log](docs/LAB.md)

### Protecting long waits on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule used the previous tail latency regressions to rank programs by the slowest first replies to mixed tasks and groups of four. It could also try the original four-column CUDA path while retaining the other columns. The HTTP tests preserve natural arrival timing. Separate direct probes keep the same output checks on 2+14, 10+6 and 7+9. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with AMD EPYC 7543 32-Core Processor. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.95% / +8.57% | -23.53% / -16.23% | +17.33% / +15.07% | -14.20% / -16.98% |
| Trial 1 vs. G1 | +3.69% / +3.35% | -1.96% / -1.93% | -2.31% / +1.61% | +3.72% / -1.10% |
| Trial 2 vs. G1 | +3.91% / +3.47% | -3.43% / -8.95% | +1.46% / +5.40% | -3.18% / -6.00% |
| Trial 3 vs. G1 | +4.43% / +3.55% | -6.04% / -7.54% | -4.00% / +0.30% | +20.07% / +9.35% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](lab/portable_gpu/results/rtx-a6000-mixed-tail-20261221.json) · [Scheduling and checks](docs/GENERATIONS.md#protecting-long-waits-while-ranking-cuda-programs) · [Experiment log](docs/LAB.md)

### Partial streaming on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule learned a cutoff for streaming short requests after a small initial group. The HTTP tests preserve natural arrival timing. Separate direct probes keep the same output checks on 2+14, 10+6 and 7+9. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with AMD EPYC 7543 32-Core Processor. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.93% / +7.92% | -17.67% / -4.97% | +17.11% / +18.64% | -22.36% / -18.86% |
| Trial 1 vs. G1 | +3.55% / +3.88% | +3.87% / -3.68% | +2.77% / -1.13% | -5.52% / +8.80% |
| Trial 2 vs. G1 | +3.41% / +3.43% | +7.90% / -6.97% | -3.80% / -0.79% | +5.39% / +2.61% |
| Trial 3 vs. G1 | +3.78% / +3.11% | -7.41% / -0.77% | +1.05% / +2.28% | -2.77% / -6.84% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](lab/portable_gpu/results/rtx-a6000-mixed-fifo-20261220.json) · [Scheduling and checks](docs/GENERATIONS.md#streaming-a-partial-fifo-group) · [Experiment log](docs/LAB.md)

### Joint decode on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule can try decoding the next token together for early and late requests once each has received its first token. The live HTTP test keeps natural arrival timing. The separate 7+9 test releases nine requests after the first token of the initial seven. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +7.74% / +9.64% | -5.64% / -8.88% | +22.31% / +14.05% | -22.52% / -18.07% |
| Trial 1 vs. G1 | +4.32% / +4.54% | -12.08% / -4.61% | -5.18% / -1.18% | +17.33% / +10.06% |
| Trial 2 vs. G1 | +5.31% / +5.63% | -24.03% / -16.17% | +5.23% / +3.31% | -9.32% / +1.42% |
| Trial 3 vs. G1 | +4.57% / +5.45% | -2.75% / -14.67% | -4.30% / -2.65% | +21.35% / +9.67% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](lab/portable_gpu/results/rtx-a6000-mixed-join-20261220.json) · [Scheduling and checks](docs/GENERATIONS.md#joint-decode-after-staggered-arrivals) · [Experiment log](docs/LAB.md)

### Retained arrival split on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule retained the 7+9 direct probe from two studies and excluded a pairing change after twelve output mismatches. It can now test a different CUDA launch on one locally supported width while keeping the parent grid for other widths. In all three searches the best repeatable eight-column margin remained below 1%, so the isolated launch stayed out of the HTTP trials. The 7+9 direct timings improved, but every candidate lost mixed throughput in at least one HTTP order. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with AMD EPYC 7543 32-Core Processor. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +18.39% / +18.45% | -15.28% / -16.08% | +17.21% / +15.09% | -15.63% / -8.22% |
| Trial 1 vs. G1 | +4.37% / +3.98% | -14.11% / -11.08% | -3.93% / -7.69% | +18.38% / +2.45% |
| Trial 2 vs. G1 | +3.16% / +2.53% | -12.91% / +1.64% | +2.43% / -6.01% | -2.31% / +8.42% |
| Trial 3 vs. G1 | +3.23% / +3.46% | -14.95% / -2.04% | -6.60% / +2.84% | +26.51% / -8.41% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each individual load must also pass the watcher checks.

[Measurements](lab/portable_gpu/results/rtx-a6000-mixed-retained-20261220.json) · [Scheduling and checks](docs/GENERATIONS.md#retaining-a-verified-split-after-output-divergence) · [Experiment log](docs/LAB.md)

### Staggered arrivals on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule identified a recurring arrival pattern in the previous study. Seven requests initially reached the worker, then nine more joined. This became an additional direct CUDA probe. In all 12 direct tests with additional pairing, the 7+9 output differed from the reference. IronMule excluded this option before the HTTP trials. The HTTP comparison follows the original workload. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.95% / +9.29% | -5.75% / -20.04% | +19.62% / +16.64% | -28.48% / -21.08% |
| Trial 1 vs. G1 | +2.52% / +2.92% | -16.24% / -23.40% | -5.26% / +2.79% | +10.87% / -0.73% |
| Trial 2 vs. G1 | +2.16% / +3.39% | -6.37% / -21.69% | -9.75% / +1.59% | +35.10% / +2.28% |
| Trial 3 vs. G1 | +2.31% / +4.28% | -6.39% / -3.24% | -0.38% / -2.72% | -2.36% / -6.63% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each individual load must also pass the watcher checks.

[Measurements](lab/portable_gpu/results/rtx-a6000-mixed-stagger-20261220.json) · [Scheduling and checks](docs/GENERATIONS.md#learning-an-arrival-split) · [Experiment log](docs/LAB.md)

### Load-aware search on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule checked 2,544 HTTP answers on Qwen3.5-35B-A3B-Q4_K_M. The host used AMD EPYC 7763 64-Core Processor and one RTX A6000. The comparison covers concurrency 2, 4, 8 and 16 and a separate mixed workload. Both measurement orders must pass every panel.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +11.49% / +10.34% | -6.48% / -16.17% | +36.04% / +16.59% | -22.61% / -16.70% |
| Trial 1 vs. G1 | +2.77% / +3.67% | -6.26% / +3.29% | -7.43% / -6.50% | +2.16% / +8.05% |
| Trial 2 vs. G1 | +1.88% / +8.46% | -9.43% / -11.22% | -10.49% / +21.71% | +12.97% / -0.45% |
| Trial 3 vs. G1 | +2.75% / +2.71% | -9.50% / -7.11% | -1.14% / -6.26% | +11.96% / +25.21% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. All results are local to this workload and device.

[Measurements](lab/portable_gpu/results/rtx-a6000-mixed-adaptive-20261220.json) · [Search and qualification](docs/GENERATIONS.md#load-aware-search) · [Experiment log](docs/LAB.md)

### Paired dispatch on RTX A6000

**One successor improved all seven metrics at concurrency two in both orders. It did not qualify as G2.** On an Intel Xeon Gold 6342 with one RTX A6000, IronMule qualified G1 from scratch against the original Qwen3.5-35B-A3B-Q4_K_M worker. The second successor reduced p95 time to first token at concurrency two by 6.98% and 4.97% versus G1. Its p95 increased at concurrency four, and mixed throughput fell 3.22% in the second order.

Each cell shows A/B/AA followed by B/A/AA. B is compared with the stronger control for that metric. A negative time change is faster.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.81% / +9.65% | -7.04% / -11.83% | +12.90% / +12.59% | -16.48% / -20.79% |
| Trial 1 vs. G1 | +1.89% / +2.52% | -10.69% / -16.39% | -5.62% / +3.43% | +6.69% / -3.79% |
| Trial 2 vs. G1 | +3.83% / +2.39% | -18.21% / -3.60% | +5.49% / -3.22% | -12.08% / +3.75% |
| Trial 3 vs. G1 | +2.72% / +2.97% | -8.43% / -15.02% | +4.10% / -0.18% | -1.34% / +8.47% |

The search ran 77 direct probes and nominated three distinct strategies that shared one generated two-slab CUDA header. All 2,544 HTTP answers passed the task checks. The watcher rejected all three successors. G1 remained the last qualified generation in this journal. These are measurements of whole strategies on this host.

[Measurements](lab/portable_gpu/results/rtx-a6000-mixed-dual-20261219.json) · [Experiment details](docs/LAB.md) · [Verification](docs/GENERATIONS.md)

### Worker admission on RTX A6000

**G1 passed both comparisons on this host. All three successors were vetoed.** IronMule ran Qwen3.5-35B-A3B-Q4_K_M on an RTX A6000 with an AMD EPYC 7543. G1 picked up a late arrival in four of eleven worker waits. All 2,544 HTTP answers passed the task checks. The host changed since the preceding run. These figures measure the whole configuration against controls on this host.

Each cell shows A/B/AA followed by B/A/AA. B is compared with the stronger control for that metric. A negative time change is faster.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +12.97% / +15.45% | -5.79% / -27.87% | +21.02% / +20.54% | -21.88% / -25.47% |
| Trial 1 vs. G1 | +3.52% / +2.80% | +3.96% / +2.48% | -0.45% / -7.87% | +5.38% / +13.04% |
| Trial 2 vs. G1 | +2.58% / +3.00% | +9.25% / +3.63% | -4.13% / -2.19% | -1.04% / +8.66% |
| Trial 3 vs. G1 | +3.70% / +3.90% | -1.72% / -1.49% | +4.59% / -1.32% | -0.75% / -3.13% |

Dream generated three different CUDA layouts for short prompts. Device counters recorded the short path in all 12 mixed candidate waves. Trial 3 reduced median mixed TTFT in both orders, but mixed throughput fell in the second order. With two simultaneous requests its p95 time to first token regressed in both. G1 stayed in the local journal. The private experiment ended without changing a live server.

[Paired results](lab/portable_gpu/results/rtx-a6000-mixed-pair-20261219.json) · [Generation checks](docs/GENERATIONS.md)

### Native dispatch on RTX A6000

**In the preceding study on the Intel host, the original worker stayed active in its separate journal.** Qwen3.5-35B-A3B-Q4_K_M answered all 636 requests correctly. In the first order at concurrency two, G1 increased p95 time to first token by 0.45% and p95 end-to-end latency by 2.26%. Either regression vetoes the proposal. Dream stopped before any successor or native-first dispatch comparison.

The two numbers show A/B/AA and B/A/AA against the better control in each order. Negative time changes are faster.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +7.95% / +8.38% | -4.78% / -5.74% | +16.36% / +13.29% | -19.30% / -5.50% |

[Paired results](lab/portable_gpu/results/rtx-a6000-mixed-queue-20261219.json) · The earlier qualified G1 below belongs to its own device history.

### Mixed prompts on RTX A6000

**G1 remains the last qualified worker.** With Qwen3.5-35B-A3B-Q4_K_M, Dream generated three CUDA variants for short prompts. Device counters confirmed that the compiled code ran in every mixed candidate wave. All 2,544 HTTP answers passed the task checks. Each proposed successor lost throughput on mixed tasks in at least one order, so the watcher kept G1.

Each cell shows A/B/AA followed by B/A/AA. B is compared with the stronger control for that metric. A negative time change is faster.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +7.62% / +7.88% | -7.03% / -6.53% | +18.60% / +11.78% | -23.65% / -6.50% |
| Trial 1 vs. G1 | +4.68% / +4.66% | -7.27% / -8.90% | -7.96% / -2.81% | +14.08% / +3.29% |
| Trial 2 vs. G1 | +5.31% / +5.26% | -14.93% / -16.45% | -9.40% / -5.62% | +23.53% / +2.95% |
| Trial 3 vs. G1 | +4.58% / +4.56% | -19.92% / -16.68% | -5.80% / +1.18% | +9.52% / +1.51% |

[Measurements for this study](lab/portable_gpu/results/rtx-a6000-mixed-cuda-20261219.json) · [How Dream checks short prompts](docs/GENERATIONS.md#generating-and-checking-the-short-prompt-path) · [Study notes](docs/LAB.md)

At the time of this earlier study, the small-queue admission change had CPU coverage only. The worker admission study above also screened it directly on the GPU. The following tables describe earlier, separate studies.

### RTX A6000 with Qwen3.5-35B-A3B-Q4_K_M

The RTX A6000 started with an empty local history. An earlier A40 result suggested a first candidate. The original worker ran twice as A and AA. Each comparison uses the stronger control separately for throughput and time to first token (TTFT).

| Candidate vs. local control | Run order | Output tokens/s, control → B | Change | Median TTFT, control → B | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| G1 vs. original | A, B, AA | 373.08 → 403.15 | +8.06% | 223.37 → 204.21 ms | -8.58% |
| G1 vs. original | B, A, AA | 371.79 → 404.03 | +8.67% | 226.70 → 198.36 ms | -12.50% |
| G2 trial vs. G1 | A, B, AA | 405.65 → 423.36 | +4.36% | 196.05 → 169.25 ms | -13.67% |
| G2 trial vs. G1 | B, A, AA | 403.13 → 424.05 | +5.19% | 202.74 → 167.37 ms | -17.45% |

All 1,272 answers passed the task checks. G1 remains the last qualified worker. The second trial received a veto. With eight concurrent requests the median wait increased by 3.05% and 1.60%. Mixed tasks took 13.14% and 7.64% longer to produce the first token. The first order also had a 6.56% higher aggregate p95. These runs used the earlier FIFO recorder. The mixed-prompt study above uses the later recorder.

[RTX A6000 measurements](lab/portable_gpu/results/rtx-a6000-35b-20261219.json) · [Experiment log](docs/LAB.md) · [Qualification rules](docs/GENERATIONS.md#how-a-trial-is-decided)

### One measured example on an NVIDIA A40

In the December 19 study, each order compared the first qualified generation (B) with the original worker (A) and a repeat of the original (AA). Each metric uses the stronger of its two controls.

| Run order | Output tokens/s, control → B | Change | Median time to first token, control → B |
| --- | ---: | ---: | ---: |
| A, B, AA | 325.72 → 353.20 | +8.43% | 249.20 → 229.66 ms |
| B, A, AA | 326.49 → 352.16 | +7.86% | 250.54 → 230.78 ms |

All 636 answers across the six workers passed the task checks, including 108 mixed-task answers. The next candidate stopped after 17 preliminary probes. **One generation qualified.** At the time of this A40 study, the updated FIFO clock and adaptive layout search had CPU and build checks only. These results apply to the tested Q4_K_M build and workload.

[Aggregate measurements](lab/portable_gpu/results/a40-35b-columns-20261219.json) · [Study notes](docs/LAB.md#2026-12-19--a40-one-requalified-35b-generation-and-one-stopped-search) · [Build requirements](docs/CUDA_DREAM.md#reproduce-the-experiment) · [Run, resume and roll back](docs/GENERATIONS.md)

From a source checkout with the Python dependencies installed, inspect the available options without starting a GPU trial.

```bash
python -m lab.portable_gpu.cuda_dream --help
```

## Where the speed comes from

Continuous batching lets new requests join a running batch. A shared prefix cache can skip repeated work. Speculative decoding proposes several tokens for the main model to check together. Hardware paths include AVX-512 and AMX on CPU, and tuned 4-bit matrix multiplication, cuBLAS and CUDA graphs on NVIDIA. [Engine and Pilot](docs/AGENT.md)

## Can I trust the numbers?

Compare the same prompts, model formats, hardware and client counts. Check first-token times, pauses and answer quality alongside throughput. [`ironmule compare`](docs/COMPARE.md) launches the selected servers for a live comparison. Add `--stress` for mixed lengths and graded tasks. `ironmule compare-watch` repeats comparisons within a time limit.

The `faster_on_all_metrics` verdict requires paired runs, at least 3% more throughput, a higher request rate, lower latency and pauses, and retention of correct answers. Archive comparisons cannot establish this verdict.

[HTTP harness](lab/cmp/bench.py) · [Answer quality](lab/answer_quality/README.md) · [Evidence](evidence/) · [Test guide](tests/README.md)

Run the claims tests to check published MLX figures against available evidence.

```bash
python -m pip install -e '.[dev,figures]'
python -m pytest tests/claims
```

## What is in this repository

- [Runtime and Pilot](ironmule/) · [Server and chat](ironmule_product/) · [Native code](native/) · [Build tools](tools/)
- [Experiments](lab/) · [Agent training](training/README.md) · [Tests](tests/) · [Evidence](evidence/)

## Learn more

- [Documentation](docs/README.md) · [HTTP API](docs/HTTP.md) · [Agent guide](docs/AGENT.md) · [Limits](docs/LIMITS.md)
- [Benchmarks](docs/BENCHMARKS.md) · [Lab notes](docs/LAB.md) · [Backlog](docs/BACKLOG.md) · [Research lab](https://github.com/Tobayko/IronMule-Research)
- [Contributing](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Security policy](SECURITY.md) · [Apache 2.0 license](LICENSE.md) · [Website](https://ironmule.prometo.app/)
