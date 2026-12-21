<div align="center">

  <a id="ironmule"></a>
  <h1>IronMule · Local LLM inference</h1>

  <p><strong>Run a language model on your own hardware. Chat in a browser or connect an app through an OpenAI-compatible API.</strong></p>

  <p>IronMule can learn how to group and schedule requests on your CPU or GPU.<br>
  It tunes how the model runs and leaves the model weights unchanged.</p>

  <p><a href="#quick-start">Start a local chat</a> · <a href="#what-changes-when-the-server-learns">Turn on learning</a> · <a href="#how-much-faster">See the benchmarks</a></p>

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

For example, a single chat may benefit from an immediate reply. When several clients arrive together, the scheduler can group their requests to use the hardware more efficiently. The [live dashboard](http://127.0.0.1:8080/live) shows the queue, first-token times and the controller's decisions.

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
