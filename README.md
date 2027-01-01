<a id="ironmule"></a>
<h1 align="center">
  <img src="docs/assets/ironmule-banner.webp" width="100%" alt="IronMule">
</h1>

<p align="center">
  <strong>Run LLMs locally on your CPU or GPU.</strong><br>
  Chat in your browser or connect an OpenAI-compatible app.<br>
  IronMule can learn when to batch requests without changing your model’s weights.
</p>

<p align="center">
  <a href="docs/releases/v0.2.0.md"><strong>Get 0.2.0</strong></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#ironmule-vs-vllm">vLLM</a> ·
  <a href="#how-ironmule-learns">Learning</a> ·
  <a href="docs/HTTP.md">API</a> ·
  <a href="docs/README.md">Docs</a>
</p>

**New in 0.2.0** — Build the [GGUF backend](docs/HTTP.md#from-the-installed-command) directly from the installed Linux command. See startup progress in your terminal, follow requests in the [live monitor](docs/HTTP.md#live-dashboard) and let the [optional scheduler](docs/LIVE_LEARNING.md#start-it) learn across restarts.

**On main** — The command-line Autopilot now pauses idle training when requests arrive or a full pass yields no new comparisons. The [latest CPU and CUDA experiments](docs/HYBRID_STUDY.md) stay off the serving path.

## How much faster?

**G1 lab result · Qwen3.5-35B-A3B Q4_K_M · one RTX A6000 · 18 mixed requests**

In the [last qualifying lab test](lab/portable_gpu/results/rtx-a6000-before-35b-20261222.json) on 22 December 2026, the first optimized configuration (G1) delivered **14.1–22.2% more tokens per second** than the original IronMule server. Median time to first token fell by **17.8–24.6%**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mixed-throughput-dark.svg">
    <img src="docs/assets/mixed-throughput.svg" width="380" alt="Output tokens per second rose from 89.62 to 102.27 with the original first, and from 86.34 to 105.50 with G1 first.">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mixed-ttft-dark.svg">
    <img src="docs/assets/mixed-ttft.svg" width="380" alt="Median time to first token fell from 230.88 to 189.78 ms with the original first, and from 241.09 to 181.82 ms with G1 first.">
  </picture>
</p>

We ran the original twice in each order. The charts use the higher total throughput and the shorter wait from those **two IronMule controls**. All 636 answers in the G1 test passed, including the separate copy tasks.

**No second generation (G2) has qualified.** On another A6000, G1 [missed the latency target](docs/MEASUREMENT_HISTORY.md#26-december-2026--two-client-latency-stopped-the-new-35b-trial) with two clients.

<a id="single-gpu-inference-against-vllm"></a>

### IronMule vs. vLLM

No matching vLLM run is available for the 35B setup above. In the [latest Qwen3-32B tests on an A40](docs/MEASUREMENT_HISTORY.md#why-the-a40-comparison-was-rejected), IronMule changed its matrix configuration after restart. Both comparisons were rejected.

[Compare on your hardware](docs/COMPARE.md) · [Earlier vLLM comparisons](docs/MEASUREMENT_HISTORY.md#earlier-vllm-comparisons) · [Measurement history](docs/MEASUREMENT_HISTORY.md)

## Quick start

On **Apple Silicon or Linux**, run the [installer](install.sh) to install or update from `main`. For a specific version, use the [release package](docs/releases/v0.2.0.md#install-or-upgrade).

```bash
curl -fsSL https://raw.githubusercontent.com/Tobayko/IronMule/main/install.sh | sh
ironmule --version
ironmule start
```

On first use, confirm the model download. When you see **Chat ready**, open [Chat](http://127.0.0.1:8080/) or [Live monitor](http://127.0.0.1:8080/live) on the same computer. The monitor shows the queue, first-token times and scheduling decisions.

If port 8080 is busy, use `ironmule start --port 0` and follow the printed link. [Connection help](docs/HTTP.md#live-dashboard)

<details>
<summary>See the live monitor during a local CPU check</summary>

After 37 short requests on a Linux CPU, the scheduler had recorded 18 transitions. Dream was waiting for more evidence and the reference policy was still serving. This example used Qwen3.5-0.8B Q4_K_M.

The monitor separates queue time, time to the first token after dispatch and time spent finishing the answer. It counts overlapping requests once when calculating active throughput.

<img src="docs/assets/live-monitor.png" width="100%" alt="Local inference monitor showing recent requests, response times, the scheduling learner and the active controller.">
</details>

<a id="serve-a-gguf-on-linux-cpu"></a>

**Already have a GGUF on Linux?** [Build the GGML backend](docs/HTTP.md#build-the-ggml-backend-on-linux), then run `ironmule start --ggml-dir ./ggml-cpu --gguf /path/to/chat.gguf`.

<a id="connect-an-app"></a>

**Connecting an app?** Use `http://127.0.0.1:8080/v1` and the model ID from [`/v1/models`](http://127.0.0.1:8080/v1/models). [API example](docs/HTTP.md#verifying-it-yourself)

## How IronMule learns

The scheduler can test how many prompts to process together and track how long each user waits. A single GGUF worker starts with its scheduling agent off.

| Goal | How to start |
| --- | --- |
| Tune scheduling | Add [`--agent on`](docs/AGENT.md) to test batch sizes on your machine. |
| Choose CPU or GPU | Use [`--placement auto`](training/hardware-placement.md) with a GGUF on Linux. |
| Learn from live traffic | [Build the learning libraries](docs/LIVE_LEARNING.md#install-the-learning-libraries-on-linux) and add [`--learning active`](docs/LIVE_LEARNING.md#start-it) on one worker with at least two slots. Leave `--agent on` and `--placement auto` off. |

### CUDA Dream

[Dream](docs/CUDA_DREAM.md) is a separate Linux GPU experiment. It identifies bottlenecks, generates CUDA variants and tests them in isolation. An independent Watcher checks answers, throughput and latency against the last qualified version. If a trial fails, the previous version stays in place. Each machine needs its own test.

The [latest CUDA experiment](docs/HYBRID_STUDY.md#fewer-expert-tiles) combines work for the same expert. The code compiled for SM86 and passed CPU checks on how it groups work and reads inputs. GPU correctness and speed still need measurement.

[Local memory](docs/EXPERIENCE.md) · [Qualification and rollback](docs/GENERATIONS.md) · [Performance model](docs/PERFORMANCE_MODEL.md) · [Kernel profiling](docs/KERNEL_PROFILE.md)

---

[Benchmarks](docs/BENCHMARKS.md) · [Limits](docs/LIMITS.md) · [Tests](tests/README.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache 2.0](LICENSE.md)
