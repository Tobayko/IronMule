# Compare IronMule with llama.cpp and vLLM

`ironmule compare` launches the normal IronMule GGUF server with `--agent on`, stock `llama-server`, and `vllm serve` one at a time on the same machine. It sends chat requests to the production `/v1/chat/completions` routes. For a two-engine comparison, pass `--engines ironmule,llama_cpp` and omit `--vllm`, or select `ironmule,vllm` and omit `--llama-server`. The report names the engines in scope. Existing model and tokenizer files are required. Choose competitors that support the GGUF model on this device.

```bash
ironmule compare \
  --gguf /models/Qwen3-0.6B-Q4_K_M.gguf \
  --tokenizer /models/tokenizers/qwen3-06b \
  --llama-server /opt/stock/bin/llama-server \
  --vllm /opt/vllm/bin/vllm \
  --agent-dir ./comparison-state \
  --log-dir ./comparison-logs \
  --concurrency 1,8,32 --repeats 3 --seed 7301 \
  --budget-seconds 2700 --output ./comparison.json
```

Prepare IronMule's GGUF backend first and export the bindings and library locations printed by its build. Supply a separately built stock llama.cpp binary and a vLLM installation that supports this GGUF and its HF architecture configuration. Use a writable state directory dedicated to the experiment to retain the agent's observations across starts. Exact model and tokenizer pins for the small and 32B Qwen3 examples are documented in the [portable GPU workflow](../lab/portable_gpu/README.md).

## What gets measured

The launcher hashes the GGUF and the local tokenizer files, records the serving commands and versions, and binds the processes to the same device. A preflight verifies the warmup conversation. The exact timed conversations are rendered and tokenized for verification only after their measurements, so their first request cannot benefit from a tokenizer cache primed by the verifier. The runner checks the ordered token-ID digests across the engines and verifies the prompt length reported by each real generation request. An incompatible backend, a missing runtime or a template mismatch leaves an explicit incomplete result.

After one untimed warmup, each load receives identical seeded short writing tasks and document summaries at temperature zero, with a fixed answer-token limit and thinking disabled. Each engine gets the same request count at that load. The timer includes request submission, queueing and streaming to the last response. Output tokens/s use the server's completion-token counts, requests/s use completed responses, and time to first token starts at the individual HTTP request and ends at its first visible text. Startup time is recorded separately. Three repetitions rotate which engine runs first, second and third. The two-engine protocol alternates the order. Use the saved seed and identical files to replay the traffic.

A separate holdout contains 18 short-answer problems for each load and repetition, covering arithmetic, extraction from records, and factual recall. The seeded arithmetic and record values vary between cells; the six factual questions remain fixed. The runner grades entire answers. It records per-question scores, throughput, requests/s and median/p95 time to first token. A controlled result applies to this workload and these specific binaries, quantization, device and concurrency levels.

### Harder workloads

Add `--stress` to the comparison command above. It also works after the `--` separator of `compare-watch`. Keep the same seed across builds. The stress report uses protocol `chat-gguf-stress-v1` so a standard report with only 18 answers cannot qualify as a stress run.

The timed workload alternates short questions and 64-station surveys. Each pair of surveys shares the same records and asks about different stations. This exercises prefix reuse while short requests compete with longer prompts. Use at least four timed requests per load to include both questions. The default is eight or the concurrency level, whichever is larger. The model's context must fit the rendered document plus its output limit. The benchmark keeps an overlong request or queue rejection visible as a failed measurement.

Each load and repeat keeps the 18 standard checks and adds six of each of the following.

* Compute inventory after receiving several crates and shipping a different quantity.
* Find a parcel's bin, then retrieve the matching code from a separately shuffled list.
* Select the latest approved value for a ticket while ignoring an obsolete approval and a newer draft.

The last two families ask pairs of questions about the same document. Their correct answers differ. As in the standard comparison, every reference-correct answer must be retained, and the reference must get at least one answer right in **each** category. The same timing criteria apply. Check both the per-question results and `verdict.by_opponent` before drawing conclusions. A relative win can still have low absolute accuracy.

### Streaming after the first visible text

For each timed request, the client timestamps the first and last streamed content events containing non-whitespace text. It divides that interval in milliseconds by the server's reported completion-token count minus one. This estimates time per output token (TPOT) during visible streaming. Finish metadata, usage-only events, trailing whitespace-only events and `[DONE]` do not extend the interval. The whole-batch timer for throughput still includes the final protocol events.

The estimate describes delivery at the client. A server may buffer several tokens in one event or count non-visible tokens in usage. The client cannot recover individual GPU decode times from the stream. Single-token responses, answers with only one visible event, nonpositive intervals and streams with separate reasoning content have no usable interval. The report marks these requests with `null` and counts them in `tpot_censored_requests`. Each timed run stores `visible_span_ms` and `tpot_ms` in request order. The median and nearest-rank p95 (`tpot_median_ms`, `tpot_p95_ms`) give each measurable request one vote. Both are `null` if no request is measurable.

Averages can hide a stall after the first token. The report also stores `first_gap_ms` from the first to the second visible event, and `max_gap_ms` for the longest pause between visible events in each response. These intervals include time spent waiting through any whitespace-only events. They describe the HTTP stream and can include client scheduling and server buffering. Each request contributes one value to each nearest-rank p95. The CLI shows the median of paired p95 ratios as `first-gap-p95` and `max-gap-p95`. Smaller ratios mean shorter pauses.

## Reading the report

The output JSON is replaced atomically as each server starts, its identity is checked, and each workload or holdout completes. By default it lives in `benchmark-progress.json` in the IronMule product state directory; `IRONMULE_BENCH_PROGRESS` or `--output` can select another path. Use a different output filename to retain another run. A failing engine is recorded under `failures`; remaining engines and repetitions run within the budget. The report preserves every completed cell at timeout. An existing comparison writing the same file prevents a second writer.

A verdict of `qualifies` requires at least three repetitions and two loads. Against **each** competitor **in every paired cell**, IronMule must deliver at least 3% higher output tokens/s, at least the same requests/s, no higher p95 time to first visible token, and retain every correctly answered reference question. Timed generations must agree on per-request output-token count and stop reason, and the compared prompt-ID digests must match. A stock llama.cpp claim requires verified executable and shared-library provenance. Both engines must report execution on the chosen device. Each engine uses its own prefix-caching behavior; new performance prompts are generated for each cell, and normal common-prefix reuse may still occur. Each reference must answer at least one question correctly in each category. The reported threshold is an engineering acceptance criterion for the measured deployment. Larger experiments are needed to characterize run-to-run variability. A successful command can report `does_not_qualify` when a competitor wins or quality or latency regresses; inspect `verdict.status` before interpreting results.

For a quick compatibility check, `--concurrency 1 --requests 1 --repeats 1` still exercises all three servers and the factual workload. Its verdict stays `incomplete`. The benchmark never treats a missing competitor as a win.

### Finding the limiting load

The CLI prints a row for each opponent and client count. For 32 clients against vLLM, inspect `verdict.by_opponent.vllm.by_concurrency["32"]` in the saved JSON. Each ratio divides the IronMule value by its paired reference value from the same repetition. The CLI shows the median of those ratios. The JSON also includes the minimum and maximum. Higher is better for tokens/s and requests/s. Lower is better for the median and p95 first-token ratios. `lost_answers` counts previously correct reference answers that IronMule missed across the paired rounds. Use `verdict.comparisons` for their question IDs.

`faster_on_all_metrics` is stricter than `qualifies`. It requires qualification, a strictly higher request rate, and strictly lower median and p95 values for **both** first-token latency and TPOT in **every** paired round. In each pair the p95 first pause and p95 longest pause must also be strictly lower. The existing 3% throughput margin and answer retention still apply. The opponent flag requires this at every requested load. The overall flag also requires it against every selected opponent. These flags describe the measured traffic only. They make no claim about startup, energy, memory use or other machines. A false flag can indicate a tie, a loss or incomplete evidence. Each load's `strict_reasons` lists all failed conditions including ties on latency or request rate. The CLI prints those reasons even when the ordinary gate passes. The report checks throughput against elapsed time, token counts and request counts.

The paired `tpot_median_ratio` and `tpot_p95_ratio` require matching token counts and stop reasons and complete, consistent TPOT data for every timed request on both sides. Lower ratios are better. Censored requests, older reports without `protocol.tpot_definition`, or summaries that disagree with the recorded spans leave these comparisons unavailable and block the strict flag with `tpot_unverified`. The same coverage requirement applies to both pause ratios. Missing `protocol.gap_definition`, censored gaps or invalid summaries block the strict flag with `gaps_unverified`. The original `qualifies` criteria remain unchanged.

Interrupted comparisons retain completed pairs as diagnostics. Missing measurements, duplicate cells, unverified inputs and invalid rates cannot earn a win. New reports record `protocol.ttft_definition` as `first_non_whitespace_content`. The timer ignores leading whitespace in streamed content and a timed response containing only whitespace makes the comparison incomplete. Older reports used the first nonempty content chunk, which could contain only whitespace. They remain ineligible for `faster_on_all_metrics` when re-evaluated.

## External audit and autonomous serving

The lab uses all three production HTTP servers to evaluate IronMule. The external report is an audit artifact. The benchmark disables new admission-learning trials during timed traffic. It writes the competitors' measurements and its acceptance decision to the comparison report. The production controller learns from its own request metadata and verifies proposed schedules against its own incumbent. Normal serving requires only the IronMule runtime and the chosen model. The earlier RTX 4090 replay is archived as an experiment with a competitor-driven trigger. [Production controller](AGENT.md#learning-from-ironmules-own-serving-traffic)

## Unattended comparisons

On a dedicated host, start the watch once and pass your regular comparison options after
`--`. While it runs it checks for changed local files and hardware every minute. It runs
the first comparison immediately and repeats after a change or when the interval expires,
within the cumulative allowance. Each cycle uses a fresh seed. With an explicit seed,
successive cycles increment it.

```bash
ironmule compare-watch --total-seconds 7200 --interval-seconds 86400 -- \
  --gguf /models/Qwen3-0.6B-Q4_K_M.gguf --tokenizer /models/tokenizers/qwen3-06b \
  --llama-server /opt/stock/bin/llama-server --vllm /opt/vllm/bin/vllm \
  --budget-seconds 1800 --output ./comparison.json
```

The watch shares agent state across cycles. It stores the time used and each completed
or partial report in `comparison.json.watch/`. Restart with the same output path to
resume. An interrupted process reserves at most one complete cycle against the limit.
Idle time between checks is free of inference work. A cloud provider can still bill for
an allocated machine during that interval. For rented GPUs, run the one-shot comparison
inside the job and release the instance when it finishes.

### Verify a separately built llama-server

The benchmark recognizes the bundled upstream `4227c9b` CUDA reference by its executable and six library hashes. To use another upstream revision or a build for another GPU, keep its reference manifest alongside your build artifacts. Build from a clean upstream checkout into an external directory. Record the executable and every `libggml*`, `libllama*` and `libmtmd*` library the server loads. Use one `--library` per file. A statically linked build can omit that option.

```bash
python -m ironmule_product.compare_stock \
  --source /src/llama.cpp --executable /opt/llama/bin/llama-server \
  --library /opt/llama/lib/libggml.so --library /opt/llama/lib/libggml-base.so \
  --library /opt/llama/lib/libggml-cpu.so --library /opt/llama/lib/libllama.so \
  --output stock-reference.json
```

Pass `--stock-manifest stock-reference.json` to `ironmule compare`. At startup IronMule checks the revision reported by `llama-server --version`, the running executable, and its complete set of mapped llama.cpp libraries. Linux uses `/proc` and macOS uses `ps` and `lsof`. The arm's `identity` records the `built-in` or `caller-pinned` provenance, the commit, and all measured SHA-256 digests. A caller-pinned result relies on the builder's identification of the source used for the binary. A manifest declaring patches, an incomplete library set, or a mismatched revision leaves the stock comparison unverified.

### One-request startup check

From the repository, run `python -m lab.portable_gpu.compare_readiness` with the same model, tokenizer, server paths, context and maximum concurrency as the planned comparison. Set `--output readiness.json`, `--log-dir` and `--budget-seconds` separately. Each selected server receives one greedy streaming request capped at four output tokens. The report records startup, device placement, stock or agent identity, a completed response and any classified startup failure. Its `ready_engines` list identifies which servers completed the check. No speed verdict is produced.

A vLLM startup failure classified as a CUDA graph or compiler error triggers one additional startup with `--enforce-eager`. If that request succeeds, `vllm_mode` is `enforce_eager`. For a separate fallback comparison, pass `--vllm-enforce-eager` and select a new output file. Its rows remain available with an explicit nondefault configuration and cannot qualify a performance claim against default vLLM.

On startup failure the report records `startup_stage`, `startup_reason` and the child exit status when available. `qualification` lists the generated and stock GGUF gate attempts that the server reported, including allowlisted failure codes and numeric checks. For vLLM, `traceback_summary` contains recognized exception classes, known package components and source lines. Complete child logs stay in the comparison log directory.

When GGUF startup fails, the readiness report includes the qualification stage, a bounded error code, and any aggregate scores available for the attempted configuration. If a generated kernel fails its tuning or quality check, normal serving runs the full stock-kernel qualification once. Only a passing configuration can serve. A successful fallback appears in `/health` under `ggml.kernel_fallback`.

The GGUF gate first scores the stock reference on its likelihood corpus and runs the factual questions twice. If either factual run gets zero answers right in any category, the gate skips alternative settings and only the identical stock configuration can serve. In `/health`, `ggml.gate.diagnostic` records `skipped_uninformative_reference` and the observed counts for both runs.

On CUDA, IronMule checks whether the loaded GGML backend can load a KG1 kernel library. With an upstream backend that lacks the hook, it goes directly to stock-kernel qualification and records the reason in `/health` under `ggml.kernel_generation`. For a first run on a new GPU or model, `--startup-timeout 1200` gives each server up to 20 minutes within the overall `--budget-seconds` limit. Use the same `--agent-dir`, GGUF and device selection for readiness and measurement to reuse completed qualification checkpoints.

The NVIDIA comparison selects the first GPU visible through the caller’s CUDA mask and records its full UUID. vLLM 0.11.0 needs a numeric `CUDA_VISIBLE_DEVICES` value for its NVML lookup. Before its server starts, a fresh CUDA driver process checks that the proposed numeric selector exposes exactly the same UUID under the existing `CUDA_DEVICE_ORDER`. If CUDA and NVML enumerate the selected device differently, that arm reports a selection error.

## Comparing one IronMule server with the A100 archive

The November 2026 PK1 records cover Qwen3-32B on A100 SXM4 80 GB. To repeat only the IronMule side, use
the Q4_K_M GGUF and build described in the [lab notebook](LAB.md#2026-12-11-a100-ironmule-only).
For the December 12 experiment follow the [signed rotation build](../lab/pk1/rotate/README.md).
Use a new server state directory. Run these commands from the source checkout after the local server is ready.

```bash
url=http://127.0.0.1:8866
python -m lab.pk1.http_bench --url "$url" --model gguf/Qwen3-32B-Q4_K_M \
  --engine ironmule --repeats 3 --widths 1,8,32 --max-tokens 32 \
  --seed 20261119 --quality --label local > ironmule.jsonl
python -m lab.pk1.score_archive ironmule.jsonl --summary
python -m lab.pk1.stress_bench --url "$url" --cadence-seed 774012 > stress.jsonl
```

The scorer checks the workload schedule, prompt digests, lengths, generation limits, timings and factual scores.
For each archived pod and each load, the 10% check requires at least 1.10 times the reported median output rate,
a median p95 time to first content no higher than the archive and 18/18 in each wave. It compares rates before
rounding ratios. Positive wave gaps report milliseconds still to save. The p50 latency remains a separate measure.
The archived vLLM 0.11.0 AWQ rows have only aggregate token counts. Verify hardware, model files and tokenizer
separately. Each rate is the median of three complete waves per load. Compare the entire range across pods 17,
19, 20 and 21. Ratios use the last historical pod as a fixed reference. A faster median can still come with
slower first tokens, missed questions or a result inside the historical variation. The harder workload has no
archived opponent. These commands start no other engine and do not give the controller a promotion decision.

To audit the archived comparisons without a GPU, run
`python -m pytest -n0 lab/pk1/check_archive.py` from the checkout with the development dependencies installed.
It recomputes the rates in the README, checks the GPU and request counters,
and verifies the failed answer that disqualified the `bounded` and `short` profiles.
