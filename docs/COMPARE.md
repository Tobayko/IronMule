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

## Replaying the Ampere comparison

The external check covers IronMule and vLLM 0.11.0 on one GPU with
Qwen3-32B. The GGUF study supplies both servers with the same Q4_K_M
file. The deployment study gives IronMule that GGUF and vLLM its official
AWQ checkpoint. Different weight files and arithmetic limit the latter
comparison to those deployments. Previous measurements on other GPU
families stay separate.

- Use the pinned tokenizer, context 2,048, seed 2409712 and a 32-token
  cap on timed output. Check warmup before starting each arm. Verify
  rendered token IDs for every input, including the graded prompts.
- Test 1, 2, 4, 8, 16 and 32 concurrent clients. Each load has at least
  eight timed requests and 18 separately graded questions. Alternate
  engine order across three complete repetitions. That yields 240 timed
  requests and 324 graded answers per engine and study.
- Use total generated tokens divided by batch wall time. Report the
  median of three rates and their range. Compare the output counts and
  finish reasons for each pair before computing a speed ratio. Equal
  lengths do not prove token identity. The diagnostic records every lost
  and gained graded answer separately.
- For the GGUF protocol TTFT begins at the request and ends at the
  first visible text. The deployment protocol retains its earlier
  first-content definition. A per-load median of three p95 measurements
  differs from the p95 of all requests pooled. Keep the two protocols
  separate and include losses along with gains.
- The [audit](../lab/portable_gpu/paired_audit.py) recomputes rates,
  response counts, holdout keys, order, quality totals and paired
  summaries. It compares each input digest against a separately frozen
  tokenizer reference. With a local copy of the five pinned files it
  can also re-render all inputs. It cannot verify the original clock or
  regrade text that the servers did not retain.

```bash
python -m lab.portable_gpu.paired_audit "$GGUF_REPORT" --awq "$AWQ_REPORT"
python -m lab.portable_gpu.paired_audit "$GGUF_REPORT" --tokenizer "$QWEN_TOKENIZER"
```

The optional tokenization check uses `tokenizers` and `jinja2`. Both
commands run offline. The two-study command requires the same device
alias, implementation and prompt digests. Qualification of the 35B service
still requires its own accuracy checks, two controls and both orders.

## W4 startup memory

A W4 dispatch table can send many token widths to the same packed tensor.
Each matching weight matrix may keep a separate copy. The dense GGUF
[planner](../ironmule/w4_memory.py) counts all matching tensors once per
shape. It rounds free memory down to whole GiB and reserves the model,
the larger tuning KV format, workspace and headroom. It tries a smaller
physical batch before dropping shapes. It keeps the most weight bytes
that fit, with the original calibrated rows for each retained shape. This
criterion estimates coverage. Only the serving test can establish speed.

The [startup check](../ironmule_product/w4_startup.py) applies to managed
packed W4 loads on one CUDA device. An externally supplied table requires
`IRONMULE_W4_MEMORY=auto` to opt in. This path excludes the separate MQ1,
KG5 and MoE experiments. It checks every retained winner across three
rounds, binds the calibration to the device, compiler, model, library and
source, and verifies the selected table again in the worker. A stock retry
disables automatic W4 attachment and packing. The product still requires a
successful local quality check. An inability to qualify either path stops
the server.

The `ggml.w4_memory` entry in the local health report separates the
proposal from the selected mode and the bytes observed after startup.
A missing allocation reading means unknown. A zero is an observed count.
The timer covers the HTTP requests after warmup. A loaded table, its
permitted token widths and its memory use do not prove which kernel
processed an individual token.

```sh
python -m lab.portable_gpu.paired_memory "$CALIBRATION" "$GGUF_REPORT"
python -m lab.portable_gpu.paired_memory "$CALIBRATION" "$GGUF_REPORT" --awq "$AWQ_REPORT"
```

The extra audit verifies the calibration widths, the error limit, the
table and each server's actual binding. It rejects missing rounds,
substituted tables, unexplained changes of mode or observed copies above
the plan. It never grants production or generation approval. For a new
comparison, `--stop-on-failure` on the same-file runner preserves the
partial record and stops at the first technical failure.

## Reusing local GGML checks

IronMule caches two decisions in the local state directory. The quality
check chooses a passing set of engine settings. The width check measures
how many sequences fit and how much throughput they deliver. A completed
quality stage can also survive an interrupted startup. The next launch
rechecks the evidence for that stage before using it.

An upgrade from the older unsigned format requires fresh measurements.
Allow time for a cold start. IronMule keeps the old records. For an older
readable directory owned by the current account, it creates a private
subdirectory if the parent is safe. It never uses a shared writable
directory as evidence. A failed measurement cannot produce a new passing
decision.

A [local authenticator](../ironmule/ggml_cache.py) binds records to their
role, path and decision code. The key stays with the local account in
a separate private directory. The checks include the model, backend,
hardware, CPU affinity and execution options. The quality check also
binds the tokenizer assets. A change to the set of feasible widths
requires a new width check. A missing key, stale context, edited result
or interrupted write cannot authorize a different configuration.
IronMule rechecks the context before and after each trial. A new local
API key leaves the compute settings intact. A change to CPU threads
invalidates them. Recovery from a damaged signing key needs a fresh
successful measurement.

Keep the entire state directory private, including its hidden files.
Export only the documented redacted evidence. An attacker who controls
the local account and its key can also change the program. These checks
cannot authenticate a machine compromised in that way.

The [restart tests](../tests/engine/test_ggml_cache.py) simulate changes
to a device, model, tokenizer, runtime, stage output and local key. The
A40 comparison on 30 December used the earlier cache format. Its timings
do not establish the cost of the new checks.

## Keeping a W4 comparison stable across launches

Normal automatic serving can reconsider the W4 table as free memory
changes. For a comparison that already supplies a locally calibrated
W4 library, dispatch table and packed execution, set
`IRONMULE_W4_MEMORY=repeatable` on the comparison process. This
explicit mode rounds total device bytes down to a whole GiB and then
subtracts two GiB. That leaves an extra bucket beyond the one crossed
in the [rejected A40 study](MEASUREMENT_HISTORY.md#why-the-a40-comparison-was-rejected).
The normal KV, scratch and allocator reserves still apply.

The planner refuses an insufficient memory reading, an unusable table
or an unqualified generated path. It cannot fall back to another engine
inside this mode. The normal server still has its stock recovery path.
After warmup both comparison programs check the machine, code, table,
resident bytes and selected width before timing a restarted engine.
Health reports the observed free bucket separately from the fixed
ceiling. Extra free bytes confer no authority to load more shapes.

The engine continues to measure which token counts benefit from each
kernel on startup. The observed masks belong to the autonomous policy.
They can differ even with one fixed table. A mask alone cannot prove
that a particular request executed a particular GPU instruction.
The independent replay with `--require-repeatable` on
`python -m lab.portable_gpu.paired_memory` requires all of the new
capacity evidence. It separately reconstructs the dispatch and requires
the byte counter to match the prediction on every launch.

When the two comparisons must have independent histories, use fresh
sibling directories for `--agent-dir` under one private session directory
(mode `0700`). Setting `IRONMULE_W4_SHARED_CHECKS=1` together with
`IRONMULE_W4_MEMORY=repeatable` lets the second process reuse the
installed plan, local authentication key and signed startup checks in
the sibling `.w4-qualification`. The usual device, model, code, settings
and signature checks still apply. The session, both roots and the cache
must belong to the same user. Do not copy the cache to another path.
The agent, admission experience, traffic and grades stay separate. This
option is off by default.

## Reading the trade-offs without changing the worker

The [trade-off reader](../lab/portable_gpu/paired_tradeoffs.py) requires a
complete fixed-capacity comparison. On a CPU, pass the recorded W4
calibration, the shared-file run and, if available, the separate AWQ run.

```bash
python -m lab.portable_gpu.paired_tradeoffs "$CALIBRATION" "$GGUF_REPORT"
python -m lab.portable_gpu.paired_tradeoffs "$CALIBRATION" "$GGUF_REPORT" --awq "$AWQ_REPORT" --hourly-usd 1
```

The example tariff of one US dollar per hour is an input you can change.
At each load, the reader multiplies that price by total timed batch
seconds and divides by 3,600 and by the actual number of output tokens
in millions. This projects cost for continuous warm traffic. It excludes
downloads, calibration, startup, grading, shutdown and idle time. It
does not estimate an invoice. Separate grading prompts cannot identify
how many timed requests satisfy an accuracy and latency contract together.
Useful throughput and energy efficiency remain unknown.

Within each panel, every same-load pair must match output lengths and stop
reasons in all three rounds before the reader compares rates or waits.
For the shared file, it independently checks the original decision for
each round and load. It keeps these results separate from the stronger
`faster_on_all_metrics` test and from G2.

At each load the reader also asks whether either engine dominates the
other on all the recorded dimensions. It checks each pair's output rate,
request rate, median and p95 first-text delay and every graded answer by
identity. For the shared GGUF it includes median and p95 time per output
token and p95 first and longest streaming gaps. Censored streams leave
that frontier unknown. One engine dominates only if it never loses a
comparison and wins at least one. Both may stay on the Pareto frontier
when the best choice depends on what the user values. This descriptive
frontier grants no permission to serve.
