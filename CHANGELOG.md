# Changelog

All notable public changes to IronMule are documented here. Measurements and research conclusions are preserved as recorded in [`research/LEDGER.md`](https://github.com/Tobayko/IronMule-Research/blob/main/research/LEDGER.md); this changelog does not reinterpret them.

## [0.2.0] — 2027-01-01

[Upgrade instructions and compatibility notes](docs/releases/v0.2.0.md)

- Build and verify a GGML backend or the optional learning libraries on Linux from an installed wheel.
  The command line now reports its version, first-start checks and the exact local monitor address.
- Follow foreground response times, active group limits and learning decisions in the live monitor.
  Local GGUF chat accepts `--learning active` with a single eligible worker.
- Dream waits for new observations after repeated unsupported or uncertain simulations. A rollout
  must fit its remaining allowance and hourly limits even at maximum depth.
- Keep scheduling experience separate from serving approval. Detect stale writes, protect pauses and
  recheck worker identity on restart. The worker restores its safe context after a failed width change
  or stops if restoration fails.
- Check the complete generated token sequence in replay and require actual dispatch changes before
  crediting a candidate. The earlier G1 lab measurements remain specific to that experiment.

### Other changes since 0.1.0

- **The IronMule agent (opt-in, experimental): `ironmule serve --agent on`.** The project's new main goal. The agent
  decides each group's order and width in microseconds and learns what this machine's groups cost from every
  request it serves. While the server is idle, it trains a new schedule by reinforcement learning in a separate
  low-priority process. The new schedule serves only after replays of recorded traffic through the real model show
  it beating the current one with identical answers. Withdrawal is persistent, and a real request always
  interrupts idle work. Not with `--learning` or `--dispatch-policy`; one worker; not the dense plan yet. No speed-up
  is claimed until its hardware run (BACKLOG AG1).

- **A request too long to run fails alone, not with its group.** When a request's prompt plus `max_tokens`
  exceeded the 8,192-token context limit, or the dense plan's 2,048-token slot, every request grouped with it
  failed too. The parent then retired the worker as broken and reloaded the model. On `--engine tuned` and
  `--engine dense` a lone request runs as a group as well, so one long prompt was enough, and four within ten
  minutes exhausted the worker's restarts and stopped the server from serving. The worker now rejects that
  request alone before generating anything, with the single path's `400`, and the others in its group are
  answered as before. Worker protocol version 2.

- **Streamed tokens leave as soon as they are read.** The worker used to hold each token until the next one
  arrived, so the last could carry the final text. That delayed every request's first token by one decode step,
  and by a whole chain of steps where the engine reads several at once. Each token is now sent as it is read, and
  only the one that ends the answer waits for the final text. A request served in a group is now complete with
  its own last token, instead of when the group's longest request ends, so a short request no longer waits for
  a long neighbour. Answers are unchanged; the effect is measured in BACKLOG H9.

- **Opt-in dense numeric plan (KB1), experimental.** `ironmule serve --engine dense` stacks up to eight
  requests into one decode step with IronMule's own batch-invariant kernels. It runs on unquantized Qwen 3 bf16 on
  CUDA below compute capability 8 (a Tesla T4) and is refused elsewhere. A load probe must find every stacked
  width bit-identical to one row. It changes answers against `--engine tuned`, as a numeric plan does, and passed
  the numeric plans' quality gate on the decode path. A request arriving while a group runs takes a slot a
  finished request freed. On two T4s with Qwen3 1.7B bf16 it cost 48.3 % less than the default on mixed traffic
  (95 % 45.0-51.4 %), with no traffic state worse, and it is recommended there as an opt-in numeric plan (BACKLOG
  H10; about half of its answers differ from `--engine tuned`). That measurement covers prompt plus answer up to
  2,048 tokens, which stays the slot size. Slots of up to 8,192 tokens (the context limit), sized to the card,
  and the chunked prefill longer prompts need (plan version 3, as mlx-lm prefills) are built and wait for BACKLOG
  H11's measurement; prompts up to 2,048 tokens are prefilled exactly as before.

- **A stream cancelled inside a chained readback or a speculative draft ends at its cancel.** Before, it could
  receive up to three more tokens; answers of the other requests are unchanged.

- **A qualified schedule on the measured setup (RL6, LD1-V).** `ironmule serve --gpus all --engine tuned` on two
  Tesla T4s with `mlx-community/Qwen3-1.7B-bf16` at revision `9cd66928` now starts groups of at most two, and the
  queued request with the smallest output limit first. With quiet, bursty and spike traffic weighted equally this
  cost 18.4 % less than the previous default (95 % 14.9-22.2 %), and all 1,920 requests were answered identically.
  It serves only on an exact match of engine, model, revision, GPU name and GPU count, and only when no serving
  policy is stored; `--schedule reference` keeps the previous default, and `/health` shows which serves. The
  learned dispatch's evidence now also names the engine it was measured on (`tuned`).

- **Opt-in learned dispatch (LD1).** `ironmule serve --gpus all --dispatch-policy ... --dispatch-evidence ...`
  lets a policy trained by the RL agent choose each request's card, whether a group starts its shortest requests
  first, and (v2) the group width. Answers do not change. It activates only with evidence for this policy and
  this model, revision, GPU name and GPU count; otherwise the reference serves, and `/health` says why. It is off
  by default. The shipped RL4-S policy (two T4s, Qwen3 1.7B bf16) beat the best fixed arm by 9.0 % on spike
  traffic (95 % 6.9-11.1 %, 1,920 requests identical across arms). Mixed traffic is not validated yet.
  `POST /v1/ironmule/dispatch` with `{"action": "off"}` withdraws it without a restart, and the withdrawal
  outlasts a restart until new evidence qualifies the policy again.

- **On CUDA a request's answer no longer depends on what it is grouped with (X1).** A group shared one KV
  capacity, sized to its longest prompt and largest output limit, and on Kaggle's T4s the cache length moves
  decode logits (by up to 0.75 across 16 prompts, flipping a token in two of them within 32 tokens). A short
  request grouped with a long prompt could therefore get a different answer than alone. Each request now prefills
  and decodes at the capacity it would get alone; the group's capacity still bounds it, so memory does not grow.
  The engine keeps one decode body per capacity, and the opt-in paired path pairs only requests with equal
  capacities. One check on the MLX CPU build found the logits bit-identical; Metal is not re-measured (BACKLOG X1).

- **Autopilot no longer picks the `native` plan for an unquantized checkpoint.** On a CUDA card that emulates
  bfloat16 its numeric choice took `native` for any Qwen 3 or Gemma 3 checkpoint, but those kernels replace 4-bit
  weights only, so an unquantized one could then neither be tuned nor loaded. `native` now counts as a no-op where
  the model has no such weights, and the next plan is considered as before (BACKLOG U1).

- **`ironmule serve --gpus all` serves from every CUDA GPU (HW1).** One model worker per listed card, pinned with
  `CUDA_VISIBLE_DEVICES`, each with its own unchanged queue, scheduler and recovery (a lost worker returns on its own
  card); a request goes to the card with the fewest unfinished requests and stays there. `/health` lists the cards.
  Live learning and idle tuning still need one card. The default is unchanged (one worker). Tested with the
  protocol-faithful fake worker only; the gain on Kaggle's two T4s is not measured yet (BACKLOG HW1).

- **On CUDA the worker bounds MLX's cache of freed buffers to 1 GiB (MEM2).** On a 15 GiB T4 that cache grew to
  11 GiB beside about 3 GiB MLX does not count until the device filled and the worker was lost. The bound changes
  no output; its effect on worker losses and speed is not yet measured (the preregistered comparison was stopped
  before a result). `IRONMULE_CUDA_CACHE_LIMIT_MIB=0` restores MLX's default; Metal is unchanged.

- **A lost model worker no longer stops serving (STAB1).** Under sustained overload on a 15 GiB T4 the worker's
  CUDA memory reached the card's limit and a prefill or CUDA graph failed; the server then answered every request
  with `503` until restarted. It now replaces the worker: only after the old process is reaped, at most three times in
  ten minutes, and only with one reporting the same identity (model, revision, device, variant, sources, engine
  profile). Requests in flight get an explicit error and are never continued or repeated; each request's deadline
  ends only that request; a worker's own error is named. `/health` reports the worker, the group in flight and its
  last progress, and the state directory keeps a bounded `stability-log.jsonl`. On the T4 three overload replays ran
  to the end through two worker losses, each replaced in about 13 s. Not changed: the memory growth itself, and a
  queued request can still time out behind a long group (ledger STAB1, docs/HTTP.md).

- **RSI3-LIVE-P3: the preregistered comparison found no learned winner.** A contextual bandit joins RL and RL with
  dreaming as a third arm behind the same decision interface; `freeze`, `evaluate` and `activate` let an external
  harness compare and deploy arms, and `--no-replay` leaves qualification to it. The identity now binds every source
  file the server and its worker load, and a missing first-content time stays missing. On one Kaggle T4 with Gemma 3
  1B, `tools/rsi3_live_p3.py` rejected all four hypotheses in its only valid run (light load); the run at the
  registered load was invalid by its own calibration check and showed the learned arms a few percent worse. Nothing
  was activated; the reference serves (ledger RSI3-LIVE-P3).

- **Live learning yields to real requests and forecasts first content (RSI3-LIVE-P2).** A real
  request cancels a replay qualification window the moment it arrives; cancelled grouped streams
  stop at their next token boundary in the engine instead of decoding to their limit. Each such
  request's wait is recorded by window phase, and above 100 ms at the 95th percentile replay is
  suspended with the reason in the API and chat. First content is forecast as known waiting plus a
  per-member model and scored before every update; dreaming follows new information, paced over
  the hour, under the unchanged hourly caps. `tools/rsi3_live_smoke.py` now runs every acceptance phase itself,
  restart included. No speedup claimed (ledger RSI3-LIVE-P2).

- **The server can learn its own scheduling (opt-in).** `ironmule serve --learning active` (and
  `ironmule start --learning active`) learns group width and gather wait from its own traffic: a
  native cost model with uncertainty, a sequential Q-learner and dreaming through that model, with
  a twin learner without dreaming for comparison. A learned policy serves only after it passes the
  optimizer's protocol-2 qualification on replayed held-out traffic with identical outputs; it can be
  paused, resumed and rolled back from `/v1/ironmule/learning` or the chat page, which now shows what
  serves and why. `compare` replays reference, best fixed, a queue rule, RL and RL with dreaming.
  The worker now reports the device it actually computes on (OPS1). Default unchanged (`off`); no
  speedup claimed: on the first Mac smoke the candidate was rejected and no learned arm led
  (ledger RSI3-LIVE-P1, docs/LIVE_LEARNING.md).

- **IronMule learns which hardware test to run next.** `ironmule learn` and `ironmule autopilot`
  use a small Bayesian planner written in Rust (`native/experiment_planner`): every test updates its
  estimate of what each engine setting gains and costs, and it runs the test with the best expected
  gain per second. Stored tests are replayed to tune the planner (after *Dream-RSI*, arXiv
  2609.14858); replay never replaces a test, and the planner turns itself off where the fixed order
  does better. The paired confirmation against the reference is unchanged. On five unseen models on
  a T4: 3-6 tests instead of 11, 24 % less tuning time, as much confirmed speed-up on average (RSI1b).
- **`ironmule autopilot` and the online controller are part of the product.** The autopilot measures
  the machine, tunes once, then serves through a Rust online controller that keeps comparing serving
  profiles with A/A/B checks and falls back to the reference.
- **Machines without a GPU are supported, slowly.** `install.sh` installs the CPU build on Linux
  without an NVIDIA driver (`pip install "ironmule[cpu]"`), `ironmule doctor` checks the CPU there,
  and `ironmule start` picks Qwen3 0.6B and asks before unpacking the weights to float32 (CPU4).
- **Tuning no longer gives up on a cold start.** A slow first probe is repeated warm before tuning
  is declared too slow for the machine: three small models on a T4 had been refused (RSI1).

- **The research lab moved out of this repository.** Preregistrations, sealed studies, the
  Kaggle harnesses, the SSOT corpus and the rest of Project Friday now live in
  [IronMule-Research](https://github.com/Tobayko/IronMule-Research); this repository is the
  product only. `research/LEDGER.md` and the other research documents referenced throughout
  this project now point there.
- **Study-only code left the package.** `ironmule/q4_contracts.py`, `q4_methods.py`,
  `q4_optimizer.py`, `q4_foreign.py` and `q4_corpus.py`, along with `characterization.py` and
  `stacks.py`, are gone; nothing shipped imported them beyond their own removed research
  tooling. `ironmule/q3f_child_guard.py` is real product code (`ironmule/ab.py`'s paired A/B
  path uses it to block subprocess/fork/exec before a measurement child loads a model), so
  it was renamed rather than removed: it is now `ironmule.child_guard`.
- **Every number this project cites now ships as evidence.** `tools/export_evidence.py`
  reads the private raw measurement files and writes redacted, deterministic JSON summaries
  under the tracked `evidence/` directory — ratios, medians, confidence intervals, per-chunk
  perplexities and the exact model/framework versions each run pinned, with no prompts,
  generated text, token IDs or local paths. `ironmule/numeric_plans.py`, the figure
  renderer and the claims-vs-evidence tests read `evidence/` instead of the private paths.
- **Figures are checked on every push.** CI now installs matplotlib and runs
  `tools/make_figures.py --check` so a figure that stops matching its evidence fails the
  build instead of only being caught by the machine that measured it.
- **The README is a first read again.** It is under 150 lines: the header, what IronMule is,
  the live-race clip, the two headline speed claims stated separately and precisely, one
  results table, and quick start. Every other model family, the native-kernel and
  quality-gate detail, and server batching moved to `docs/BENCHMARKS.md`, unshortened.
- **`pyproject.toml`'s homepage is the website** (`https://ironmule.prometo.app/`), with the
  research repository linked alongside it.

- **Raw measurement data is private.** Result JSON, logs and tuning profiles under
  `research/raw/`, `experiments/` and `profiles/` are gitignored and were removed from the
  published history. Preregistrations, reports, the ledger and every harness stay public.
  Claim checks whose run file is absent skip instead of failing, and the figure check runs
  on the measuring machine instead of in CI.
- **The README opens with a 24-second clip** of six questions answered side by side on an
  M1 Max, IronMule's reference path against its tuned, grouped settings.

- **A clearer terminal.** `ironmule` on its own shows this machine (device, memory, Python,
  MLX, MLX-LM) and every command grouped by what you want to do; `ironmule doctor` prints a
  coloured checklist with a ready verdict and the next command; `ironmule benchmark` ends
  with a card whose gain is green only when the whole interval says faster. Pipes, CI and
  `NO_COLOR=1` keep the plain text, and the plain benchmark table no longer glues its last
  two columns together. Measurements and `--json` are unchanged.
- **Gemma 4's numeric plans are qualified on GPUs that emulate bfloat16.** The Gemma
  perplexity gates had run without BOS on any chunk after the first, and Gemma 4's
  tokenizer adds none, so its reference scored 22 212 and the gate was unusable. With BOS on
  every chunk (PORT2-K) `float32` and `float16` both sit inside the bound on Gemma 4 E2B,
  and `ironmule plans` now recommends `float16` for Gemma 4 E2B there (`+294%`, speed from
  PORT2 run 9b); Gemma 3's `float32` gate passes too. Gemma 4's reference perplexity (355.7)
  is still unexplained. Evidence: `research/LEDGER.md`, PORT2-K.
- **The hardware fingerprint no longer shells out to `sysctl`.** It reads the same values
  through `sysctlbyname`, byte-identical, so stored fingerprints and profiles stay valid.
  The commands IronMule still runs are listed in `docs/RUNTIME.md`.
- **Real-model CI on Apple Silicon.** A CI job runs the integration suite against the
  pinned Gemma 3 4B snapshot on GitHub's `macos-14` runner, which has Metal; it checks
  compatibility, not speed.

- **A burst of clients no longer waits on handshake retransmission.** `ironmule serve`
  listened with the stdlib backlog of 5 while admitting 64 handlers, so a burst overflowed
  the kernel's accept queue and the dropped handshakes returned only after SYN-ACK
  retransmission (1 s, 3 s, 7 s, ...). The backlog now matches the handler bound. This was
  the cause of the 429-saturation test failures earlier attributed to load. Evidence:
  `research/LEDGER.md`, TEST1.
- **Install with one line, chat with one command.** `install.sh` installs uv if needed and
  IronMule as an isolated tool (the CUDA build on Linux with an NVIDIA GPU); `ironmule
  start` sets up local settings, asks before downloading a model (Gemma 3 4B by default),
  serves it and opens a chat page that `ironmule serve` now shows at `/`. The page is one
  static file with no external resources; it only sets model output as text.
- **Chat replies stop at the end of their turn.** Gemma 3's config names only `<eos>` as end
  token while its chat template closes every turn with `<end_of_turn>`, so a served reply
  ran on to `max_tokens`. The worker now treats known end-of-turn markers in the vocabulary
  as end of sequence; tokens before the stop are unchanged.
- **`--compute-dtype native`: IronMule's own CUDA kernels for GPUs that emulate bfloat16.**
  On NVIDIA below compute capability 8 (Turing, Volta) the bf16 checkpoint stays and its
  4-bit matmuls run on a native kernel (decode) and one float16 tensor-core GEMM (prefill).
  Qwen 3 8B on a free Kaggle T4: `ironmule benchmark`'s workload at `0.2013` of stock wall
  time (`+397%`), decode `6.3 -> 32-40 tok/s`, time to first token for 512 tokens
  `27.2 s -> 0.76 s`; quality gate passed on every path it changes (worst `1.000510
  [0.998894; 1.002001]`, bound 1.005). Opt-in, refused on any other device, probe-gated at
  load, and `ironmule plans` now recommends it for Qwen 3 there. Evidence: `research/LEDGER.md`,
  PERF1.
- **Models load again with huggingface_hub 1.32.** It links snapshots into one hub-wide
  `blobs/` store; the model-identity check, the model inventory behind `ironmule models add`
  and the product's runtime identity allowed only `models--*/blobs`, so every model was
  refused or listed as unavailable. The hub-wide store is now allowed for HF repositories —
  nothing else; a link into a sibling repository or out of a local snapshot still fails.

- **Gemma 4 measured, and the largest exact gain in the set.** E2B `+11%`, E4B `+8%`,
  E4B-qat `+9%`, every arm token-identical to a stock greedy decode — earned with
  projection fusion refused, because Gemma 4's block body is not one IronMule has
  transcribed. Its numeric plans reach `+143%` and `+294%` but carry no quality verdict:
  the gate ran and its bfloat16 reference scores perplexity 22 212 where Gemma 3 4B scores
  100.5, so the ratio is not evidence. The Gemma 4 12B checkpoints cannot run on MLX at
  all — they declare `gemma4_unified`, which mlx-lm 0.31.3 does not implement.
- **The one-card ceiling is 14.20 GB resident**, not the 13.26 GB Mistral showed: Gemma 4
  26B-A4B loads and decodes at 14.20 GB, peak 14.30 GB of 15360 MiB.
- **Mistral Small 3.2 24B's `float32` plan is qualified**, `0.998019 [0.996057; 0.999910]`
  at 128-token chunks. The largest checkpoint that runs on one card now has a gate behind
  its `+82%`, not just a stopwatch.
- **`ironmule plans`**, and `doctor` names it. The old advice — `--compute-dtype float32`
  on every NVIDIA GPU below compute capability 8 — is gone; the answer is per architecture.
  `load_engine` refuses exactly one measured-ruinous combination and nothing else.

- **Six more model families on NVIDIA, measured.** Llama 3.1 8B, Qwen 3 8B and 14B,
  Qwen 3.5 9B, gpt-oss 20B and Mistral Small 3.2 24B on a free Kaggle T4, all 4-bit at a
  pinned revision, every exact arm token-identical to stock: `+7%` (Gemma 3 4B), `+3%`
  (Llama 3.1 8B, Qwen 3 14B, gpt-oss 20B), `+4%` (Qwen 3 8B), `+1%` (Mistral 24B). With the
  opt-in `float32` plan: `+91%`, `+87%`, `+94%`, `+255%`, `+82%` — and `−34%` on Llama 3.1,
  the one family where it costs. Measurements: `research/LEDGER.md` entry `PORT2`; every
  README cell is pinned to its raw run by `tests/test_documented_claims.py`.
- **`compute_dtype="float16"`**, a second opt-in numeric plan, selectable and never
  recommended. On the T4 it runs Qwen 3 8B at `+223%` and gpt-oss 20B at `+402%`, but it is
  a per-model plan and the quality gate is what says so: Qwen 3 8B passes at
  `0.997689 [0.996051; 0.999454]` and Qwen 3 14B at `1.001222 [0.999873; 1.002603]`, while
  Gemma 3 4B fails outright at `2.043792 [1.873506; 2.244196]`, perplexity 102.5 to 209.6.
- **Fixed: IronMule required `model.make_cache()`, which mlx-lm makes optional.** Qwen 3
  and Mistral 3 could not load at all. The runtime now goes through `make_prompt_cache`.
- **Fixed: projection fusion applied Gemma 3's block body to every architecture.** It
  raised on llama's missing `q_norm`, and would silently have computed GELU where llama and
  Qwen 3 want SwiGLU. Fusion is now pinned to the module it was transcribed from
  (`gemma3_text`, `llama`, `qwen3`, and `ministral3` for its MLP), anything else keeps its
  own projections, and fusing nothing raises instead of reporting a knob that did nothing.
- **Fixed: a fused body handed strided views where upstream hands fresh arrays.** Fused
  llama returned corrupted text, disagreed with itself between two calls in one process,
  and aborted the process under CUDA graph capture. Every split half is now copied out with
  `mx.contiguous`; re-measured, the copies cost nothing.
- **Throughput mode is refused on a model with recurrent cache layers.** On Qwen 3.5 9B,
  whose layers alternate a gated-delta `ArraysCache` with a `KVCache`, grouped execution
  disagreed with the sequential reference on two or three of six requests and was not
  deterministic across processes — with no knobs set at all. Interactive mode is unaffected.

- **Open source under Apache-2.0.** The fair-code licence and `COMMERCIAL.md` are gone;
  `LICENSE.md`, `pyproject.toml` and `CITATION.cff` carry Apache-2.0.
- **NVIDIA CUDA on Linux.** `pip install -e ".[cuda]"`. `doctor`, hardware fingerprint,
  readiness, `tune`, `revalidate`, `benchmark`, `serve` and `optimize run` work on MLX's
  CUDA backend; verified on a Kaggle Tesla T4 with Gemma 3 1B, 4B and 12B. The Apple path
  is unchanged. On GPUs below compute capability 8 IronMule sets
  `MLX_MAX_OPS_PER_BUFFER=400` unless the caller chose a value; `wired_fraction` is
  refused without Metal instead of crashing `tune`.
- **`compute_dtype="float32"`**, an opt-in numeric plan for GPUs that emulate bf16:
  `Runtime.load`, `AppleRuntime.load` and `--compute-dtype` on `tune`, `revalidate`,
  `benchmark` and `serve`. It changes output, so it is never chosen automatically, is kept
  apart in profiles and fingerprints, and `doctor` recommends it where it applies.
  Measurements: `research/LEDGER.md` entries `PORT1`.
- **Tests independent of the host.** The Q3 process inventory reads `ps` in the C locale,
  worker transport tests start children without `site`, and macOS-only process tests are
  skipped elsewhere.
- **A shorter README** for first-time users.
- **The README leads with the measured speed-ups**, as a speed-up factor and a percentage
  per model and device, above a new `cross-platform-speedup.svg` rendered from the PORT1
  runs. Every cell is pinned to its raw result by `tests/test_documented_claims.py`, so a
  number cannot drift away from the run it came from. The wordmark banner is gone; the
  badge is the only mark.
- **Every figure exists in both themes.** `tools/make_figures.py` renders a light and a
  dark variant of each figure and the README picks one with `prefers-color-scheme`, so a
  reader on GitHub's dark theme no longer gets a white panel. The dark palette keeps
  Okabe-Ito's hues and the same role-to-colour mapping; CI checks both variants.
- **A social preview card built from the evidence.** `tools/make_social_preview.py` reads
  the same runs the README cites, so the card GitHub shows when a link is shared cannot
  claim a number the data does not support.
- **A security policy and a code of conduct**, plus a `CITATION.cff` that says CUDA.

## [0.1.0] — 2026-09-11

First tagged release. Everything below shipped in it; nothing was published
before this tag, so the entries recorded as unreleased are part of it.

- **The repository explains itself in figures that cannot drift.** Every README chart
  is rendered by `tools/make_figures.py` from a committed evidence artifact, as
  colourblind-safe SVG with the sample size, machine, model revision and source JSON
  in its caption. A CI job regenerates them and fails on any byte difference. A
  comparison section names what IronMule is worse at, with a citation per competitor
  claim and "not measured" where nothing was measured.
- **Fifteen research packages moved under `research/`.** The repository root now holds
  the shipped package, the documents a reader needs first, and nothing else.
  `friday_evidence` stays at the root because the published wheel imports it; the
  wheel contains no part of the research tree.
- **A clone works.** The serving and measurement paths reached the engine through a
  gitignored git worktree, so a fresh clone failed before it reached a model. The
  engine is resolved from the checkout, and a CI job installs a clone and runs the
  README quick start verbatim on 3.11 and 3.12.

- **The README no longer says the project has no HTTP server or streaming.** It has
  both. `ironmule serve` answers `POST /v1/chat/completions` and `GET /v1/models`,
  streams server-sent events when the body sets `"stream": true`, and reports queue
  depth on `/health`. The routes are documented in `docs/HTTP.md`. The real limits
  are named instead: greedy decoding only, and concurrent requests queue rather than
  interleaving through one engine.

- **Measurement is gated on swap, not on a hard-coded byte count (`R11`).** The literal
  `12 * 1024**3` in three research harnesses was wrong in both directions: it refused
  `gemma-3-12b-it-4bit` at a `17.51 GB` block that never swapped, and it passed a run
  that had to be discarded because swap climbed `2816 MB` and every cell slowed by a
  uniform `1.10x`-`1.15x`. `ironmule/bench.py` gains `MemoryGate`, which aborts on a
  swap *delta* against the run's own baseline -- an absolute value would refuse every
  run on a machine already carrying backlog -- plus a coarse peak backstop derived from
  `hw.memsize`. Its self-check replays both reference runs from recorded numbers rather
  than from plausible ones, and a gate that can read neither signal reports itself
  `inert` instead of passing silently.
- **One OS process per block in the research harnesses (`R12`).** Blocks looped in one
  interpreter, so the allocator carried state across them: 12B peaked at `17.51 GB` on
  block 1 and `23.14 GB` on block 2, and the machine swapped. Forked per block it
  reports `17.51 GB` four times with no swap growth, and 12B is measurable at four
  blocks for the first time. `e14b_arms.py` and `e15_service.py` both follow
  `e16_replication.spawn`. `e12_window_falsification.py` is deliberately not converted:
  it builds one shared `Harness` before its loop, so forking per case would load the
  model 26 times instead of once.
- **The engine is resolved from this repository.** The serving and measurement paths
  reached it through a gitignored git worktree, so a clone failed before it reached a
  model. The commit the shipped profiles were measured at is still recorded and still
  decides whether a profile applies; it is no longer a second checkout to keep in sync.

- **MLX peak memory is now measured per arm, not per process.** `mx.get_peak_memory()`
  is a process-wide high-water mark and `mx.reset_peak_memory()` was called nowhere in
  the repository. `ironmule/ab.py` loads a fresh model for every arm inside one child
  process and read the peak once after the arm loop, so the number filed under an arm
  was the maximum over every arm that process had run. It now resets before each arm
  and records `mlx_peak_bytes` per arm; the top-level value keeps its old meaning as
  the maximum across arms. `E15` limitation `M2` already recorded this for the research
  harnesses `E14`, `E14b` and `E15`; that it also affected the shipped library did not.
  The same reset is added to those three harnesses, where the inflated number also feeds
  a 12 GiB abort guard, so from the second block onward a run could be cut short by
  arithmetic rather than by memory. That mechanism is real, but it was not what aborted
  the 12B run that prompted this: its `17.51 GB` was measured on block 1, with nothing
  accumulated, so 12B exceeds that guard honestly. See `R10`.
- **`B25` closed: nothing reallocates the KV cache during decode.** Writing 56 tokens
  through `FixedKVCache` moves active memory from `65,644 B` to `32,876 B` — it falls
  by exactly one keys+values copy as the warmup double buffer is released, and the
  shape never changes. `tests/test_cache_allocation.py` holds it. The predecessor's
  `4.4263%` from cache growth copies belonged to a growing cache this runtime no longer
  has.
- **Two documentation corrections.** `research/LEDGER.md` said `E14b`'s token
  divergence reproduced "in all four processes" twenty lines above limitation `M2`,
  which states those were blocks in one interpreter; `docs/BACKLOG.md` repeated it in
  the `B12` entry. Both now say blocks and point at `M2`.

- **The stored gain now comes from the confirmation, not the screening.** `tune()`
  computed `gain` from `best_result`, the single-process screening measurement, while
  the six-process paired confirmation it had just run only decided accept/reject and
  never reached the profile. `ironmule.status()` therefore reported the weaker of two
  numbers the tuner already held, next to a `tokens identical` claim that did come from
  the confirmation. The first real end-to-end tuning run (`Q2`, 2026-08-29) stored
  `0.1457` from screening where the paired measurement was `0.8568`, i.e. `14.32%`.
  `status()` also states the paired 95% interval now: for that run `[5.98%; 14.51%]`,
  whose lower bound is nowhere near the headline number it used to print alone.

- **First-run experience fixed.** On a machine with no Hugging Face cache — every new
  clone, and every CI runner — `ironmule models` and `ironmule benchmark` raised a raw
  `huggingface_hub` traceback. A single `scan_local_cache()` helper now reads a missing
  cache directory as an empty one, so `models` prints an empty list and any command
  asking for an uncached model fails with the command that fixes it (`hf download …`)
  instead of a stack trace. The CLI reports `ModelIdentityError` as a message and exit
  `1`. The three ways a model can fail to resolve now say different things: nothing
  cached, cached but not at the requested revision, or several revisions cached and
  none pinned. The middle one used to claim the model was not cached at all, which
  sent the user to doubt their cache instead of their pin, and the last one used to
  advise a `--revision` flag the CLI does not have. The library still raises where the
  CLI reports. Subprocess regression tests cover both, plus the case
  where the MLX import itself is broken and `doctor` must still start. One behaviour
  change: `ironmule models` now reaches the cache through the shared helper in the
  `ironmule` package, so it needs the runtime import that `huggingface_hub` alone used
  to satisfy. A broken MLX install therefore makes `models` print the `ironmule doctor`
  hint and exit `1` instead of listing; `doctor` itself still imports neither.
- **Documentation links are now a test.** `tests/test_docs_links.py` walks every tracked
  Markdown file and fails on a relative link that does not resolve. It found 18 dead
  links: `research/LEDGER.md`, `docs/LIMITS.md` and `research/raw/B39_review.md` linked
  to raw benchmark JSON that `.gitignore` deliberately keeps local, so those links were
  dead for everyone who cloned. Raw files are now named as inline code, and the ledger
  header says plainly that raw evidence is local and the redacted
  `*_public_summary_*.json` is what ships.

- **R1 completed:** prefill-produced tokens now participate in the shared token/count/stop contract, including EOS and `max_tokens=1` coverage.
- **R4 completed:** the service backend honours both fused-token and logits output contracts.
- **R5 completed:** telemetry distinguishes an unperformed correctness check from a checked request/error count; benchmark mismatches are structured and fail closed.
- **R7 completed:** environment probing, version/dependency checks, unsupported tuning candidates, hardware discovery caching, and version ownership are covered by fail-closed tests.
- **R3 partial:** the public benchmark uses complete service/outer-wall timing, independent arm plans, balanced warmups/repeats, raw evidence, and structured mismatch exits; fresh-process isolation and a stock `mlx_lm` arm remain open by design.
- **R6/D2 implemented locally:** Runtime fingerprint v2 and tuned-profile conditions
  v2 bind the exact cached revision, complete manifest, architecture, canonical
  quantisation and tokenizer digest. Ambiguous cache resolution, identity conflicts,
  source changes during load, and legacy/incomplete profiles fail closed. D2 adds no
  routing, EvidenceRecord persistence or profile activation. Its sealed same-day
  4B/12B post-change screen preserved exact identities/outputs/resources and passed
  every 5% gate: `NO_REGRESSION_OBSERVED`, with no qualification or activation.
- **R8 partial:** macOS build/wheel/CLI/unit-test workflow is checked in; local wheel build/metadata/zipimport CLI smoke is green, while the clean installed-wheel job and remote CI execution remain open.
- **B37 completed:** adds a pure, fail-closed phase/roofline diagnostic with per-run
  effective-bandwidth inputs; it does not alter runtime gates, profile selection, or
  performance claims.
- **B37a completed:** hardens diagnostic numeric bounds and requires structured
  measured-effective versus nominal-peak bandwidth provenance.
- **B36 completed:** records the arm-isolated Gemma 3 12B core-profile result as
  a narrowly scoped qualification; activation and generalization remain disabled.
- **DOC1 completed:** rewrites the public README in plain language, moves the
  problem and quick start ahead of research detail, links measured claims to their
  evidence, corrects the unpublished PyPI install path, and sharpens discovery
  metadata without extending the measured M1 Max validity domain.
- **B39d completed:** publishes the exact-scope Gemma 3 12B result: `22.03%`
  higher token rate and `18.05%` lower complete service wall time versus baseline
  interactive, with a separate `6.58%` / `6.17%` incremental comparison under the
  same throughput mode. No profile is activated automatically.
- **B3-U2 pilot recorded:** 8/8 isolated processes and 240 measured requests passed
  token/state correctness and safety gates. This is not a speed result; confirmation
  remains blocked by missing persisted per-child host-state evidence.
- **B27 D1 implemented, not activated:** adds stdlib-only immutable execution-strategy,
  validity-domain, evaluator-owned evidence and trusted-profile contracts. Runtime,
  tuner, plans, modes and executors do not import D1; persistence, selection and
  activation remain outside the approved scope. The sealed post-change screen passed
  12B but found a common-mode 4B potential regression, so its frozen result is
  inconclusive and no performance-safety claim follows. A separate mirrored OLD/D1
  4B control did not reproduce a D1 slowdown, but was order/temporal-drift sensitive;
  it also makes no neutrality or activation claim.

### Initial public surface

- **Runtime:** MLX inference runtime for local LLMs on Apple Silicon with explicit execution plans, prefix KV caching, grouped batch-1 execution, correctness checks, telemetry, and validity fingerprints.
- **Evidence:** Includes the preregistered experiment ledger, raw result summaries, negative findings, and the narrow validity domain in [`docs/LIMITS.md`](docs/LIMITS.md).
- **Documentation:** Adds a short install/quickstart path, measured benchmark summary, API/runtime guide, fair-code licensing explanation, and community benchmark submission workflow.
- **Branding:** Adds the source logo asset and a validated 1280×640 GitHub social-preview image.
- **Community:** Adds issue templates for bugs, feature requests, and benchmark submissions, plus a pull request checklist.

### Measurement note

The values in the release notes and README are copied from the existing ledger. They apply only to the stated model, MLX versions, M1 Max machine, power mode, decoding, contexts, batch, and concurrency conditions. No universal speedup claim is made.

[0.2.0]: docs/releases/v0.2.0.md
[0.1.0]: docs/releases/v0.1.0.md
