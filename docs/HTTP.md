# OpenAI-compatible HTTP endpoint

*Command: `ironmule serve`. Server: `ironmule_product.http_server`.*

`ironmule serve` binds an HTTP server to one registered local model so an OpenAI
client, Cursor, or Open WebUI can talk to it. It is standard library only: no web
framework, and the package gains no dependency for it.

## Start a chat with a local GGUF

After [building the GGML backend](#build-the-ggml-backend-on-linux), run
`ironmule start --ggml-dir ./ggml-cpu --gguf /path/to/chat.gguf`.
The file needs a chat template. This command initializes missing settings,
checks one local worker and opens the chat when ready. Add `--port 0` for a
free port and `--no-browser` to print the address without opening it.

Learning is off by default. Choose one of these options for the same command.

| Option | What changes |
| --- | --- |
| `--learning active` | [Learn how to group chats](LIVE_LEARNING.md#start-it) on a single worker. Requires the native learning library and at least two slots. Use `--learning paused` to start with updates paused. |
| `--agent on` | Let the worker test eligible batch sizes and prompt budgets. |
| `--placement auto` | Check available workers and learn where to send requests. This also enables the worker agent unless you add `--agent off`. |

With a GGUF, `--agent on` uses the worker's width controller (AG10).
Check **Width at startup** on the live monitor or `ggml.width_selection`
in `/health`. Setting `IRONMULE_GGML_SEQS` fixes the slot count and skips
automatic width measurements. Unset it before starting if you want
automatic selection. Stream scheduling, missing timings or a single
eligible configuration can also prevent a switch. The monitor reports
an actual change separately. The group agent's `/v1/ironmule/dispatch`
controls do not operate the GGUF width controller.

The chat starts with a 1,024-token reply limit. A shorter limit may truncate the answer. Learned routing is only available for limits up to 128 and within the measured prompt and queue range. The last route shown belongs to the whole server. [Placement measurements](../training/hardware-placement.md)

## Build the GGML backend on Linux

### From the installed command

For Qwen3.5 and other recent GGUFs, install a C/C++ compiler, Make and CMake.
Run the following as your regular user. Choose a **new directory** on a local
filesystem that permits shared libraries. Building and the first model
qualification can each take several minutes.

```bash
ironmule ggml build --download --output ./ggml-cpu
ironmule ggml check ./ggml-cpu
ironmule start --ggml-dir ./ggml-cpu --gguf /path/to/chat.gguf --port 0
```

Replace the last path with a local model that has a chat template. Use the
printed chat and monitor links after startup. Keep passing `--ggml-dir` to
`start` or `serve` in later sessions. You can move the whole private directory
on this machine. Build afresh on a different machine.

To check your build without starting a model, run
`ironmule doctor --ggml-dir ./ggml-cpu --json`. Add `--ggml cpu` or
`--ggml cuda` to require that exact provider. With the optional learning
libraries, check both builds in one call.

```bash
ironmule doctor --ggml-dir ./ggml-cpu --native-dir ./ironmule-libs --json
```

In this mode, `ready` covers the selected checks only. Each directory must
pass both file verification and a computation or self-test in a separate
process. The command keeps your current environment and learning state
unchanged. Without any selection, `ironmule doctor` checks the MLX runtime.

On the first start, follow the reference checks, timing trials and individual
options in your terminal. The search stops at the first qualifying option,
which can be the original settings. The counter shows the search order, so
it cannot predict time remaining. If you interrupt startup, run the same
command again. IronMule can reuse verified steps for matching inputs. A
changed model, machine, backend or qualification code can require fresh checks.
Only the **Chat ready** line confirms that the server is listening.

- **Offline build** — Replace `--download` with
  `--archive /path/to/llama_cpp_python-0.3.38.tar.gz`. Both paths check the
  same [pinned source and SHA-256](../ironmule_product/ggml_install.py) before
  extraction. Only `--download` fetches the 79 MB source archive. Neither
  command downloads a model. Use `--jobs 1` for a lower-memory build.
- **CUDA** — With a compatible local toolkit and GPU, add `--cuda 86` for an
  RTX A6000 and use a separate output directory. This builds the stock
  upstream CUDA backend. The check must execute on CUDA. It makes no claim
  about speed or the optional kernels in the patched build below.
- **Verification** — Build and check run a small F32 addition in a child
  process. Start and serve recheck the file inventory and the device before
  the model's own quality gate. Use only a directory you built yourself.
  The local receipt can detect damage, but cannot authenticate a replacement
  directory. If verification fails, build in a new directory. No existing
  install is replaced.

### Patched backend from a checkout

For the earlier patched GGML backend based on llama-cpp-python 0.3.16, you
also need Git and `patch`. This example uses Python 3.12. Replace the model
path in the last command.

```bash
git clone https://github.com/Tobayko/IronMule.git
cd IronMule
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cpu]'
python tools/build_ggml.py --env-file .venv/ggml.env
source .venv/ggml.env
ironmule start --gguf /path/to/chat.gguf
```

In a new terminal, source both `.venv/bin/activate` and `.venv/ggml.env` before starting IronMule.
Omit `--ggml-dir` to use these bindings and libraries.
For accelerator builds, add `--auto` to the build command above. The build can fall back to CPU.
Check the active device at [`/health`](#routes).

- **NVIDIA** requires the CUDA toolkit. Use `--cuda 86` for an RTX A6000 or `--cuda 80` for an A100.
- **AMD Radeon** support is experimental. Use `--rocm` with the ROCm toolkit and run `ironmule doctor --ggml rocm` after sourcing the environment file.

## Run it

```bash
ironmule setup --mode desktop
ironmule models add mlx-community/gemma-3-4b-it-4bit
ironmule serve --model mlx-community/gemma-3-4b-it-4bit --host 127.0.0.1 --port 8080
```

`models add` registers a snapshot that is already in the local Hugging Face cache.
Pass `--download` if you want IronMule to fetch it first. The server prints one line
when it is ready:

```json
{"service": "ironmule", "host": "127.0.0.1", "port": 8080, "ready": true}
```

| Option | Default | Meaning |
| :-- | :-- | :-- |
| `--model` | none | registered model to keep loaded; mutually exclusive with `--no-model` |
| `--no-model` | off | control plane only; generation returns unavailable |
| `--host` | `127.0.0.1` | bind address |
| `--port` | `8080` | bind port |
| `--api-key-env` | `IRONMULE_API_KEY` | environment variable holding the bearer token |
| `--tls-cert`, `--tls-key` | none | serve over TLS |
| `--state-dir` | `IRONMULE_HOME` or `~/.ironmule/product` | product state directory |
| `--compute-dtype` | none | opt-in numeric plan for GPUs that emulate bf16 (`float32`, `native`); changes output, see `ironmule plans` |
| `--cpu-blas` | `stock` | Linux x86-64 without `--gpus`: `openblas` runs MLX's float32 matrix products on an OpenBLAS found on the machine (NumPy's bundled one first) through a small preloaded library built with the machine's C compiler, instead of the single-threaded reference BLAS the `mlx-cpu` wheel ships; with `--compute-dtype dequantize`, `float32` or `--engine dense` on a CPU. Opt-in, a different summation order can change answers; `/health`'s `cpu_blas` says which BLAS serves and, if not the one asked for, why (BACKLOG CPU6) |
| `--speculate` | `auto` | SP2, the CPU stacked engine: each step verifies drafts copied from the request's own prompt and answer as several positions of its slot at once, how many learned while the server runs from this machine's step times and this traffic's accepted drafts; every token is still the engine's own (the plan's probe checks the verify window bit for bit at every start, or it never speculates). Opt-in: `context` with `--engine dense` or the agent's stacked engine; `auto` and `off` leave it off, because its hardware test (BACKLOG SP2-H: one request at a time 1.40x on average, 95 % from 1.21x, against a bound of 1.3; under load 1.04x) did not pass. Under load, with no free row, the plain stacked step serves. `/health`'s `speculation` says what serves and what it has learned |
| `--gguf` | none | GG1: the GGUF llama.cpp serves (`--engine ggml` follows from it). With `--model`, for that registered model: it must give the model's token ids and end tokens, or the server refuses to start. Without `--model` (GG4) the GGUF serves on its own as `gguf/<file name without .gguf>`, with the tokenizer, end tokens and chat template it carries (llama.cpp reads its vocabulary, Jinja2 renders its `tokenizer.chat_template` as Hugging Face's `apply_chat_template` does); its SHA-256 is its revision, and a GGUF without a chat template needs `--model`. At its first start on a machine the engine times llama.cpp's own options (flash attention, one unified KV cache, an f32 KV cache) and serves the fastest whose perplexity on the numeric gate's 16 chunks is within 0.5 % of llama.cpp's default setting on the same GGUF (the owner's bar: llama.cpp's quality, its own options included), cached per GGUF, model and machine; `/health`'s `ggml` block shows the setting and every one tried (BACKLOG GG, GG2, GG3). `tools/gguf_from_mlx.py` builds a GGUF from the registered MLX model. llama.cpp's bindings come from an installed `llama-cpp-python` or `IRONMULE_GGML_BINDINGS` |
| `--engine` | `reference` | `reference` (earlier name `stock`): mlx-lm's own generation, streamed token by token; `tuned` (earlier name `ironmule`): IronMule's engine with this machine's tuned profile, streaming up to eight requests as one group; `rust2`: the rust2 binary on CUDA (experimental); `ggml` (GG1): llama.cpp's CPU kernels in process on the `--gguf` named, as many requests in flight as the engine chose at its first start on the machine (8, 16, 32 or 64 within the memory, SEQ1; `IRONMULE_GGML_SEQS` sets it by hand), reusing a finished request's KV for a shared prompt prefix, with learned speculation from the context (`--speculate off` turns it off); answers can differ from the MLX plans within its gate, and `/health` says `numeric@ggml`; `dense`: the dense numeric plan, up to eight requests in one decode step with IronMule's own kernels (recommended on two Tesla T4s with `mlx-community/Qwen3-1.7B-bf16`: about half the cost of `tuned` on mixed traffic, answers differ, see LIMITS), unquantized Qwen 3 bf16 or Gemma 3 at 4 bit on CUDA below compute capability 8; on a machine without a GPU, Llama, Qwen 2 and Qwen 3 checkpoints on the CPU stacked plan (float32 weights, every request's answer the same stacked as alone, best with `--cpu-blas openblas`, BACKLOG CPU6); refused elsewhere; prompt plus answer at most 2,048 tokens (larger slots wait for BACKLOG H11), and a longer request is answered `400` on its own while the rest of its group runs; a request that arrives while a group runs takes a slot a finished request freed, whatever the serving policy's `join` says (experimental, changes answers against `tuned`). All are greedy but compute the last prompt token differently, so answers can differ between engines |
| `--learning` | `off` | `active` or `paused` to learn group width and gather wait from this server's traffic. [Install the learning libraries](LIVE_LEARNING.md#install-the-learning-libraries-on-linux) first. |
| `--no-dreaming` | off | with `--learning`: the same learner without model rollouts |
| `--gpus` | none | `all` or device indices such as `0,1`: one model worker per CUDA GPU, see [Several GPUs](#several-gpus-hw1) |
| `--schedule` | `auto` | `auto`: a fixed schedule qualified on exactly this setup serves when one ships and no serving policy is stored (see [Qualified schedule](#several-gpus-hw1)); `reference`: the default schedule |
| `--knobs` | `auto` | `--engine tuned` only. `auto`: a knob set qualified on exactly this model, revision, GPU and MLX and mlx-lm versions serves when one ships and no tune profile is stored; it may only change knobs that leave every answer unchanged (compiled step, projection fusion, fused argmax, readback interval). None ships yet (BACKLOG KP1). `reference`: the engine's own knobs |
| `--dispatch-policy`, `--dispatch-evidence` | none | opt-in learned dispatch with the comparison that qualifies it (LD1, below) |
| `--agent` | `off` | `on`: the IronMule agent decides each group's order and width and learns online (AG1, AG2, below); with no `--engine` and no `--compute-dtype` it first chooses the plan and engine itself (AG4, below); with `--gpus` one agent per card; not with `--learning` or `--dispatch-policy` |

## Experimental GGUF scheduling

`IRONMULE_GROUP_DRAFT=1` lets the GPU scheduler verify equally sized groups of draft tokens on consecutive
KV streams. The depth depends on measured row costs, available space, recent draft acceptance and the remaining
output lengths. The model still verifies each guess. The option defaults off. Changing the option requires a new
local qualification. With `IRONMULE_GGML_PAD=0` there are no measured prices for this decision.

`IRONMULE_GROUP_TAIL=1` with group drafts enabled raises the verification budget to 32 rows.
The optional collective strategy uses up to 64 past answers in the worker to propose continuations.
Use separate workers across trust boundaries. `IRONMULE_GGML_MAX_SEQS=32` limits the GPU's automatic
width search. An explicitly fixed `IRONMULE_GGML_SEQS` still takes precedence.

For the optional [A100 prefill profiles](../lab/pk1/rotate/README.md), `GET /health` includes
`ggml.prefill_trial.int8` for the qualified projections and `ggml.prefill_trial.cublas_lt` for
the tuned library. A qualified method may still skip a particular request based on its matrix sizes.
The numerical gate checks actual launches while scoring text and turns both methods off for the reference.

`IRONMULE_EARLY_PREFILL=1` can stream a first token when a short prompt finishes inside a packed call. It
requires a verified AM1 callback. A short prompt may then wait for the other prompts before receiving its
second token. Check both first-token time and the first subsequent pause.
See the [A100 experiment](LAB.md#2026-12-11-a100-ironmule-only) for the measured settings and their limits.

## Routes

| Method | Path | Behaviour |
| :-- | :-- | :-- |
| `GET` | `/` | a chat page for the browser; static, served without a key, and every call it makes goes through the routes below. It shows which engine answers and, live, completion tokens per second from sending to the last token |
| `GET` | `/live` | read-only monitor with inference and benchmark tabs, updated every two seconds |
| `GET` | `/v1/ironmule/live` | monitor data protected by the server's API key when configured. Serving history covers the latest 32 completed requests. Start-to-finish throughput and first-token latency include time spent in the queue |
| `GET` | `/health` | service, mode, backend, the worker's actual `device` (`gpu` or `cpu`), loaded model, queue and completion counters, the `schedule` that serves, the tuned engine's `knobs` (values, their `source`, and whether they are `class_a`: only knobs that leave every answer unchanged), and a `learning` summary when learning is on |
| `GET` | `/ready` | the same report; readiness is part of it |
| `GET` | `/v1/models` | the registered models, each with its exact snapshot revision |
| `POST` | `/v1/chat/completions` | `stream: false` gives one JSON completion; `stream: true` gives SSE chunks ending with `data: [DONE]` |
| `GET` | `/v1/ironmule/learning` | live-learning status: serving, mode, candidate, the strategy that serves and why |
| `POST` | `/v1/ironmule/learning` | `{"action": "pause" \| "resume" \| "rollback" \| "compare"}`; `400` when learning is off |
| `GET` | `/v1/ironmule/dispatch` | the learned dispatch's status (LD1), or the agent's (AG1): active or not and why, policy digest, evidence, decisions, errors |
| `POST` | `/v1/ironmule/dispatch` | `{"action": "off"}` withdraws the learned dispatch without a restart; `400` when none is configured. With `--agent on`, `off` also pauses the agent's learning and `{"action": "on"}` resumes it |

With GGUF `--placement auto`, open `/live#inference` to follow hardware routing, its idle trials, interruptions and last worker decision. The local `GET /health` report also includes the current idle threshold, observed idle gaps and machine-bound trace path. The learning endpoint supports pause and resume for this controller. [Placement protocol](../training/hardware-placement.md)


The request body is read as OpenAI chat completion input: `messages` (required,
non-empty) and `max_tokens` or `max_completion_tokens`. Sampling fields are accepted
and ignored. Decoding is greedy, so the same prompt gives the same tokens.

Open `/live#inference` to watch the active engine and recent requests, or
`/live#benchmarks` to watch `ironmule compare` report measured workloads, holdout
scores and its final verdict. The benchmark tab reads `benchmark-progress.json`
in the server's state directory. Set `IRONMULE_BENCH_PROGRESS` to an explicit
report path when the comparison runs in another directory. The monitor exposes
counts, timings and controller decisions. The request history shows prompt and output
lengths, time from submission to dispatch, time from dispatch to first token and time
from first token to completion. The benchmark tab can also read a prompt-processing
trial report and show each configuration's throughput, p95 latency and checked answers.
Prompts and responses stay private.

**Reading concurrent requests.** The top number describes one completed request,
including its wait in the queue. The *Recent completions* panel covers up to 32
successful foreground requests with output, across workers. For that same set,
IronMule divides the output token count by two different durations.

* **During active requests** counts the time from submission to completion,
  counting overlaps once and skipping gaps between requests.
* **Including idle gaps** spans the earliest submission to the latest completion.

The peak counts outstanding requests, including queued work. The bar shows
the mean time each request spent waiting for dispatch, waiting for the first
token after dispatch and finishing its answer. Those phases can include work
on other requests. They cannot establish GPU utilisation. The first-token p95
uses nearest rank, so it equals the largest observation below 20 requests.
The server omits the aggregate if timings are incomplete or inconsistent.
The API returns these values in `runtime.window` and keeps raw monotonic
timestamps private. The numbers describe recent traffic and confer no approval
on a scheduler.

For one ready worker, *Worker group limit* is the scheduler's effective
maximum after applying the worker capacity and the policy limit. IronMule
shows *Policy width limit* separately when it differs. A three-slot worker
with a policy limit of 32 can still start at most three requests per group.
Pausing display updates freezes the view only. It leaves serving and learning
running.

**Watching width changes.** With the [GGML width agent](AGENT.md) running, *Controller*
shows idle decisions, trials and recovery without needing a new request. An interrupted or
unavailable status update falls back to the last completed response. The private snapshot
is discarded with the worker. A warning near the top reports checkpoint or context failures.
After a rollback the agent collects fresh traffic before exploring another width.

**Watching learning.** With [live learning](LIVE_LEARNING.md) enabled, the
scheduling panel separates real transitions from simulated Dream steps in
the learner's current hourly budget window. It shows the last Dream state,
candidate checks, promotions and withdrawals. A limited rollout still routes
some work through the previous scheduler. A previously qualified candidate may
have been withdrawn. Check *Serving policy* for the current state. *Memory at
startup* tells you whether this worker resumed a checkpoint or started fresh.
**Next Dream attempt** appears when simulation is waiting for new measured
traffic after repeated unsupported or uncertain predictions. The service
can still answer requests and check pending candidates.
The panel reports unavailable learning, paused qualification and failures to
save a checkpoint or experience journal separately. It uses fixed messages so
local paths and exception details stay out of the monitor. Refreshing the page
leaves training, budgets and qualification unchanged.

For current `ironmule compare` reports, the workload table includes median and p95
time per output token (TPOT). Each request contributes the time from first to last
visible text divided by the completion-token count minus one. Coverage shows how
many requests supplied that estimate. Single-token, fully buffered and hidden-reasoning
streams have no reliable estimate. A dash means unavailable. The final table shows
the median of each engine pair's ratios across repeats at the same concurrency.
It omits TPOT ratios when either engine lacks complete timing data. The ordinary
qualification verdict can still pass in this case. See the [comparison criteria](COMPARE.md).

When both engines have verified stream timings, the paired table also compares
the p95 of the first pause and the p95 of the longest pause per request.
Pauses run between consecutive SSE events carrying visible text. An event can
contain several tokens. Lower ratios mean shorter pauses for IronMule.

For a benchmark-only monitor on loopback, run the following command and open
the address it prints.

```sh
python -m ironmule_product.live_view --progress /path/to/benchmark-progress.json --port 8787
```

## Live dashboard

Keep `ironmule start` running. On the same computer, wait for **Chat ready**
and use the address printed by that process. Select **Live monitor** in the
chat or append `/live` to the server origin. For instance, if chat opens at
`http://127.0.0.1:8080/`, use [the local dashboard](http://127.0.0.1:8080/live).
With `--port 0` the port can change after each restart.

- **Connection refused** usually means the worker is still starting,
  the command stopped, or the browser is on a different computer.
  A link to 127.0.0.1 always reaches the computer running the browser.
  A link in a GitHub README cannot start a server.
- **Sign in** asks for the server API key when the measurement endpoint
  returns HTTP 401. Use the key for this process. Keep keys out of URLs,
  screenshots and saved reports. The page itself has no measurements
  until the protected request succeeds.
- **No samples yet** can be normal. Send a message in chat, open the
  inference tab and allow two seconds for an update. The monitor polls
  `/v1/ironmule/live`. Completed samples remain visible for the last
  32 requests. An HTTP response can arrive before its worker finishes
  the group. When checking totals, wait for the active and queued counts
  to fall to zero and the completed count to catch up. Pausing updates
  leaves the server running.
- **Still disconnected** after a restart can mean the page is polling the
  old port. Reopen the link from the new chat. Use the benchmarks tab to
  check recorded experiments separately from current requests.

For a reproducible Linux CPU check, install the GGML backend, activate its
environment and run the [restart probe](../lab/portable_gpu/gguf_restart.py)
from a source checkout. It needs the pinned Qwen3 0.6B Q4_K_M file and an
installed `ironmule` command. It uses private temporary state and loopback.
It sends concurrent chat requests, rotates credentials and damages a single
cached width decision. Expect the first local qualification to take minutes.

```bash
python -m lab.portable_gpu.gguf_restart /path/to/Qwen_Qwen3-0.6B-Q4_K_M.gguf
```

## Concurrency

**The queue holds 8 waiting requests in `desktop` mode and 64 in `server` mode.**
Batch size is a separate limit. A GGUF worker with three slots can generate
for up to three requests at once while others wait. A larger queue can absorb
bursts, but it can also increase the wait for the first token.

To try a larger queue without changing your desktop settings, use a new
state directory for both commands. The first launch checks the model again.

```bash
ironmule setup --mode server --state-dir ./server-state
ironmule start --state-dir ./server-state --ggml-dir ./ggml-cpu --gguf /path/to/chat.gguf --port 0
```

`setup` sets a 120-second request timeout. Reuse the same directory on
restart. Moving a saved quality check to a different directory invalidates
it. Changing the queue limit also changes the identity of the live learner,
so a scheduling decision from the other mode cannot carry over.

The MLX reference engine generates one reply at a time. With `--engine tuned`
it can stream up to eight waiting requests as one group (SERVE4). The optional
live learner can choose a group size and a wait time within the worker's limits.

Two limits can trigger **HTTP 429**.

- The server rejects a connection beyond 64 accepted sockets before creating a worker thread.
- A new request arrives when the waiting queue is full.

When a client receives `429`, reduce concurrency and back off before retrying.
Past the socket limit the server sends `429` and closes immediately. A client
still sending its request may see a connection reset.

## Several GPUs (HW1)

`--gpus all` (or `--gpus 0,1`) starts one model worker per listed CUDA GPU, each pinned
to its card with `CUDA_VISIBLE_DEVICES` and loading its own copy of the model, so every
card must hold the whole model. Each worker keeps its own queue (the mode's depth per
card), scheduler, grouping and recovery; a lost worker is replaced on the same card. A
new request goes to the card with the fewest admitted, unfinished requests, ties to the
lower index, and stays there, so its tokens are what that one worker returns.
`/health` adds the cards under `devices`. Live learning and idle tuning model one worker,
so they need one card: `--learning` is refused with more than one, and idle tuning is
skipped. Lifecycle events go to the one stability log tagged with their card; each card
writes its own `serving-log.cuda-<card>.jsonl`. `--gpus 1` alone pins the ordinary single
worker to that card. Not measured yet: the throughput gain on Kaggle's two T4s and that
both cards return the same tokens for the same request (BACKLOG HW1).

**Learned dispatch (LD1, opt-in).** `--dispatch-policy POLICY.json --dispatch-evidence EVIDENCE.json`
replaces three scheduling choices with a policy the RL agent learned (`training/rl4_agent.py`):
the card a new request goes to, whether a group starts its shortest requests first, and, in a
v2 policy, the group's width. It never changes what a request answers. Each request still runs
alone on one worker at its own capacity, and the hardware comparisons checked that every answer
stayed identical. The policy activates only when the evidence carries its digest, a passed
comparison, and this server's model, revision, GPU name and number of GPUs, and the engine when the evidence
names one (the shipped policies were measured on `--engine tuned`). Otherwise the
reference dispatch serves. `/health` then shows `dispatch` (`learned` or
`join_shortest_queue`) and a `learned_dispatch` block with the policy digest, the experiment,
the traffic it was validated on (`domain`), the measured gain, counts of its decisions and
errors, and the reason when it is off. After three errors while deciding, or when the operator
sends `POST /v1/ironmule/dispatch` with `{"action": "off"}`, it is withdrawn at once and the
reference serves. The withdrawal is recorded in `dispatch-withdrawals.json` in the state
directory, so a restart with the same policy and evidence keeps it off. New passed evidence for
the policy, or deleting that record, qualifies it again. It cannot be combined with `--learning`.

The first policy ships in `ironmule_product/dispatch/rl4s-t4x2-qwen3-1.7b/` (RL4-S): two T4s,
`mlx-community/Qwen3-1.7B-bf16` at revision `9cd66928`, `--engine tuned`. On spike traffic it beat the
best fixed arm by 9.0 % (95 % 6.9-11.1 %). It is not validated on traffic that mixes quiet, bursty and
spike states (BACKLOG LD1). The width-learning RL6 policy was tested on mixed traffic and is not
shipped: it beat the reference by 21.2 % but cost 6.9 % more than the best fixed schedule in bursts
(BACKLOG LD1-V).

**The IronMule agent (AG1, opt-in, experimental).** `--agent on` makes the agent the owner of two scheduling
choices: whether a group starts with the smallest output limits and how many requests it holds (1, 2, 4 or 8,
within the engine's capacity). It never changes an answer. It learns from every finished group what this machine's
work costs, keeps a metadata memory of arrivals (no text), trains a new schedule by reinforcement learning in a
separate low-priority process while the server is idle, and replays recorded arrivals with a filler prompt through
the real model to compare the new schedule with the one serving (A, B, A again). The new one serves only when its
gain's lower 95 % bound is above zero and above what two runs of the same schedule differ by, and every replayed
answer matched. Until then the server's own schedule serves. A real request cancels a replay at once. Three
errors, two windows of 24 requests with failures, or `{"action": "off"}` withdraw a serving schedule; its digest
is recorded and never serves again under this setup. What it learned lives in `agent/` in the state directory,
bound to the hardware, device, model, revision, plan and software versions; any change starts fresh. `/health`
shows an `agent` block: what serves and its measured gain, the fitted costs, the planner, the candidate and its
comparison, decision counts and the mean decision time. It refuses the dense plan, whose freed slots it does not
model yet. Its gain on hardware is not measured yet (BACKLOG AG1, AG2).

*Predicted answer lengths (AG2).* "Smallest first" may sort by the answer length a small online model predicts
instead of the output limit, which says nothing when every client sends the same limit. The model learns from
every finished request (hashed word features of the last message and the completion tokens; weights only, no
text), and a schedule that orders by it is planned and qualified like any other. `/health`'s `agent` block shows
`lengths`: requests learned from, the recent predictions' rank correlation with the truth, and the order key that
serves. *Several GPUs.* With `--gpus all`, each card gets its own agent, bound to its card, and the cards share one
length model. Placement stays join-the-shortest-queue. `/health` and `/v1/ironmule/dispatch` list every card's
agent, and `{"action": "off"}` or `"on"` reaches all of them. *Its own setup (AG4).* With `--agent on` and neither
`--engine` nor `--compute-dtype`, the agent chooses both on this machine before it serves, once per hardware and model:
NUM1's numeric plan, then a stacked engine (`dense`) if one passes its decode-path quality gate and AG4's speed rule.
It may choose a plan that changes answers slightly, by the owner's decision. `/health`'s `agent_setup` block shows
the choice, every candidate's gate and speeds, and the reason. If the stacked engine wins only under load and both
fit the card, both serve, and the agent routes each request to the path where it should finish first. `/health`'s
`paths` block shows each path's learned costs, the decisions and the decision time (the last, `decision_us`, with
its mean and maximum, `decision_us_mean` and `decision_us_max`); since AG6 also the serving mode the agent dreamed
(`mode`, `dreams`, `switches` with each one's `rule` and monotonic time `at_s`, `last_dream` with the `rule` that
chose it and its `dream_ms`, and the dreams' cost `dream_ms_mean` and `dream_ms_max`), the requests the
pool moved to the other path
(`fallbacks`), and any router fault (`errors`, `last_error`, `router_faults`). `agent_setup.levers` lists every
lever the agent knows, and what happened to each on this machine, including the planned ones (BACKLOG HQ1). While the stacked engine serves, the online agent
does not attach yet: it does not model slot reuse. A named `--engine` or `--compute-dtype` is always kept. *Never
stopped by the agent.* A failed measurement serves the reference engine; a choice of the agent's that does not
start (a card out of memory) serves its gated numeric plan on the reference engine, else the checkpoint's dtype,
printed and shown as `agent_setup.fallback_from`; a router or dream fault serves the request on a path and is
counted. A named engine that does not start is reported, not replaced. Details and the training workflow:
[AGENT.md](AGENT.md).

**Qualified schedule (RL6, confirmed by LD1-V).** On the setup the RL runs measured -- `--gpus all`
on two Tesla T4s, `--engine tuned`, `mlx-community/Qwen3-1.7B-bf16` at revision `9cd66928` -- the
server starts groups of at most two and, within the queue, the request with the smallest output limit
first (a request waiting longer than 10 s goes by arrival). With quiet, bursty and spike traffic
weighted equally this cost 18.4 % less than the default (95 % 14.9-22.2 %, 1,920 requests answered
identically). It changes no answer. The record and its comparison ship in
`ironmule_product/dispatch/rl6-t4x2-qwen3-1.7b/schedule.json` and serve only on an exact match of
engine, model, revision, GPU name and GPU count, and only when the state directory stores no serving
operator policy. `--schedule reference` keeps the default. `/health` shows the
schedule that serves under `schedule`, with its `source`. With `--dispatch-policy`, the learned
dispatch decides the order and the policy keeps its measured width.

### Offline Dream proposals

Use `ironmule dream --state-dir "$STATE" --capacity 3 --dry-run` to simulate
the service log at a capacity of three streams. Supply the actual backend
capacity between 1 and 32. Without `--dry-run`, the command appends a
`serving.dream.proposal` to the experience journal when a candidate improves
the simulation without losing throughput or increasing p95 or maximum time
to first token. The result carries `simulation=true`, `activation_allowed=false`
and a proposal ID when saved. The `stored` field now refers to that advisory
entry. Existing `serving-policy.json` files with `source=dream` remain
readable for inspection and are ignored on startup. A manually configured
policy is still respected under automatic scheduling. The explicit reference
schedule ignores saved policies. Independent online qualification remains
necessary for learned changes.

## When the model worker fails (STAB1)

The model runs in a separate worker process. When it dies, reports a generation error
(for example CUDA out of memory), stops answering or breaks the protocol:

- every still-open request in its group gets `503 backend_unavailable`
  before the first token, or an SSE error frame and `[DONE]` after it. A partly streamed
  answer is never continued, restarted or repeated;
- the server replaces the worker, but only after the old process has been reaped, and only
  with a worker that reports the same model, revision, device, variant, sources and engine
  profile. It tries at most three times in ten minutes (0, 5 and 20 s apart), and at most
  three times in a row without a request served in between, however long each start takes
  (STAB3: before, a start slower than the window let recovery go on for good). Each start is
  bounded by the worker's startup timeout (600 s for `dense`), so recovery ends within three
  of them plus the pauses;
- while it does, `/health` reports `ready: false` and `accepting: true`: requests are still
  admitted, up to the queue bound, and each waits at most until recovery ends, served by the
  replacement or answered `503` then;
- when recovery is refused, `/health` says why, `ready` and `accepting` are false, waiting
  requests get `503` at once and new ones too. Restart the server to try again.

Each request's own deadline (`request_timeout_s`, 120 s by default) ends only that
request. A worker that is alive but sends nothing for 300 s while it generates is retired as
without progress (STAB3), its group ends with `503` and it is replaced; before, it was retired
only a full request timeout after the group's last deadline, and every request behind it waited
out its own deadline. During grouped GGML streaming, each member gets its own completion after its terminal token or cancellation.
The worker checks the streamed IDs and stop reasons against the returned results when the group ends.
A later group error cannot retract a completed response. Buffered paths can still make short requests wait
for the whole group.

`/health` adds `worker` (`state`: ready, restarting, lost, refused or unavailable; `pid`,
`restarts`, `refused`, the last `exit` with reason, exit status and whether it was reaped,
and `scheduler_alive`), `in_flight` (the running group's width, open members, age and time
since the worker's last event), `groups_started` and `oldest_queued_s`. The state
directory keeps a bounded `stability-log.jsonl` (4 MiB, older half dropped): admissions,
rejections, groups, joins, the moment a group stops counting a member (`member_done`; its `end` is
written when the whole group ends), every request's end and error code, how each HTTP response ended,
worker exits with the last 4 KiB of the worker's stderr (a failure's type and frames, and the types and
memory flags of errors the engine's fallbacks caught in that run, never a message), and each restart's start
and outcome. Every line carries a monotonic and a wall time,
and, when several workers share the state directory, the shard it comes from. It holds ids, times
and codes, no prompt or answer text; the stderr tail can hold library messages, so keep the
file private like the rest of the state directory. New request, stability and learning logs use
owner-only permissions. The server skips redirected files, discards incomplete final lines on the
next append and bounds reads even if a log was replaced with a larger file. Logging is best effort.
An unavailable log does not stop inference or count as evidence for a new schedule.
On Linux the replacement worker must report the original device allocation digest. A changed
GPU assignment or CPU allocation requires a fresh service start. When a physical GPU identity
is unavailable, automatic recovery cannot establish this match.

## CUDA memory (MEM2)

On CUDA the worker bounds MLX's cache of freed buffers to 1,024 MiB
(`IRONMULE_CUDA_CACHE_LIMIT_MIB`, in MiB; `0` keeps MLX's default, which lets the cache
grow to 0.95 of device memory). Without the bound, on a 15 GiB T4 the cache reached
11 GiB beside about 3 GiB that MLX does not count, and the worker was lost when the
device filled. The bound changes no output; whether it removes those losses and what it
costs in speed is not yet measured (its preregistered comparison was stopped before a
result). Metal is unchanged.

## What it does not do

- **No sampling.** `temperature`, `top_p`, `n`, `stop`, tools, and logprobs are not
  implemented. Output is greedy and matches the engine's own generate path.
- **No model download during serving.** `--model` must name a model that
  `ironmule models add` has already registered.
- **No multi-tenant accounting.** One bearer token, checked or absent. Bind to
  `127.0.0.1` or put it behind something that does the rest.

## Verifying it yourself

Use the ID returned by the first command in the second request. If the server requires authentication, include its bearer token in both requests.

```bash
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mlx-community/gemma-3-4b-it-4bit",
       "messages":[{"role":"user","content":"Say hello in five words."}],
       "max_tokens":24}'
```

Add `"stream": true` to the same body and pass `curl -N` to watch the SSE chunks
arrive one token at a time.
