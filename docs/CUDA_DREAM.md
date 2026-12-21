# Qualifying generated CUDA reductions with Dream

The [runner](../lab/portable_gpu/cuda_dream.py) is an opt-in Linux experiment for one
dedicated GPU and one pinned Qwen3.5-35B-A3B GGUF. It changes how a greedy decode
selects a token. The language model weights stay fixed. It leaves normal server
defaults alone. [Live scheduling](LIVE_LEARNING.md) has its own policy, replay
and recovery path. Both write to the [experience journal](EXPERIENCE.md).

The default command now [learns across generations](GENERATIONS.md).
The following instructions reproduce the earlier independent comparisons.
Use the same toolchain and environment for both protocols. The new
generation protocol adds stricter admission and uses the latest qualified
worker in both controls.

On SM86 the controller can reuse verified routing labels, learn FIFO waits
from local observations and generate another Q4_K header when both HTTP
orders show the same first-token slowdown. The [generation guide](GENERATIONS.md)
describes the numerical checks, serving gates and optional
`--action serve --resume-parent` supervisor. A new model, device or runtime
binding always needs a new local qualification.

## Reproduce the experiment

Use a private working directory and a dedicated copy of the llama.cpp source.
The runner modifies that copy and relinks its libraries. Do not share the build
tree with a running service. Install the project's CPU dependencies, NumPy,
CMake, Ninja, a C++ compiler, the CUDA toolkit and Rust. The Python controller
and the host MLX package run on the CPU. The model runs through GGML CUDA.

| Input | Required identity |
| --- | --- |
| llama-cpp-python | PyPI 0.3.38 source archive, SHA-256 `0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f` |
| GGUF | unsloth/Qwen3.5-35B-A3B-GGUF, revision `bc014a17be43adabd7066b7a86075ff935c6a4e2` |
| File | Qwen3.5-35B-A3B-Q4_K_M.gguf, 22,016,023,168 bytes |
| SHA-256 | `3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375` |

Run from the checkout with `WORK` set to an absolute private directory containing
the unpacked bindings and `MODEL` set to the absolute GGUF filename. Verify the
source archive against the hash above before extracting it. Build the Rust
planner once. Choose CPU thread counts to suit the host and keep them fixed
throughout the comparison.

```sh
umask 077
cargo build --release --manifest-path native/experiment_planner/Cargo.toml
export PYTHONPATH="$PWD"
export IRONMULE_GGML_THREADS=6 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export IRONMULE_GGML_BINDINGS="$WORK/llama_cpp_python-0.3.38"
export LLAMA_CPP_LIB_PATH="$WORK/build/bin"
export LD_LIBRARY_PATH="$LLAMA_CPP_LIB_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m lab.portable_gpu.cuda_dream --model "$MODEL" \
  --bindings "$IRONMULE_GGML_BINDINGS" --build "$WORK/build" \
  --state "$WORK/study" --jobs 8 --timeout 720 --legacy-independent
```

The build can take tens of minutes. `--timeout` limits startup and the request
phase separately for each worker. Compilation and native probes have their own
timeouts. This program never rents hardware or manages cloud billing. For a
paid machine, enforce an independent cost limit and stop the machine after
retrieving the evidence.

## What the controller learns

1. The generator verifies pinned context, CUDA and CMake sources. It emits 18
   two-stage argmax implementations from 3 thread counts and 6 partition
   counts. Training data can choose among these combinations. It cannot
   supply executable source or compiler arguments. CUDA copies token IDs
   back to the CPU. Ties select the lowest original index. Nonfinite logits
   request a fallback to full logits.
2. An isolated probe compares the GPU results with NumPy over negative rows,
   ties, signed zero, a subnormal, extremes and five vocabulary sizes. It
   checks NaN and both infinities separately. It then measures 21 synchronized
   calls after warmup for each shape at 1, 2, 4, 8 and 16 rows of 248,320
   floats. The median includes the token copy and excludes allocations.
3. [The CPU model](../ironmule/reduction_policy.py) fits ridge regression to log
   time relative to the 256-thread, 32-part baseline at each width. It uses
   shape, width and interaction terms. Dream ranks predicted costs by expected
   improvement per second and replays local decisions and failures. A later
   rollback turns a previous success into a failure on replay. A different
   device, driver, runtime, source, model or workload has separate history.
   An imported observation cannot qualify a local worker.
4. The selected shape alone is regenerated, compiled and checked again. A
   clean specialized build must match 40 rows and reject three nonfinite
   batches before starting HTTP trials. The driver records the generated
   source digest and binary hashes. The generator, native probe, service
   workers and observer run in separate stages. Native code runs in child
   processes on a trusted host. Process separation and filtered environments
   do not sandbox arbitrary hostile programs.
5. Independent mode defaults to one proposal. `--rounds N` permits up to 18 iterations.
   A performance veto allows another proposal. Invalid evidence, a worker
   error, a pass or exhaustion stops the loop. Check the recorded verdict
   even when the runner exits successfully.

## What qualifies a proposal

The GGUF quality check compares the flash-attention plan with a full-logit
llama.cpp reference on the same weights. The paired perplexity ratio's upper
bound must be at most 1.005. Each factual category must have an informative
repeated reference and retain its weaker score. The HTTP comparison uses
flash attention, independent KV streams, 16 sequences of 1,024 tokens and a
fixed reference schedule. Lookup, drafting, learning during the timed waves
and thinking are disabled. Recurrent state is released by sequence and is
never rewound to a speculative prefix.

A and AA are independent full-logit worker launches. B uses the generated
reduction in the same build. The two orders are A/B/AA with seed 44021 and
B/A/AA with seed 44117. Every worker answers one separate untimed warmup.
The client then submits two waves at each load in 2, 4, 8, 16, 8, 4, 2 order.
This gives 88 number-copy requests per arm and order. The 18 subsequent
arithmetic, extraction and fact questions are scored and timed separately.
All arms use the product streaming chat endpoint over loopback.

The [independent observer](../lab/portable_gpu/paired_watch.py) checks loaded
native images, the quality interval, offload, plan, exact request totals,
compact-row activity and fallback counters. It regenerates the prompts from
seeds, grades every final answer, compares digests, stop reasons and token
counts and recomputes metrics from individual responses. A single wrong
answer invalidates the run. Timings come from the client. A portable copy
can be replayed for consistency but cannot authenticate the original host.

Throughput divides completion tokens by the sum of wave makespans. The
per-user rate is the median of individual tokens divided by end-to-end
seconds. TTFT runs from barrier release to the first nonempty SSE content.
Latency ends at the stream terminator. P95 uses nearest rank. Each load and
the aggregate retain separate best values and the weaker relative result
of the two orders for each metric. These independent peaks do not describe
one simultaneous run. A veto retains diagnostic measurements. Invalid data
produces no records. No regression against the stronger of A and AA is
allowed, including the quality panel's latency and TTFT. At least one timed
metric must improve by more than 1% in each order.

## Replay, admission and withdrawal

The numeric subdirectory inside `$WORK/study` contains calibration rows,
model coefficients, a proposal, generated source, verification, scope,
individual measurements and, after both orders, an archive and verdict.
Keep unredacted files private. To recompute a completed decision on CPU,
set `RUN` to that numeric directory and run the following command.

```sh
python -m lab.portable_gpu.paired_watch < "$RUN/archive.json"
```

[Admission](../lab/portable_gpu/reduction_session.py) requires a verified local
proposal, exact generated bytes, successful oracle results, a passing replay
and a local authenticated pointer. The managed worker checks identity again
and runs a startup canary. If the canary fails, the worker closes, the
pointer is withdrawn and the reference reopens. An exception while using
the managed worker withdraws it and propagates the error. A durable
withdrawal survives restoring a pre-rollback journal. The runner closes its
canary worker after verification. A pass never installs a global library or
switches unrelated servers. The caller must use the managed worker interface
with a fresh identity check to serve that candidate.

Keep `experience.zip` for portable inspection. Keep local authenticated
backups and their private key separately for recovery. Never distribute
the key. See [the journal guide](EXPERIENCE.md) and [measured results](LAB.md).

## Compare historical records

Reconstruct the record tables from the local journal with the following command.

```sh
python -m lab.portable_gpu.service_records --directory "$WORK/study/experience"
```

[The report](../lab/portable_gpu/service_records.py) checks the journal and
replays the archived trials. Each device, model, runtime and workload has
separate tables per seed and order. The CUDA specialization may vary. Each
metric retains its own source decision. `controls` contains the strongest A
or AA result. `observed` contains candidate peaks including valid vetoes.
`passed` contains historical local passes excluding explicit withdrawals.
An imported archive has a separate source group and an empty `passed`
table. Incomplete and invalid trials are listed under `excluded`. A table
entry never authorizes a worker. Always check the current local admission
decision and its startup canary.

## Verify recovery on the measuring host

After a completed trial, run a new process with the same exports, code,
libraries, GPU and state. Use the most recent completed run and stop other writers
while taking the snapshot.

```sh
python -m lab.portable_gpu.audit_session --model "$MODEL" \
  --bindings "$IRONMULE_GGML_BINDINGS" --build "$WORK/build" --run "$RUN"
```

[The audit](../lab/portable_gpu/audit_session.py) verifies the current runtime
and binary hashes, repeats the observer decision and retrains on a private
journal copy. It substitutes a different device digest, corrupts the copied
artifacts, restores an authenticated backup and imports the portable archive
into a new journal. A qualified active candidate adds a withdrawal and
stale-restore check. Changing the digest tests identity isolation. A claim
about performance on another card requires another physical measurement.

## Testing an input-processing bottleneck

If the controlled decode improves throughput while requests still wait on
sequential prompt processing, `--group-equal-prompts` tests a separate
combined candidate. Supply the same flag to the restart audit. B then uses
the generated reduction together with the existing rectangular prefill for
pairs of adjacent streams with equal uncached lengths. Both controls keep individual
prefill and full logits. The fixed attention and KV plan, tasks, limits,
measurement order and veto criteria are unchanged. This comparison measures
the combined change. It cannot attribute a gain to either part alone.

The grouped worker must pass a native greedy comparison with grouping off
and on. The observer requires exactly two prompts per prefill call and
rejects zero calls, disabled grouping or grouping in either control. The startup canary for a
passing combined candidate submits two prompts together. A study with a
different treatment or code hash has its own record group.

### Optional worker restart and fault injection

Add `--exercise-worker` to the audit command to also start real workers with
the trial's GPU, build and service cache. The test uses an independent copy
of the signed journal and local authorization state. A passing candidate
must survive its real startup canary. The audit then deliberately raises
an exception in the managed session, restores the copied pre-failure
backup and checks that a new worker serves a correct answer on full logits.
After a veto or prior withdrawal it checks only the reference startup.
This is a controlled session failure. It does not simulate a GPU power loss.
