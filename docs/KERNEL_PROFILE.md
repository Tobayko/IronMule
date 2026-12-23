# What costs GPU time during a prompt?

The [CUPTI probe](../lab/portable_gpu/kernel_profile.py) runs the pinned
Qwen3.5-35B-A3B Q4_K_M workload in a private GGML process on one RTX A6000.
It reproduces the paired prefill and 256×64 compact reduction used by G1.
A new machine still needs [local qualification](GENERATIONS.md).
The probe leaves the server, scheduler and language model weights untouched.

For each of the two existing seeds, the probe uses the first copy waves of
width two and four, the first 16 graded mixed tasks, two staggered releases
of that same panel (2+14 and 7+9), and the last two mixed tasks. Staggered
requests join after an actual first-token dispatch in a direct engine run.
The release point is scripted. It cannot measure HTTP queuing or streaming.

An untraced pass warms each shape. The instrumented pass must preserve the
answers, token fingerprints, stop reasons and native batch shapes. Each pass
finishes the complete requests. CUPTI records every prompt and at most
eight pure decode calls per wave. The GGML observer labels prompt, decode
and joint calls separately. Device synchronization brackets native calls.
Only CUDA kernel events inside the corresponding markers contribute to
cost. The report separates summed duration from the union of intervals
across streams and records activity outside the markers. Copy events, API
calls and CPU time are excluded. Profiling adds overhead. No latency or
throughput comparison can be inferred from these durations.

## Measured A6000 profile

The [aggregated capture](../lab/portable_gpu/results/rtx-a6000-cupti-20261221.json)
on 21 December 2026 used one RTX A6000, driver 595.112.07 and a Xeon Gold
6342 host. Each cell below shows the two seeds in order, 44021 then 44117.
Percentages use summed CUDA kernel time within the prompt phase only.
The leading kernel was the fused Q4_K matrix multiplication with Q8 inputs.

| Requests | Columns per tile | Leading kernel share | Compact token selection share |
| --- | ---: | ---: | ---: |
| Two copy tasks | 16 | 30.04% / 29.96% | 0.012% / 0.012% |
| Four copy tasks | 16 | 29.94% / 30.06% | 0.012% / 0.012% |
| Sixteen mixed | 8 | 33.93% / 33.81% | 0.023% / 0.023% |
| Mixed 2+14 | 8 | 34.01% / 33.93% | 0.023% / 0.023% |
| Mixed 7+9 | 8 | 33.98% / 33.94% | 0.023% / 0.023% |
| Last two mixed | 8 | 34.68% / 35.14% | 0.023% / 0.023% |

The 369,399 kernel events covered all 12 traced waves. No kernel event
fell outside the marked batches. The 112 traced answers matched their 112
untraced counterparts. All 224 passed the task-specific grading. Each
mixed panel reused the same 16 tasks under three release patterns.

For 7+9, the 110-row shape accounted for 29.64 and 29.77 ms of the
leading kernel's 122.20 and 121.47 ms. The expanded isolated panel covers both
the 110-row shape and the 62-row shape seen in the same waves. On early decoding the
leading kernel changed with load. For four copy requests it was a Q8_0
matrix-vector kernel, at 28.88% and 28.71% of decode kernel time.

The eight-column proposal was regenerated from the replayed capture.
Its two device code sections matched independent builds. The shares
above do not establish how much HTTP latency can be removed or support
a comparison with vLLM. The next section reports the isolated results.

## Mixed prompt kernel timings on 22 December

The [J8 panel](../lab/portable_gpu/profile_panel.py) uses the ten mixed
prompt sizes recorded by CUPTI, including the 110-row shape. Each size
has three synthetic expert distributions. The layout and the arithmetic
reference are deterministic. These distributions do not reproduce the
model's routing decisions.

In each order, A and AA execute the original kernel and B executes the
variant. Every arm runs in a fresh process. For each pattern the worker
checks the captured launch and the scattered output, warms up eight
times and times 41 CUDA graph replays using device events. It rejects
any byte difference between the GPU outputs. A separate CPU calculation
checks the numerical values and their destinations with a relative
tolerance of 0.00003 and an absolute tolerance of 0.0000002. A complete
panel covers 5,996,544 output values per arm and 14,760 event timings.

The [archived medians](../lab/portable_gpu/results/rtx-a6000-j8-20261222.json)
are in microseconds. Within each variant, rows follow the recorded list
of prompt sizes, then A/B/AA and B/A/AA, then distributions 0, 1 and 2.
Each row stores A, B and AA in that fixed column order. Time saved is
`1 - B / min(A, AA)`. A variant must win all 60 comparisons. The
unique winner with the greatest minimum saving advances to a local
service experiment. The 60 cases reuse a device and are not independent
estimates of an HTTP gain.

| A6000 host and driver | Variant | Faster than both controls | Median time saved | Worst case |
| --- | --- | ---: | ---: | ---: |
| EPYC 7763, 595.112.13 | share-first-k | 60/60 | 4.83% | 2.84% |
| EPYC 7763, 595.112.13 | direct-writeback | 60/60 | 2.73% | 1.05% |
| EPYC 7543, 595.112.07 | share-first-k | 57/60 | 5.06% | −0.91% |
| EPYC 7543, 595.112.07 | direct-writeback | 60/60 | 3.13% | 1.29% |

The first run nominated `share-first-k`. On the second device it lost
all three 26-row cases in the A/B/AA order. Its service trial ended
before the model download. Only `direct-writeback` remained eligible
after those 120 comparisons. On the [third A6000](../lab/portable_gpu/results/rtx-a6000-j8-repeat-20261222.json),
also with an EPYC 7543 and driver 595.112.07, the results were as follows.

| Variant | Faster than both controls | Median time saved | Worst case |
| --- | ---: | ---: | ---: |
| share-first-k | 60/60 | 5.20% | 2.86% |
| direct-writeback | 59/60 | 2.91% | −0.42% |

On the third device `direct-writeback` took 69.152 µs for distribution 0
with 26 rows in B/A/AA order. A took 68.864 µs and AA took 71.488 µs.
Both candidates thus failed the requirement to beat both controls in
every case across devices. The first saved time in 177 of 180 comparisons,
the second in 179 of 180. All four misses occurred at the same prompt
size. These data identify the shape, without establishing the cause.

## Fixed-depth experiment

The [new generator](../lab/portable_gpu/profile_fixed.py) specializes the
measured 2,048-input, 512-output Q4_K × Q8 SwiGLU operation for 256 experts.
It adds a kernel for the ten supported shapes. The 128 original SM86
code sections remain byte-identical. An empty tile returns immediately.
For a live tile, the kernel copies only valid destination IDs and uses
the synchronization already required in the first multiplication step.
The [new panel](../lab/portable_gpu/profile_repeat.py) retains every
shape and repeats both orders in three blocks, with 180 comparisons
against the stronger control. A single loss or tie vetoes the trial.

The [private experiment](../lab/portable_gpu/profile_trial.py) reads
the three prior panels and requires the new specialization to pass
a fresh test on the target device. The trial binds the generated header,
build, panel and device to the experiment. Only the candidate gets the
additional CUDA function. Both controls keep the frozen G1 library.
Direct screening includes graded 2+14 and 7+9 completions. A separate
[watcher](../lab/portable_gpu/profile_watch.py) checks the library identity
and submitted launches in every mixed HTTP wave. The counter includes
graph capture and cannot count GPU replays. A pass still requires the
complete [generation checks](GENERATIONS.md#how-a-trial-is-decided) on
the same machine. The normal server never enables the experiment.

The [three-block experiment](../lab/portable_gpu/results/rtx-a6000-j8-fixed-20261222.json)
ran on one RTX A6000 with an EPYC 7543 and driver 595.112.07. Each
program started in its own process for each order and prompt size.
The 22,140 event timings cover 180 comparisons of three medians.
Every GPU result matched the original byte for byte and passed the
CPU arithmetic check. The median time saving was **19.00%** and the
smallest saving was **5.79%**. Each size below includes three blocks,
two orders and three synthetic expert distributions.

| Prompt rows | Wins | Median time saved | Smallest saving |
| ---: | ---: | ---: | ---: |
| 26 | 18/18 | 18.32% | 15.95% |
| 27 | 18/18 | 19.65% | 17.82% |
| 30 | 18/18 | 17.46% | 14.11% |
| 31 | 18/18 | 18.83% | 13.21% |
| 35 | 18/18 | 17.89% | 15.51% |
| 52 | 18/18 | 20.18% | 15.60% |
| 55 | 18/18 | 20.57% | 18.25% |
| 60 | 18/18 | 20.26% | 13.56% |
| 62 | 18/18 | 17.97% | 12.27% |
| 110 | 18/18 | 13.41% | 5.79% |

The isolated measurements use generated weights and input tensors.
They give no direct estimate of output tokens per second or first-token
latency. The separate HTTP trial uses the actual GGUF file.

## Private workflow

Use the model, bindings, CUDA toolchain and environment in the
[CUDA guide](CUDA_DREAM.md#reproduce-the-experiment) with a fresh, dedicated
build directory. The capture also needs the CUDA build of PyTorch with
Kineto and CUPTI. Set `PRIVATE` to an empty private folder. Run from the
checkout with the guide's `MODEL`, `WORK`, `IRONMULE_GGML_BINDINGS` and
`LLAMA_CPP_LIB_PATH` variables.

```bash
umask 077
export IRONMULE_GGML_REDUCTION_TRIAL=1 IRONMULE_GGML_PREFILL_BATCH=1
export IRONMULE_ARGMAX=1 IRONMULE_GGML_PACK=0
export IRONMULE_PILOT=0 IRONMULE_KG=0 IRONMULE_W4=0
export TREE="$IRONMULE_GGML_BINDINGS/vendor/llama.cpp"
python - "$TREE" "$WORK/build" "$PRIVATE/build.log" <<'PY'
from pathlib import Path
import sys
from lab.portable_gpu.reduction_build import build
tree, build_dir, log = map(Path, sys.argv[1:])
build(tree, build_dir, (256, 64), 8, log)
PY
python -m lab.portable_gpu.kernel_profile "$MODEL" "$PRIVATE/capture.zip"
sha256sum "$PRIVATE/capture.zip"
```

Record that digest independently at capture. Supply it as `PIN` for CPU
replay. The archive contains private hardware fingerprints. Keep it local.

```bash
probe=("$PRIVATE/capture.zip" "$PIN" "$PRIVATE")
python -m lab.portable_gpu.profile_dream "${probe[@]}" > "$PRIVATE/report.json"
python -m lab.portable_gpu.profile_dream "${probe[@]}" --restart > "$PRIVATE/replay.json"
cmp "$PRIVATE/report.json" "$PRIVATE/replay.json"
```

[Dream's offline report](../lab/portable_gpu/profile_dream.py) retains the
time of every symbol. Within each load it considers the unique leading
prompt kernel only if it leads on both seeds. The smaller of those two
shares contributes to its priority. Average over all six loads, with zero
contribution where the leader changes. A tie or no stable leader produces
no nomination. The score ranks investigations. It cannot predict speedup.
The report is stored separately in the experience journal. Restart rereads
the original evidence and requires an identical local checkpoint.

## Isolating a supported kernel

The [MMQ experiment](../lab/portable_gpu/profile_mmq.py) recognizes only
the fused Q4_K × Q8 specialization with tile width 8 or 16 and the expected
launch geometry. The profiler selects the specialization. The two source transformations are fixed
in the generator. No trace text or external
model output can enter a compiler command.

Both experiments skip initializing a shared identity table when the
expert routing map replaces it. One shares the first K-loop barrier with
the destination table, retaining the zero-K barrier. The other reads the
destination directly at write-back for each live column. The arithmetic,
shared offsets and launch geometry stay fixed. Dense inputs and Stream-K
keep their original paths.

Use a new output directory. Tile 16 also needs the existing private
[expert routing fixture](SYNTHESIS.md#from-expert-routing-traces-to-an-input-processing-proposal)
in `ROUTES`. Omit the routes argument for tile 8.

```bash
python -m lab.portable_gpu.profile_mmq "${probe[@]}" "$TREE" "$PRIVATE/proposals" --routes "$ROUTES"
```

By default NVCC builds the stock and both generated specializations and
links three isolated workers. The check compares the actual SM86 code
sections, verifies that only the target changed, and checks scalar packed
references against independent arithmetic. The CPU reference never runs
the generated GPU code. An explicit `--device` in a dedicated A6000 lab
adds comparisons in orders A/B/AA and B/A/AA. Each of three input patterns
has eight warmups and 41 timed graph replays per arm. The harness checks
the captured kernel, launch dimensions, poisoned output and numerical
agreement. A candidate needs lower median time than both controls on
every pattern in both orders. Only a unique best worst-case gain can
nominate it for further testing. Neither path can enable the code in the
server. A serving change still requires a fresh G1 comparison and all
independent HTTP, correctness, TTFT and throughput checks against G1.

## Does the trained ranking beat random search?

The [aggregate results](../lab/portable_gpu/results/rtx-a6000-search-replay.json)
come from a [retrospective comparison](../lab/portable_gpu/heldout_search.py) using
the [pinned training split](SYNTHESIS.md) and archived isolated reduction
measurements. It compares equal counts of candidate evaluations. The
archive lacks the complete GPU time and cost of each alternative.

```bash
python -m lab.portable_gpu.heldout_search --root "$ROOT" --index "$INDEX" --sha256 "$DIGEST"
```

Eight devices supplied the training data. The three evaluation devices
were excluded from fitting, although their measurements had been seen
during development. All 17 ranks matched an ordering by historical mean
log time. Averaging the fitted predictions over the original training
devices cancels the device-specific correction. With one alternative the
ranked search reduced isolated time by 0.75%, versus 1.06% for an exact
uniform draw from the nine eligible shapes. At two alternatives the
figures were 2.22% and 1.58%. These geometric averages include unchanged
rows and the three later timing grids on each test device. The result
does not establish an advantage on a new card at equal GPU cost.

## Two specializations in one private build

The fixed-depth J8 function covers the ten observed mixed prompt sizes.
Paired copy requests have 149 tokens each. The combined build uses a
second specialization for their 298 rows, with 2,384 routed destinations,
a 405 × 8 grid and the original J16 tile. The build comparison requires
all 128 original SM86 code sections to match and both additional sections
to match their respective isolated builds. All other shapes keep the
upstream dispatch.

Each device must repeat the J8 screen and pass all 180 comparisons. The
J16 screen then adds 18 comparisons on the same device, with three
synthetic routing patterns, two orders and three blocks. Both screens
verify all output bytes against stock and check arithmetic and scatter
against the CPU reference. Only then can a fresh service trial begin.
The original and G1 controls must lack both new symbols. Each candidate
must submit J8 in every mixed wave, and J16 in the copy waves with
grouped prompts. The host counters include graph recording and exclude
graph replays.

Direct search now measures each request from its own admission, separately
for the initial and joining groups of 2+14 and 7+9. The ranking includes
the slowest request in each group and the full wave duration. A candidate
using an unordered burst with no gather delay can prefill available pairs
from a mixed prefix of six to eight short requests. It keeps the other
slots for the next ordinary admission, then sorts the remaining requests
together with any newcomers. One such deferral is allowed per engine run.
The watcher checks the counter against the arrival events, actual lengths
and grouped rows. A zero count provides no evidence of a deferral.
No search score can grant a promotion.

The previous 35B service run illustrates the motivation. In the second
order of candidate 2, the 16 mixed requests arrived as 7+9. The candidate
formed four pairs covering 344 prompt rows. Both controls formed six
pairs covering 458. The missing rows correspond to one pair of length 26
and one of length 31. The CPU scheduler test reproduces this difference
with synthetic jobs. It cannot measure GPU time.

### Isolated results on a fifth A6000

On 22 December 2026 a separate RTX A6000 host with a Xeon Gold 6342
and driver 595.112.07 ran both panels. The [median timings](../lab/portable_gpu/results/rtx-a6000-dual-20261222.json)
include both controls for each order. The [earlier mixed arrival counts](../lab/portable_gpu/results/rtx-a6000-dual-arrivals-20261222.json)
support the 7+9 test case above.

| Tile and prompt rows | Wins against both controls | Median kernel time saved | Smallest saving |
| --- | ---: | ---: | ---: |
| J8, ten sizes | 180/180 | 17.75% | 2.84% |
| J16, 298 rows | 18/18 | 0.58% | 0.44% |

All outputs passed the arithmetic and scatter checks. J16's margin was
under one percent. Neither panel measures HTTP throughput or latency.

### Dense decode at low concurrency

The six 35B service trials above G1 lost copy throughput with two clients
in 10 of 12 measurement orders. Each trial lost in at least one order.
The [target selector](../lab/portable_gpu/profile_dense_target.py)
checks the two service records and replays the pinned 21 December capture.
Its leading dense Q8_0 matrix-vector kernel ran with multiple grid sizes.
The following shares use summed CUDA kernel time in the first eight
pure decode calls per wave. They exclude prefill and HTTP queuing.

| Copy clients | Leading kernel, both seeds | 4096-block grid alone |
| --- | ---: | ---: |
| 2 | 36.58% / 36.81% | 14.15% / 14.25% |
| 4 | 28.88% / 28.71% | 11.13% / 11.05% |

That grid used 32 × 4 threads and launched 40 times per decode call.
The pinned model header lists 30 QKV and 10 Q matrices of size 2048 × 8192
in Q8_0. The capture cannot identify exact memory strides. The isolated
test covers contiguous synthetic matrices at this shape and widths 2–4.
Width 3 checks the intermediate case. No model weights enter the test.

The [generator](../lab/portable_gpu/profile_dense.py) distributes the
final sums between warps while preserving addition order in `warp-owner`.
In `aligned-pair` it combines aligned reads from adjacent 34-byte blocks.
NVCC 12.8.93 preserved all 317 original SM86 code sections in each build.
All nine isolated kernel bodies matched their full builds without spills.

The [panel](../lab/portable_gpu/profile_dense_panel.py) used three seeds,
three blocks and both orders (A/B/AA and B/A/AA) for each width and
variant. Each of the 324 processes ran eight warmups and 41 timed
CUDA graph replays. The 221,184 float32 outputs per arm across the nine
inputs matched the independent CPU reference bit for bit. Every saving
is one minus the candidate median divided by the faster control median.
Negative values indicate extra time.

| Variant | Wins | Ties | Losses | Median saving | Width 2 | Width 3 | Width 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| warp-owner | 17 | 10 | 27 | -0.054% | +0.109% | -0.108% | -0.215% |
| aligned-pair | 13 | 8 | 33 | -0.109% | -0.109% | +0.054% | -0.323% |

The predeclared rule required 54 wins and a median saving above 2%
at every width. Neither variant qualified. The [full comparison table](../lab/portable_gpu/results/rtx-a6000-dense-20261222.json)
includes the three unrounded medians in microseconds for every comparison.
These small differences do not establish a service regression or a gain.

## Shorter prompts in the last mixed pair

In six rejected successors the longer of two requests got its first token
earlier in [all twelve measured orders](../lab/portable_gpu/results/rtx-a6000-short-history-20261222.json).
The median time to first token (TTFT) of that pair was worse than the
stronger G1 control in each order. The queue already sorted by length.
The engine held the 26-token prefill for the final native call while it
ran the 55-token prefill separately.

### What changes in the candidate

The controller checks the archived evidence before enabling the experiment.
A candidate with two eligible cold requests, no active users and unequal
prompt lengths from 2 through 64 tokens can run the short prefill immediately.
It keeps the stream assignments, token positions and native shapes. The
rule introduces no extra waiting window. Equal-length prompts keep their
paired execution. The original, G1 and the default server stay unchanged.

Direct probes measure first token and completion separately for each request.
The ranking also accounts for two-client copy cost, 2+14 and 7+9 arrivals.
The probe uses the same tasks as the final mixed pair. Its timing informs
selection and supplies no independent evidence of generalization.

The HTTP watcher requires the new path to fire exactly once in the last
pair, with 26 answered first, a strictly lower median TTFT and a maximum
TTFT no higher than the better control in each order. A median over two
requests is their arithmetic mean. This permits one request to wait
longer, so we publish both individual times. The 18-task mixed comparison,
copy checks at every concurrency, learned threshold and matching answers
are still required. Each full trial covers 636 answers across six arms.

### Qualification before serving

Two separate RTX A6000 allocations used a Xeon Gold 6342 host and driver
595.112.07. Each [isolated panel](../lab/portable_gpu/results/rtx-a6000-short-20261222.json)
compares synthetic inputs against the faster of two stock timings.
Percentages are median reductions in kernel time.

| Run | J8, 180 comparisons | 26 rows | 55 rows | J16, 18 comparisons |
| --- | ---: | ---: | ---: | ---: |
| V27 | 19.14% | 19.01% | 22.08% | 1.25% |
| V28 | 19.10% | 18.18% | 21.26% | 1.24% |

V27 stopped before the model download because the local J16 host reference
was missing. Its captured output passed replay after restoring the pinned
reference. V28 first checked all host files and replayed the prior archives,
then repeated both panels on the serving GPU. Both kernels beat both controls
in every isolated comparison. These kernels already existed. This experiment
changes when the engine runs them.

### Final mixed pair on the 35B service

Each row shows the candidate followed by the stronger fresh G1
measurement for each metric. The two controls need not be the same arm.
Times are milliseconds from the HTTP client. Throughput covers all
18 mixed tasks and is measured in output tokens per second.

| Trial | Order | 26 TTFT | 55 TTFT | Pair median | Pair maximum | Mixed tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | A/B/AA | 33.09 / 66.25 | 66.11 / 41.17 | 49.60 / 53.71 | 66.11 / 66.25 | 106.07 / 110.40 |
| 1 | B/A/AA | 33.16 / 67.53 | 66.31 / 42.29 | 49.74 / 54.91 | 66.31 / 67.53 | 108.24 / 106.72 |
| 2 | A/B/AA | 34.48 / 66.87 | 67.33 / 42.35 | 50.91 / 54.65 | 67.33 / 66.87 | 106.27 / 114.18 |
| 2 | B/A/AA | 36.74 / 68.06 | 73.39 / 43.52 | 55.07 / 55.79 | 73.39 / 68.06 | 100.79 / 106.85 |
| 3 | A/B/AA | 34.67 / 67.85 | 68.51 / 43.31 | 51.59 / 55.58 | 68.51 / 67.85 | 107.82 / 108.80 |
| 3 | B/A/AA | 35.73 / 67.42 | 68.57 / 43.10 | 52.15 / 55.26 | 68.57 / 67.42 | 111.39 / 111.43 |

The [service record](../lab/portable_gpu/results/rtx-a6000-short-35b-20261222.json)
includes all proposals that reached HTTP, their direct probes, both controls,
activation counts and veto reasons. None qualified. The 26-token request
started earlier in all six orders and the 55-token request waited longer in
all six. Only trial 1 satisfied both pair-level timing requirements in both
orders. Its two-client copy throughput fell 1.82% and 0.04%.

The [per-wave counters](../lab/portable_gpu/results/rtx-a6000-short-waves-20261222.json)
show fewer than the theoretical number of equal-length prefill pairs in
17 of 24 four-client and 22 of 24 eight-client candidate waves. Some
requests arrived after work began. These counts describe the opportunity
if all requests were present together. They cannot establish that waiting
would help. Even when all two-client prompts paired in trial 2, both
orders lost throughput. Scheduling alone has yet to resolve that loss.

## Notification before the first response

V29 tested a candidate-only wakeup on the existing FIFO. While waiting
for the first response from the model worker, a nonblocking pipe signals
a newly queued request. The original 2 ms timer, cancellation checks and
queue ordering remain in place. A signal earns credit only when it leads
to a successful join before the first frame and the member is served.

The controller read V28's incomplete pair counts and calculated the worst
observed loss for each tested stripe, packing and burst combination. It
used two-client and mixed throughput, mixed median TTFT and the last
pair's maximum TTFT. This penalty loses weight with repeated local
samples. Direct probes do not see the HTTP queue. The service watcher
required evidence of joins through this path with four or eight users and
in the mixed group of sixteen, in both orders.

The [fresh CUDA checks](../lab/portable_gpu/results/rtx-a6000-wake-20261222.json)
passed 180/180 and 18/18 with median kernel-time savings of 18.95% and
1.23%. A separate Linux pipe test with synthetic arrivals removed a queued
item faster than both polling controls in 122 of 124 comparisons. That test
excluded inference, HTTP and the time before the initial worker command.

The [HTTP queue records](../lab/portable_gpu/results/rtx-a6000-wake-timing-20261222.json)
show why that distinction matters. In the 16-client mixed group the first
late request reached the queue 1.275–2.764 ms after the FIFO decision.
The initial worker write completed at 7.997–39.325 ms. The listener starts
after that write. None of those six groups recorded a notification-driven
join. The first arrival timestamp does not identify all later arrivals.

| Plan | Stripe | Packed | Mixed tokens/s | Stronger G1 | Wake joins across all measured waves |
| --- | ---: | --- | ---: | ---: | ---: |
| 1 | 32 | Off | 102.93 / 101.15 | 103.94 / 102.99 | 0 / 5 |
| 2 | 8 | Off | 104.58 / 105.26 | 102.52 / 102.18 | 6 / 0 |
| 3 | 8 | On | 108.46 / 104.12 | 109.41 / 104.89 | 0 / 1 |

All three selected strategies disabled burst mode. The [per-wave
counts](../lab/portable_gpu/results/rtx-a6000-wake-waves-20261222.json)
and [complete HTTP results](../lab/portable_gpu/results/rtx-a6000-wake-35b-20261222.json)
show no qualifying G2. Plan 2 increased mixed throughput in both orders
but regressed in mixed median TTFT in the second. Its first-order copy
throughput at two clients fell 0.81%. In the last mixed pair every plan
improved the median in both orders and failed the maximum in one.

## Checking the queue before sending work

In V29, 30 of 31 incompletely paired four- or eight-client copy groups had a
late request in the FIFO by the end of the first write. The same was true of
all six 16-client mixed groups. Those observations triggered V30's second
queue check immediately before the write. It takes only requests already
waiting. The original and G1 keep their prior behavior. A candidate must show
both extra pair capacity at four or eight clients and an actual pre-send
admission in the 16-client mixed group in each order. The watcher reconstructs
both from the arrival log independently of the GPU counters.

On a new RTX A6000 with an EPYC 7543, the [isolated J8 and J16 tests](../lab/portable_gpu/results/rtx-a6000-before-20261222.json)
passed 180/180 and 18/18 comparisons against both controls. Median kernel
time fell 18.88% and 1.20% on synthetic inputs. G1 then passed against the
original on Qwen3.5-35B-A3B Q4_K_M. The controller tried stripe width and
packing choices with pre-send admission and zero queue delay. The [HTTP
results](../lab/portable_gpu/results/rtx-a6000-before-35b-20261222.json)
use fresh G1 controls in A/B/AA and B/A/AA order. Deltas use the better
control for each metric. Negative time deltas mean faster delivery.

| Plan | Stripe | Packed | Mixed tokens/s | Mixed gain | 55/26 median TTFT | 55/26 maximum TTFT | Two-client copy throughput |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | Off | 107.80 / 104.35 | +1.58% / −1.25% | −7.17% / −9.08% | +0.41% / −0.09% | −0.65% / +0.37% |
| 2 | 8 | On | 107.27 / 105.24 | +3.46% / +6.47% | −3.82% / −4.41% | +3.92% / +3.02% | −0.72% / −0.72% |
| 3 | 32 | Off | 103.32 / 107.14 | −3.32% / +4.33% | −5.52% / −5.79% | +2.18% / +2.74% | −0.80% / +0.17% |

The [queue records](../lab/portable_gpu/results/rtx-a6000-before-waves-20261222.json)
show 356 admissions in 85 of 96 candidate waves. The second scan made
104 more prefix pairs possible at four and eight clients within the candidate
runs. Actual worker counters showed 138 of 144 possible pairs, versus 122
for the better-paired control of each order. These comparisons vary other
settings too. They cannot isolate the speed contribution of the scan.

All six candidate comparisons increased throughput at four, eight and
sixteen clients. At two clients throughput fell in four. Aggregate copy
gains of 2.11–3.69% also missed the learned thresholds of 5.15%, 5.48%
and 5.72% after a noisy original control. All 2,544 responses passed the
answer checks. No plan qualified as G2. There is no matched vLLM reference.

## Testing an equal prefix on unequal prompts

[The offline controller](../lab/portable_gpu/profile_overlap.py) checks the
three study digests. Across nine plans the 26-token prompt received its
first token earlier in all 18 orders and the 55-token prompt later in all
18. The maximum increased in 12. Five plans beat both direct controls on
maximum TTFT in both direct repeats. All five missed the HTTP maximum in at
least one order. A direct win cannot replace the HTTP tests.

The next experiment submits two separate 26-token prefixes in one native
call. It requests logits only for the complete short prompt, then resumes
the longer prompt at position 26 for 29 more tokens. The streams share
neither KV state nor tokens. [Qwen3.5-0.8B on CPU](../lab/portable_gpu/results/overlap-cpu-20261222.json)
returned identical greedy continuations through EOS with both sequential
orders for both seeds, with correct answers. Use an empty output path
with the pinned reference model and GGML bindings to reproduce it.

```bash
IRONMULE_GGML_GPU_LAYERS=0 python -m lab.portable_gpu.profile_overlap "$CPU_GGUF" --panel-dir "$NEW_PANEL"
```

The generated files extend the J8 check to 11 sizes including the new
29-row suffix. In a separate build, NVCC 12.8 cross-compiled both arms for
SM86. Each matched the CPU oracle over 6,352,896 host values. The ten prior
fixtures and device kernel code digests stayed unchanged. The dispatch
guard and build digest changed. The new shape still needs 198/198 isolated
device wins on the full panel, the paired J16 check and a fresh 35B service
qualification. Neither the CPU probe nor the new build ran in V30 or in
the public server.

### Checking the 55/26 worker before a new device study

The private worker can opt into this split for exactly two fresh requests
on an idle 16-stream context. It writes the two prefixes to different KV
slots. Row 25 supplies the short answer and row 28 of the second call
supplies the long answer. Cancellation or a fallback to full logits
earns no prefix credit. A separate counter tracks completed prefix pairs.
The installed serving path keeps this experiment off.

The private `j8-j16-prefix-v1` protocol keeps the short-first rule and the
pre-send queue checks. The controller nominates it only when the three
pinned histories reproduce the shorter-request gain and longer-request
loss. A private trial sets `IRONMULE_PROFILE_PREFIX=paired-prefix-v1` in
addition to the pre-send and short-first settings. The controller checks
the four imported source files against the hashes of the extended build.
The ten historical sizes retain their own comparison set. A prior receipt
cannot qualify the extended panel.

Both staggered probes must leave the prefix count at zero. Each direct
candidate sample and its confirmation must then record one completed
split, 78 J8 submissions and zero J16 submissions. The G1 samples carry
no such receipt. In the independent HTTP replay, the candidate worker
must increment both `profile_pair_prefix` and `profile_pair_short` once
in the final 55/26 wave of each order. The 78 J8 submissions alone are
ambiguous because the serial path can also issue them. Earlier prefix
activity, incomplete compact selection, a fallback or a control carrying
candidate telemetry disqualifies the run. The existing per-load performance,
answer quality, FIFO and learned gain checks still apply.

Activation and each subsequent restart recheck the selected worker before
serving. The two 149-token copies establish the J16 baseline. Two further
untimed HTTP pairs use the 55/26 tails of seeds 44021 and 44117. Each
pair must add exactly one completed split, one short-first step, 78 J8
submissions and no J16 submissions or regroups. The journal stores all six
answers, initial and per-wave worker identities, usage and FIFO events.
Replay regrades these answers against the fixed tasks and reconciles the
last reading with the startup snapshot. A failed trial stays uncommitted.
A failed restart withdraws the child and checks its parent. G1 keeps its
original two-copy startup check. Startup adds no samples to the timed run.

With the same bindings and reference model, run the worker checks and
generate a separate build directory with the extended panel and binding.
Set `IRONMULE_TEST_MODERN_LLAMA_SOURCE` to the pinned llama.cpp checkout
for the interrupted-build tests.

```bash
IRONMULE_GGML_GPU_LAYERS=0 IRONMULE_TEST_PREFIX_GGUF="$CPU_GGUF" \
  python -m pytest tests/engine/test_profile_{prefix_worker,prefix_restart,binding}.py
IRONMULE_GGML_GPU_LAYERS=0 python -m lab.portable_gpu.profile_overlap \
  "$CPU_GGUF" --binding-dir "$NEW_OVERLAY"
```

The native CPU test allows paired admission in the fixture and uses real
full logits. It compares all tokens through EOS with the archived reference
for both seeds in both arrival orders, then checks that the slots are free.
The tests for compact GPU reductions use a stub. The optional overlay pins
the new J8 and combined headers and accepts the previous combined unit only
for recovery. It grants no serving approval. A new study still needs all
198 J8 and 18 J16 device wins, independent proof of the split in the worker
and both fresh G1 controls in both HTTP orders.
