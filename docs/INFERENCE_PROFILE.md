# Inference path and profiling limits

This inventory covers the streaming GGUF batch path and the V335 CPU study. The
local CPU engine, the full HTTP service and a GPU kernel capture expose
different intervals. No existing trace joins all three on the target GPU.

## From receipt to last content

| Boundary | Code and work |
| --- | --- |
| HTTP | [http_server.py](../ironmule_product/http_server.py) accepts connections, checks authentication and payloads, then dispatches JSON or streaming completions. |
| Admission | [service.py](../ironmule_product/service.py) validates the model, bounds the pending queue plus carry, selects sessions, checks deadlines and dispatches batches. |
| Process boundary | [backend.py](../ironmule_product/backend.py) sends the initial command and later joins. The persistent [worker](../ironmule_product/worker.py) reads commands asynchronously, renders chat templates and tokenizes prompts. A successful write can precede worker readiness. |
| Engine | [ggml_bridge.py](../ironmule_product/ggml_bridge.py) creates jobs. [GgmlEngine.run](../ironmule/ggml_engine.py) admits work, assigns sequence slots and processes eligible prompt groups before successive decode steps. |
| Native call | The bridge to llama.cpp packs tokens, positions, sequence IDs and output flags. `_decode_batch` invokes the backend and selects tokens via compact argmax or a host logits fallback. |
| Delivery | The worker detokenizes through a reusable pool, emits frames and reports completion. The service validates returned events. The HTTP handler writes content and terminates the stream. |

## How to account for elapsed time

Use a monotonic clock shared by host processes. Record each request's
actual release, queue entry, dispatch, worker receipt, admission, first
pick, first nonempty client content, last content and stream completion.
Keep engine first pick and client TTFT separate. Measure delayed arrivals
from release and also report the whole wave from its original start.

For one request, partition its timeline at the observed boundaries.
Intersect queue or slot waits with other jobs' work to explain delays.
Never add that other work again. Count a batch once toward wave time.
For the mixed HTTP protocol use the sum of the two wave maxima and the
actual output count. Recompute the critical request after any change.

Subtract the union of child intervals when reporting exclusive parent
time. The existing grouped prefill observer starts after row construction.
A timer on `_decode_batch` alone misses packing. Nested thread CPU times
measure resource consumption and may exceed wall time. GPU events require
aligned host markers. Report overlapping streams once and preserve unknown
gaps. Separate tracing cost with unchanged controls and compare actual
slot, route, token and stop receipts before interpreting time differences.

## What prior measurements constrain

The [0.8B experiment](HYBRID_STUDY.md#does-reducing-decode-work-help-the-first-token)
recomputes each latency statistic from the request intervals after
removing a class of work. The candidate kept all 14 first-token losses
on its second panel even with zero decode cost. Keep this bound specific
to that CPU, model, intervention and measured batch structure.

- [Two CPU HTTP streams](LAB.md#2026-12-26--two-http-streams-from-arrival-to-completion)
  on Qwen3.5-0.8B Q4_K_M showed a median service queue wait of 0.189 ms
  for the 26-token prompt. Processing the 55-token prompt overlapped
  65.68% of its time to first content in the median. Four mixed traces
  used an in-process adapter that omitted the worker pipe.
- [The separate pipe test](LAB.md#2026-12-26--when-the-second-command-is-ready)
  recovered four missed 149-token pairs using extra polls. Each leader
  waited longer than both controls. HTTP and return serialization were
  outside the test. The gap cannot be assigned to the Python GIL.
- [V104](LAB.md#2026-12-26--who-waits-after-a-delayed-admission) isolated
  ordering on a four-block CPU excerpt with ten initial jobs and six
  arrivals. The pair took 662.70 ms in the median of eight controls.
  Reordering postponed both long prompts. The fixed-duration bound
  excludes overlap, changes to the underlying work and HTTP.
- [The A6000 sweep](../lab/portable_gpu/dream_coupled_gpu.py) on
  Qwen3.5-35B-A3B Q4_K_M covered 369,399 events in 152 calls. Of
  4,552.691 ms inside markers, 3,801.312 ms had kernel coverage.
  Across four 110-row mixed prompt calls, Q4_K and Q5_K matrix kernels
  occupied 59.450 and 30.189 ms exclusively in 196.698 ms of markers.
  Eliminating both costs entirely could remove at most 45.57% of those
  intervals with all other work fixed. A 20% reduction in both would
  remove at most 9.11% under the same assumption. These are arithmetic
  bounds for that capture. It lacks inter-call and HTTP time.
- [Mixed service constraints](LAB.md#2026-12-26--which-mixed-intervals-must-move-together)
  left 46 of 48 complete historical attempts blocked when only the final
  55/26 pair could change. This differs from a 55/55 prefill in a group.
  [V67](LAB.md#2026-12-26--g1-veto-at-two-clients) failed G1 at two
  parallel 149-token requests despite 636 correct answers.

## Cold engine calls with two workers

The [V330–335 transfer](LAB.md#2026-12-28--from-one-matrix-to-two-replies)
starts with prepared token IDs and ends when the engine returns. On a
four-block CPU excerpt with two simultaneous 55-token requests, the
candidate spent 80.87% of its aggregate wall interval in prefill outside
the selected expert multiplications, 7.81% inside them, 10.71% in decode,
0.52% in explicit probes and 0.09% between calls. This partition uses the
24 candidate observations against the previous grouped implementation.
Setup and token preparation precede this window. Internal barriers and
waiting can occur within the observed intervals.

For each operator the measured wall contribution is the union of both
workers' active intervals. Keep the intersection once and exclude gaps
when neither was active. Thread and process CPU time are separate totals.
For each request, credit only operations that finished before its own
first token. Slot IDs differ from arrival order when lengths differ.
Neither uncovered wall time nor time outside the six multiplications
identifies an interpreter bottleneck.

The [V336–339 census](LAB.md#2026-12-28--what-else-runs-before-the-first-token)
records 227 computed graph nodes per native call on this exact model
excerpt. Both workers record the node number, fusion count, matrix
shape, branch taken, thread CPU and wall intervals before the next
node barrier. Internal waits can lie inside the interval. Nonoverlapping
gaps remain in a native residual. The calling thread's CPU clock wraps
the native call and overlaps the graph clocks. Never add it to them.

For each Q5_K down projection, partition both workers' expert intervals
at every endpoint. Assign a span to the short path, the tiled path
or simultaneous use of both. Count each instant once inside the parent.
Time outside these child intervals stays in that parent. Every active
expert must have a consistent index and membership on both workers.
Check the full assignment count, observed dispatch and fallback row
coverage. Compare all routing signatures with the separately checked
binary before using the release clocks.

## Testing a reduction in a measured share

The [V345 transfer](LAB.md#2026-12-28--from-dense-integer-arithmetic-to-first-tokens)
starts the clock with prepared IDs and charges both workers, packing,
dispatch, output validation and the second token to the engine wave.
Use primary controls with the hook off to estimate the full effect.
Use separate matched controls to time the original arithmetic. The
instrumented interval begins at the first worker arrival and ends when
the later computation finishes. Count barriers and simultaneous work
once. Bound each client's benefit by the intervals completed before
its own delivery event. Use the same control index when decomposing
a wall delta. Choosing faster parts from different controls breaks
the sum. Recompute the median and p95 from the altered slot times
in fixed-clock projections. Keep these projections separate from trials.

The 55-token pair forecast used the 23.29% observed engine share and
the isolated 29.41% reduction. The predicted 6.85% and measured 7.62%
median engine savings differ by 0.77 percentage points. The last first
token improved in every primary triple. A slower decode and more time
in validation coincided with one completion regression. Neither the
forecast nor the reduced median grants approval.

## From CPU charge to loss of a paired projection

The two smaller projections used 19.89% of the wall time of
the six reports for 55+55 in V375. At the individual client boundary
they accounted for 22.40% of time to the first token in the median
of twelve observations. Halving both at constant other time would
save 11.20% at this second boundary. A change to one operator
has a smaller opportunity. For 4096 to 2048 only, multiplying the
11.43% whole-wave share by the measured 29.34%
isolated saving at 110 gives 3.35%
conditional whole-wave saving. No service effect was measured.

Keep interval endpoints on the same host clock. For each of two
workers, bound CPU charge inside the operator by subtracting at most
the bracket outside the body. Under a thread clock rate from zero
to one, half the sum of those charges is the ideal duration at equal
work distribution. The nonnegative remainder to measured wall time
includes preparation, uneven work and waits. Keep doubled integer
nanoseconds. Compare to the lower-wall control, subtract opposite
interval endpoints and track both signs. The independent lower bound
for an unchanged assignment uses the slower worker. It is a necessary
test and provides no scheduling guarantee.

[Matched inputs and vetoes](LAB.md#where-the-operator-lost)

## First-token paths for individual clients

[The V375 reanalysis](LAB.md#whose-work-precedes-the-first-token)
partitions 28 previously instrumented waves into native operations,
coordination and work outside each graph. Duration runs from prepared
IDs to engine return. For each client there is also a separate timeline
from wave start through earlier work, its own prefill, first delivery
and the rest of the response. Two clients can share a prefill and both
wait for it. Never add their elapsed waits to the machine budget.
Keep thread CPU, worker overlap and enclosing wall separate. An observed
gap before prefill may be useful work for another request. Those traces
exclude HTTP, rendering, tokenization and any queue before the engine.
The uninstrumented control is the reference for service timing.

## Matrix clocks and first delivery

[V360–366](LAB.md#2026-12-28--two-more-projections-before-the-first-token) uses
three levels of clock. The operator wall runs from the first worker
entering the operation to the last worker finishing. Count overlapping
worker intervals once. The full invocation also includes reference
checks and the calling interface. Sum the full invocations across
layers, both orders and both controls to charge a search decision.
The engine clock includes additional operations and barriers.
A faster isolated layer is insufficient evidence for earlier delivery.
Keep upper bounds and forecasts tied to the exact earlier profile.

## Measuring two changed operations

[V355](LAB.md#2026-12-28--combining-dense-and-expert-projections)
uses a common parent with both additions off, dense alone, expert
alone and matched observers running the original arithmetic. Compare
the joint candidate directly with every one of these controls in
both orders. Use only the observer comparison for a component
breakdown. Block intervals, wrapper checks, other native work, decode
and outer processing must reconstruct the same paired wall delta.
A fixed-clock intervention on prefill can affect delivery only after
the intervention. A shorter second-token decode cannot change the
first-token time. Rebuild all percentiles from the slot times at
each proposed fraction of saved time. Report the resulting necessary
change separately from any measured improvement.

For each fixed input, cycle and direction the interval for the
interaction covers every combination of measured joint, dense-only,
expert-only and parent costs. A range crossing zero leaves the
direction unresolved. Each call checks outputs and traces real
execution. Enabling both observers adds costs. Timings are local
to a two-thread CPU and a four-block excerpt.

## Measuring row assignment

[V396](LAB.md#letting-workers-claim-more-rows) tracks disjoint row
masks, two worker lifetimes and their CPU charges. Reconstruct the
union of their intervals as time with both workers, time with one
and the rest of the outer call. Total CPU can exceed elapsed time.
A smaller gap between worker completions can coincide with a slower
operation. Keep wall, CPU, assignment, and the final gap separately.

Use the same layer, inputs, direction, row grain and arithmetic
when matching a pull loop to a static loop. Compare each to its
own faster control before taking their difference. Do not assign
all of the change to redistribution. Atomic claims, contention,
locality, worker scheduling and control drift can all contribute.
The optimistic bound from the earlier two projections uses their
joint 19.89% share in the measured cold pair. Halving both at
constant other time could save 9.95% of that wall interval.
Remeasure the actual request path to determine any TTFT effect.

## Measuring staggered arrivals

The [V402 control](LAB.md#separating-waiting-from-work) records readiness,
admission polls, native entry and exit, wrapper time, observation, callbacks,
first and second delivery. Prepared IDs define the start of the initial wave.
A later cohort becomes eligible after the declared wall-clock offset.
Each client owns an interval from availability to its final delivery. During
the wait, count only the intersection of its interval with earlier native calls.
The same call can occupy several waiting clients. Add it once to wave time.
Keep process CPU time separate because workers can overlap.
The measured interval excludes tokenization, loading, HTTP, IPC and startup.

Across 120 measured waves the wall ledger covered 255.161 s.
Native prefill took 228.319 s and decode 24.602 s. The remaining 2.240 s
include wrapper and observer cost, callbacks and an unclassified residual.
Process CPU time was 509.029 s. There is no direct GIL or GPU attribution.
For the slowest first delivery the median share occupied by earlier native
work was 0% on the equal 55 pair, 63.831% on 55 then 26, 35.263% on four
and 94.087% on the immediate mixed sixteen. Removing all non-native work
at fixed ordering could shorten the worst 55-pair wait by at most 0.518%
at the observed median. Halving its own native prefill in the same arithmetic
model gives 49.741%. Those bounds could change if order changes. They
are sensitivity estimates and grant no performance credit.

## Numerical checks before changing a batch

When an otherwise matching input differs, cross the membership of
the prompt group with the decode split at a fixed slot. Also hold
membership fixed and change only the preparation of the neighbor.
Restore every baseline, compare per-step vectors as well as tokens,
and keep an unchanged engine as a separate reference. An instrumented
replay cannot be used to claim a speedup.

In the [CPU crossover](LAB.md#one-request-two-answers), the leading
two scores at the second step were separated by only 0.001072
(joint) and 0.001410 (alone) with a 16-way decode. The choices flipped
under grouping. The maximum absolute change to that client's second
vector from splitting decode alone was about 0.00000286. That change
did not flip a choice here. This observation defines no tolerance.

## Bounding the value of a matrix change

In the archived 55 + 55 trace, Q4 matrix events accounted for
178,307,176 of 588,798,118 ns in 12 marked intervals. Count each
nanosecond in just one category. Even eliminating the entire Q4
category could remove at most 30.28% of this observed interval if
the rest were unchanged. This ceiling covers many kernels. The share
using the proposed fused J=8 path is unknown. Its overlap with the
critical path from HTTP admission to the first token is also unknown.

For a new experiment, record an actual dispatch counter for each
image, the logical shape and the time on the request's critical path.
Measure an uninstrumented control as well. A count of instructions
in a loop, extra bank rounds under an address model and the size of
a register file cannot fill in missing time. Keep these out of the
latency and throughput records. See [the offline experiment](LAB.md#moving-q4-coefficients).

## Separating a local saving from an engine loss

The [V428 study](LAB.md#reusing-equal-input-rows) starts with frozen
input IDs and ends at the last delivery from four real blocks and their
complete output head. It excludes tokenization, HTTP, most of the model
and queue admission. An outer clock through collection is a separate
veto against deferring work. Per-worker CPU is a resource counter. Neither
quantity is added to engine wall time.

Match a prefill envelope to each first token that follows it. A later
prefill cannot rescue an earlier missed deadline. Every completion sees
all prefills. Split only the measured worker envelopes into the first
dense projection, later dense calls, measured small expert calls and
the parent operations. Charge each elapsed interval once, retain gaps
and all other work and preserve CPU separately. For each comparison
find the greatest required reduction across **all** slot deadlines,
engine, prefill, outer and CPU clocks. Round strictly upward in parts
per million. Recompute the median, p95 and maximum checks independently.
A tie still fails.

The first component beat both incremental controls in
89 of 96 directions. In
38 of those comparisons the wall
clock still missed. Compare the signed component change and remainder
against the **same** faster whole-window control. A negative remainder
is not evidence of its cause.

The diagnostic below counts directions that still miss a deadline if
one named component takes zero time and all other costs stay fixed.
Each split has 288 directions. The last two columns count windows that
already met all clocks. A mechanically inert path still fails its own
check. A zero-cost bound is an accounting limit.

| Work removed | Selection still misses | Holdout still misses | Selection already clear | Holdout already clear |
| --- | ---: | ---: | ---: | ---: |
| initial | 53 | 42 | 198 | 205 |
| dense | 19 | 10 | 198 | 205 |
| sparse | 24 | 20 | 198 | 205 |
| parent | 18 | 12 | 198 | 205 |
| initial+dense+sparse+parent | 2 | 1 | 198 | 205 |

In the 18 comparisons with V355 for the three equal 55 pairs, B spent
50.141% of aggregate engine **wall** time inside native prefill and outside
the four operator envelopes. The envelopes cover the first projection
(2.189%), the later dense operations (14.056%), measured small experts
(10.074%) and previous grouped operations (10.358%). The wrapper around
native prefill accounts for 0.058%. Decode accounts for 12.427%, internal
checks for 0.585% and the outer gaps for 0.112%. This is the disjoint
breakdown of B. Differences from the controls require paired clocks.
No attribution to Python waiting, synchronization or bandwidth follows
from the unexplained native share. See `series429.z`, `partitions[1]`,
cases 0, 6, 14 and control `both`.

The selection used eight tasks. The frozen choice was `dense` and
the largest individual exposure was `dense`.
The action was `localize_only`. No timing label from the
eight held-out tasks informed that choice. Unexplained losses remain
open. Measurements on other hardware need their own clocks and evidence.

## Which expert calls a change can reach

V437 rechecks 76 prefill markers from two archived V77 seeds. The markers
span 2952.986 ms. A width-eight Q4_K up/gate kernel can touch
at most 70 markers, with 736.620 ms of matching operation time. The
remaining six markers have width sixteen and 122.644 ms of Q4_K work.
The sum covers 29.10% of the pooled marker intervals. At least
27.03% of each interval is in this pair of families. These are execution
opportunities under complete replacement and zero added work. Dispatch
eligibility, interference, overlap, and the request critical path can
all reduce the actual benefit. A prefill marker excludes time in the
queue and can be shared by several requests. Never add its time once
per client, or mix these clocks with the later CPU operator windows.

For the twelve 110-token prefills, there are two output positions,
no concurrent decode, and only 55 + 55 among the prompt lengths can
produce that sum. The six 298-token markers similarly identify 149 + 149.
The reader rejects ambiguous decompositions. Of 588.798 ms in the smaller
pairs, 178.307 ms (30.28%) belong to the width-eight Q4 family.
Halving that component in isolation would take at most
15.14% off the total marker time with everything else fixed.
No halving has been observed. Neither the 26-token tail nor all HTTP
requests are represented by this subset.

Both archived seeds separately favor Q4 and Q5 at width eight for the
largest aggregate time covered by two specializations. To include every
marker they instead favor both Q4 widths. V438 keeps a separate J16
experiment to avoid leaving an entire shape unobserved. The split is
retrospective and cannot serve as new confirmation data.

## What a GPU instruction window can establish

In the [staging experiment](LAB.md#overlapping-the-next-expert-tile) a
window starts when a CTA commits a group of shared copies and ends when
it waits on the group. Count the intervening dot products and fused
operations. A 7/8 opportunity means the first transfer has no preceding
tile and the remaining seven have one. It says nothing about nanoseconds.
The first fill and last drain remain in every comparison. The header load
is separate from the copy group. Its position relative to the wait changes
on three builds.

For the repeated 55-pairs the old Q4 work accounts for 178.307176 ms
in 588.798118 ms of prefill markers. Even eliminating the entire work
could save at most 30.2833% of those intervals under fixed surroundings
and no interference. The share of non-overlapping stalls inside that
work is unknown. A launch trace, eligibility on the exact shapes and
device timing are needed. Do not assign this percentage to end-to-end
latency, tokens per second or CPU timing.

## Timing two graph workers

Start with prepared token IDs at engine entry. For every returned slot
retain its first and second delivery. The caller checks all output logits
inside this interval. In the [V453 study](LAB.md#following-both-cpu-workers)
the 150.344709 seconds of traced engine time comprised
133.278616 seconds in prefill, 15.752376 seconds
in decode and 1.313717 seconds in
other work including validation. HTTP, tokenization, arrival waits,
model loading and longer decoding are outside this clock.

For a native call, place both workers' op entries, exits and barrier
events on one monotonic clock. Cut at every edge. If one worker is
inside a node while the other waits, assign this piece once to the
node. Preserve the measured work envelopes around the four earlier
paths. Only rank observed work outside those envelopes. Keep CPU
charges on a second axis, since two simultaneous workers can use more
than one second of processor time per second elapsed. A waiting thread
may spin. Arrival at a barrier does not prove a stall on the critical
path.

In a fixed-path projection debit a slot only for prefill calls completed
by that delivery. A later group cannot accelerate an earlier first token.
Halve or remove the selected work, retain every unobserved cost and
recompute median, nearest-rank p95 and maximum from the new **delivery**
times. The transfer retains quarter-nanosecond units to make median
arithmetic exact. These units do not imply subnanosecond measurement
precision. The calculation does not predict contention or new work.

## Missing evidence and migration rules

Measure Python execution, GIL waiting, thread scheduling and barriers
separately with per-thread CPU and scheduler traces. Count allocation,
copy bytes and peak memory around rendering, batch packing, logits and
KV state changes. A slot claim does not timestamp a physical KV write.
Obtain hardware counters before inferring cache misses or bandwidth
saturation. Match MoE routes and actual expert IDs before inferring reuse.
Correlate CPU submissions, transfers, CUDA launches, graph replay, stream
dependencies and synchronization before labeling any uncovered time idle.

Keep Python orchestration and the original fallback. Test a C++20 batch
planner or pooled buffer against Python only when the measured share
justifies it. A Rust comparison can use the same isolated ownership and
FFI contract. Charge setup, build time, calls across the boundary, copies
and resident memory. Require equivalent results under contention, joins,
cancellation and failure. No language migration follows from this inventory.

Dream records hypotheses and outcomes in [local memory](../ironmule/experience.py).
The [independent Watcher](../lab/portable_gpu/paired_watch.py) checks
both controls in A B AA and B A AA order. Require fresh local G1, then
complete G2 validation against G1, including all latency, throughput,
accuracy, execution and recovery checks. A profile grants no deployment rights.

## Replaying Q8 work with two CPU workers

V458 separates a common start barrier, preparation, mixed preparation
and multiplication, one active computation interval and two overlapping
computation intervals. Each elapsed nanosecond has a single owner in
the wall total. Thread-clock sums and the time outside the barriers
are reported separately. A gap alone cannot identify scheduling,
the GIL, memory stalls or preemption. The fixed-start calculation
removes preparation while preserving each worker's measured body
duration. It is a counterfactual, with no speed credit.

For two 55-token requests the V453 target accounted for
12.656% of the measured ready-token interval in the paired
profile. The selected [compact operator](LAB.md#compact-q8-weight-access)
won 8 of 8 new isolated comparisons here.
Only a new integrated CPU experiment can measure a change in delivery time.

## Q4 staging on the short mixed pair

V467 uses the original twelve 55+55 markers. With unchanged surrounding
work, the idealized ceiling from removing all the measured J8 Q4 work
is 30.28% of those markers. The scope was
178.307 ms of
588.798 ms. A change to address instructions alone can
affect only a fraction of that time. The exact fraction is unknown.
The machine-code reader found cases where the copy group had been
issued but had yet to commit at the first shared-memory read.
[Per-treatment results](LAB.md#issuing-and-committing-a-tile) include
every such veto. No instruction counter estimates a change to TTFT.

## vLLM

No matched A6000 35B service result exists here. The archived A100
Qwen3-32B eight-client comparison measured median output rates of
[159.19 tokens/s for IronMule Q4_K_M](../lab/pk1/results/a100-ironmule-http-pod21-sv4.jsonl)
and [183.27 for vLLM AWQ](../lab/pk1/results/a100-vllm-awq-pod21.jsonl).
Hardware, model, quantization and workload differ from the current target.

## Which requests could use a wider expert tile?

In the earlier A6000 capture, 6 of 76 prefill markers used the targeted
Q4 J16 operation, all at 149 + 149 input tokens. It accounts for 122.644 ms
out of 447.078 ms in those six markers and 2,952.986 ms in the full
set. Even eliminating that time entirely could remove at most
4.15% of the total marked time under an unchanged serial
schedule. The 12 markers at 55 + 55 had **zero** exposure. This comparison
uses the captured Q4 dispatches on that profile. No latency saving can
be inferred for other calls, concurrent work, decoding or an HTTP stream.

[The follow-up](LAB.md#when-using-fewer-registers-adds-work) counts
simulated warp instructions. Actual GPU residency, pipeline contention
and latency still need a device measurement.

### J8 exposure in the short pair

The twelve prefill markers at 110 tokens in the archived mixed profile
cover 588.798118 ms. Adjacent events and intervals without a recorded
kernel count once. Unattributed intervals are not evidence of GPU idle time.

| Mutually exclusive portion | Milliseconds |
| --- | ---: |
| between | 20.388222 |
| convert | 14.017295 |
| dense | 86.562643 |
| fixup | 41.776656 |
| leading | 38.057015 |
| other | 117.175925 |
| q4_j8 | 178.307176 |
| q5 | 90.543580 |
| trailing | 1.969606 |

At a fixed serial schedule, removing all Q4 J8 time would save at most
30.28% of this interval. Halving it would save 15.14%. These bounds apply
only to the marked work. No HTTP, queueing, tokenization, decode or final
stream time was inferred. The four-layer CPU source has no measured
one-to-one mapping to the old device's expert assignments.
[Offline grouping results](LAB.md#sharing-expert-weights-across-two-tiles).

### The cost of routing to Q4 experts

The V512 comparison includes one ID writer and one gate/up reader
per retained layer. A histogram fixes the reader width distribution.
It cannot fix all producer execution masks. The 87 occurrences contain
78 different histograms and 84 distinct ordered ID sequences. The
first occurrence of each ordered sequence forms a separate view.

For 55 + 55, the mixed reader removes 3,427,328 warp instructions in
simulation. Producing the private descriptors adds 83,386 instructions.
The net change is −3,343,942 out of 387,770,774. The unpaired reader
removes 5,919,744 without changing the table. CPU replay omits device
memory transactions, issue overlap, queueing, graph launch time and
clock effects. Multiplying these changes by the archived share of
prefill time would not establish a TTFT or service improvement.

### Replay a compiler study

Use the verified V531 input to examine the training comparison on a CPU.
The input is available separately and as `input531.json` in the V531
evidence folder. Run from the matching source checkout.

```sh
python -B -m ironmule_cli dream --state-dir ./offline-study \
  --expert-replay ./input531.json \
  --sha256 52b133e3d1a0fc314e6c447f73a22ad41325ba3f16bdb52207e234d6a26f7398
```

The command accepts only that exact study, works without loading a model
and leaves the state directory untouched. It reads 62 earlier observations,
replays two sets of 128 compiled programs, and shows the scores of every
search including the failed trials. A score measures instruction savings
from an eligible program. A zero can mean that the search found none.
The diagnosis explains the veto and proposes the next comparison.
The worker receipts, raw instruction listings and independent recount
are in the [full study](LAB.md#using-the-high-four-bits-directly). The
small input alone cannot prove numerical equality or device speed.

### Interpreting the paired reader evidence

`isolate552.json` partitions the extra issued work on every frozen map.
The ID producer is counted once. Each active unpaired tile contributes
eight blocks. Each pair contributes sixteen. Each block issues the
reduction in eight warps and four rounds. Entries with no tokens stay in
the measured totals and have no reduction available for savings.

For the nine primary maps, single-tile setup added 1,208,064 issues.
Paired setup saved 33,024, the paired loop added 132,096 and the paired
tail saved 3,584. The producer added 83,386. This reconciles to 1,386,938
additional issues. The counts apply to a gate/up projection before GLU.
They cannot identify the share of first-token latency caused by dispatch.
The archived device span still contains 178.307176 ms of Q4_K J8 within
588.798118 ms. A change to this reader only affects a subset of that work.

### When sharing weights raises instruction count

The logged A6000 time applies to the recorded prefill windows of the
reference program. The CPU replay below uses ISA counts per logical
group of tiles, summed over Y blocks. These units are neither GPU cycles
nor memory transactions. A writer prepares the routing table once and a
reader consumes it. Include each exactly once. Concurrency cannot be
deduced from their sum.

The V570 reader issues 1,216 fewer warp instructions than V531 per
nonempty single group. It issues 320 more per nine-column pair and 384
more for widths 10 through 16. Let S, H and P count these three disjoint
groups and W be the measured signed change in the table writer. The
condition for a strict reduction is

    W < 1216 S - 320 H - 384 P

One site removed from every iteration of the paired loop would save
512 issue events per pair with unchanged control flow. This is a
counterfactual. Fewer issues can coincide with longer dependency chains.
The model in ironmule/expert_frontier.py separately checks active work
and requested input bytes and refuses a missing producer observation.

The same 87 calibration maps produced a reduction in issued work for
every map. The smallest additional writer budget that would turn one
of these successes into a tie is 108,831 instructions. There are 78
distinct histograms and 84 distinct ordered inputs. Repeated inputs are
kept in the totals and reported separately. These comparisons do not
establish transfer to unseen prompts.

### Accounting for the routing table

The new Q4_K J=8 K=2048 forward reader shares weight loads for the last
two live tiles per pair. Its two blocks divide the output rows. At the
compiled loop site the two blocks together save seven instructions times
512 dynamic warp iterations. The extra setup costs 512 instructions. Each
pair therefore costs 3,072 fewer issued instructions than V570. Requested
global bytes are unchanged relative to V570. The count includes the
producer, with zero difference between V570 and V583.

For an expert histogram with eight distinct experts per token let S count
single live tiles and P count pairs. In the concatenation of all expert
intervals, a seam is a position divisible by eight. Let A count experts
containing a seam and let T count additional live tiles beyond those
seams. T depends on the interval offsets. It cannot be computed by
counting expert lengths with nonzero remainders. There are N = S + 2P − T
seams, equal to the number of input rows. The changed writer costs
20 × 256 + 2A + 20N + 3(S + P − T) + 14T more instructions than the
untagged writer. A is at most S + P. Combining the reader differences for
each width with this writer bound gives an upper bound of
5,120 − 1,191S − 2,643P − 9T versus V531. There are at least eight live
groups. The bound is at most −4,408 under this contract, with equality
for eight identical choices at eight tokens. This bound concerns issued
instructions for these offline images only. More dependence stalls or
different caching can still reverse elapsed time.

The recorded 55-token pairs save 214,014,304 requested input bytes and
2,379,334 simulated warp instructions relative to V531. The fresh group
of 141 ordinary and staggered layers saves 1,983,788,480 requested bytes
and 20,209,124 instructions by the same calculation. The writer replay
has actual CPU counters. Reader totals project the tested widths through
the route histograms. Neither total is GPU time. Only 178.307176 ms of
the 588.798118 ms in the older A6000 marker windows belong to the
entire Q4 J=8 class. This optimization reaches only part of that class.

### Which expert groups are worth changing?

Each group owns up to eight real columns, or up to sixteen after
pairing. The current single path pays for a full tile even at width
one. The selector only used nine older 55+55 maps. Its two top
widths were one and two. The other rows below check the ranking
on existing data and do not constitute a prospective holdout.

| Recorded input | Groups of width 1 / 2 | Their share | Optimistic reduction |
| --- | ---: | ---: | ---: |
| Older 55+55 | 361 / 277 | 32.16% | 26.59% |
| Fresh 55+55 | 117 / 104 | 33.12% | 27.24% |
| Fresh 55+26 | 364 / 172 | 64.98% | 54.62% |
| Four clients | 650 / 343 | 46.98% | 39.34% |
| Eight clients | 657 / 406 | 43.15% | 35.95% |
| Sixteen clients | 794 / 229 | 38.31% | 32.64% |
| Second wave alongside decode | 452 / 283 | 28.24% | 23.51% |
| All ordinary and staggered cases | 4,347 / 2,483 | 39.85% | 33.29% |

The denominator counts issued warp instructions in the reader **and**
routing table, including empty slots. The ceiling applies to a specific
integer algorithm with eight DP4A operations, one integer conversion
and two ordered float updates per 32 weights. At 1,024 rows, 64
subgroups per row and full warps, that costs at least 22,528 warp
instructions per column. The ceiling omits indexing, unpacking,
staging and output, so achievable savings could be much smaller.
It gives no timing, bandwidth or end-to-end speedup. Controls with
repetition rank widths one and four first. In the most concentrated
case widths one and two do not appear at all. Any dispatch overhead
must therefore be checked even where the new path never runs.
