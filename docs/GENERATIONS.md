# CUDA Dream across generations

Generation zero is a preserved full-logit, individual-prefill worker. The
**champion** is the last locally qualified worker. A **trial** is one attempt
to replace it. A trial can advance the generation by one, leave it unchanged
or stop with an error. A rollback moves back to the immediate parent. A
sequence of four trials does not imply four improvements.

This is the default behavior of the explicit
[CUDA Dream command](../lab/portable_gpu/cuda_dream.py) in a source checkout.
It uses the GGML product service over loopback on a dedicated Linux GPU.
Running a normal server does not start compilers or GPU trials. Live
scheduling and CUDA Dream share the [experience journal](EXPERIENCE.md)
format but have separate qualification scopes.

## Run and resume

Use the model, toolchain, Rust planner and environment exports in
[CUDA Dream setup](CUDA_DREAM.md#reproduce-the-experiment). Include binutils
for `readelf`. Keep the model, bindings, build and private state paths stable.
The example uses a Bash array so every invocation receives the same settings.

```bash
trial=(--model "$MODEL" --bindings "$IRONMULE_GGML_BINDINGS"
       --build "$WORK/build" --state "$WORK/generations" --timeout 720)
python -m lab.portable_gpu.cuda_dream "${trial[@]}" --rounds 1
python -m lab.portable_gpu.cuda_dream "${trial[@]}" --action status
python -m lab.portable_gpu.cuda_dream "${trial[@]}" --rounds 3
python -m lab.portable_gpu.generation_records --directory "$WORK/generations/experience"
```

Use an empty, private `--build` directory for a new native build. The first
configuration is bound to the local journal key, CPU and GPU identity, bindings,
source and build directories, and CMake and Ninja metadata. Later runs may
reuse that cache after verification. A device change or an old unbound cache
requires another empty directory. Keep the previous source, build and journal
intact. A cache receipt protects against accidental reuse. It does not certify
every object file in the build tree. Worker startup separately checks the
frozen library digests. Explicit SM86 strategy requests fail before a trial
opens on unsupported hardware.

With a verified earlier paired-prefill archive, optionally add
`--seed-evidence /absolute/path/to/archive.json` on the first invocation.
Dream independently replays the archive and may use that shape once. With
no explicit seed the [transfer reader](../lab/portable_gpu/transfer_advice.py)
looks for the same model digest and workload. It prefers a matching device
identity, then the same GPU model and compute capability, then another
device. Ties use the fresh local prediction before source and event identity.
It rechecks up to four sources and 24 decisions per recommendation, including
the predecessor chain and both HTTP orders. A changed or unverifiable source
cannot provide a recommendation. Portable records have no trusted remote
pointer. A replayed record can nominate a shape for the first local comparison.
The proposal retains the unseeded prediction. Only new trials on the exact
local binding train the watcher and grant permission to serve.

For `training=local-reduction-v1`, the proposal must use the exact 90
measurements in the fresh local calibration. The numerical reference covers
all 18 shapes before selection and the selected shape at all five widths
after compilation. Replay refits the CPU model, checks the learned weights,
predictions, Dream observations and choice, and recomputes each successful
log cost ratio against the stronger controls in the worse of the two orders.
A veto has no performance reward. An external seed stays identifiable as
advice. Verifying its original experiment separately requires that archive.
Older studies retain their original evidence requirements.

The round count limits new attempts, including successful ones. Without
`--rounds` the loop allows up to 18 attempts and stops at a plateau. New
invocations reload the branch, skip previously tried candidates and respect the
same cooldown. `--continuous` waits through cooldowns and resumes within
the remaining attempt limit. This can leave a rented machine idle for an
hour per pause. The program does not provision hardware, enforce billing
or shut down a cloud instance. Use a separate cost guard on rented hardware.
Invalid data or an infrastructure failure stops the session for diagnosis.
An exhausted reduction search can still move on to strategies with a
qualified SM86 parent. The same cooldown applies. Exhaustion describes
the tested choices and cannot establish the physical limit of the GPU.

## Composing strategies on SM86

After a local promotion on compute capability 8.6, the next Dream trial
inherits the champion's reduction and searches for changes in how the GPU
and scheduler do the rest of the work. This is automatic on SM86 in the
generation command. Explicit `--evolve` requires SM86. Use `--no-evolve`
to restrict a reduction-only branch to the original schedule search.
An existing strategy champion requires evolution to continue learning.

The [strategy generator](../ironmule/moe_codegen.py) checks the source
hashes of both pinned llama.cpp files before writing to the private build.
It can generate 576 combinations including the starting settings.

| Setting | Allowed values | Operation |
| --- | --- | --- |
| tile | 0, 16, 24, 32, 48, 64 | Floor on the estimated number of columns per routed expert for MMQ tile selection at 25 or more tokens. Zero keeps the estimate. |
| stripe | 0, 8, 32, 128 | Row blocks per stripe for the multi-token MMVQ expert grid. Zero keeps the unstriped grid. |
| rows | 1, 2, 4 | Rows processed together by the MMVQ block. Two is the original setting. |
| graph | 0, 1 | Opt into the pinned CUDA graph optimizer. |
| packed | 0, 1 | Write paired prompt columns directly into a native batch. |
| ordered | 0, 1 | Dispatch pairs and unmatched prompts in admission order. |

The CUDA edits target routed K4, K5 and K6 operations on SM86. Some settings
can yield the same native work for a particular input. The generator cannot
install arbitrary instructions, change model weights, increase the two-prompt
limit, or edit the watcher. Normal service startup never runs a search.

1. [Screening](../lab/portable_gpu/strategy_search.py) builds a switchable
   CUDA image with the incumbent reduction. Each strategy runs in a new
   subprocess with a 120-second limit. Each process warms up, then handles
   two repetitions at widths 2, 4, 8 and 16 and two mixed-length waves
   at width 8. The [probe](../lab/portable_gpu/strategy_probe.py) uses
   held-out text, 149-token regular prompts and a 12-token decode cap.
   It records median first-token times and mean native step times in ms.
   All 76 requests together must exercise exactly 36 pairs with zero
   fallback. A mismatched digest of greedy tokens and stop reasons or
   a different compact row count disqualifies a proposal.
2. The [CPU policy](../ironmule/evolution.py) measures the incumbent and
   13 single changes. For each width it compares the mean of each pair of
   repeats with its matched reference. Its score weights projected total
   time for 120 decode steps at 75% and first-token time at 25%, using
   log ratios. It adds 20% of the worst positive log regression. The
   projection guides search only. It is never a measured throughput.
3. Regularized coordinate descent fits effects for the changes with
   matching outputs. A small exploration bonus favors under-sampled
   changes. The model generates up to six new combinations, changing two
   to four fields at once and refitting after each probe. The lowest
   measured score among eligible strategies nominates one candidate.
   A veto excludes that strategy from future nominations. A successful
   promotion changes the reference for every subsequent probe.
4. The builder hardcodes the selected CUDA choices, embeds all six values
   in the new library and restores both source files. A separate probe of
   the specialized image must reproduce the reference output digest.
   The HTTP worker reads the embedded plan from the loaded library and
   verifies its environment. The watcher checks the worker identities,
   active paired writer and mixed scheduling counters when enabled,
   and independently reconstructs the nomination from the ordered traces.
   Only the full comparison below can promote a candidate.

The portable export contains the screen, confirmation and HTTP evidence.
Replay verifies consistency and recomputes the selection. It cannot
reproduce wall-clock measurements without the original test hardware.

## Target time to first token on SM86

Use the same study directory across restarts. On a new binding the first round
still qualifies G1 against the frozen original. Start another round to search
from the winner. The previous section describes the default six-field search.
To request the latency objective explicitly, use the following command.

```bash
python -m lab.portable_gpu.cuda_dream "${trial[@]}" --evolve --ttft --rounds 1
```

The [latency policy](../ironmule/ttft_policy.py) keeps the incumbent reduction
and adds three fields to the embedded plan. These changes apply only to
qualified trial workers.

| Field | Values | Effect |
| --- | --- | --- |
| burst | 0, 1 | Allow a larger initial prompt group when idle or still at the first token. Sequence capacity, explicit budgets and physical batch limits still apply. |
| triple | 0, 1 | Permit three consecutive cold inputs of equal length between 128 and 170 tokens in a single prefill. The greedy startup check includes a triple of length 149. |
| gather | 0, 2, 4 ms | For an odd initial queue with spare capacity, allow one more compatible arrival within the earliest deadline. |

The held-out probe measures two waves per width (2, 4, 8, 16) and two mixed
waves of 16 for 92 requests in total. Measurements include median and p95
time to first token, elapsed time and mean decode step time. The controller
checks the compact path, counts actual pairs, triples and expanded groups,
and requires the same greedy tokens and stop reasons as the parent. Queue
waiting happens only over HTTP. For searches without a fused layout,
its bound varies between trials, starting at
2 ms and cycling through 0 and 4 ms. Worker snapshots report the bound,
waits and joins. The direct probes cannot measure the effect of queueing.

Starting from a striped decode layout, the controller first tests individual
edits, then predicts up to six additional combinations from nearby measured
plans. It updates predictions after each observation. The search varies
stripe (8 or 32), tile floor (0 or 24), packed writes, ordered delivery,
burst and triple. An edit that fails its individual probe cannot seed an
untested combination. The policy compares matched waves using log ratios.
The recorded `ttft-v1` screen gave 42% to median TTFT, 28% to p95 TTFT and 30% to projected
elapsed time (12 measured tokens plus 108 estimated steps on regular waves).
It penalizes regressions at individual widths and insufficient throughput.
A second parent probe closes the screen. The two best eligible plans run
again. The nominee minimizes its worst score across both repeats and both
controls. The compiled specialization must pass fresh dispatch and output
checks before the full HTTP study.

The current `ttft-pooled-v2` protocol retains each ordered first-token
sample and checks it against the wave's median, p95 and elapsed time.
Replaying an older screen still uses its original score. For new screens
the controller weights the regular widths 2, 4, 8 and 16 by 2, 2, 2 and 1
repetitions respectively, matching the relative frequencies in the HTTP
test. This represents 88 weighted observations from 60 actual regular
requests. The 32 mixed requests remain a separate check. Pooled median
and p95 have weights 30% and 20%, per-wave median and p95 get 12% and 8%,
and projected time retains 30%. Additional penalties apply when the
pooled median fails to improve by 1% or pooled p95 increases. A positive
HTTP wait bound must have an observed wait during the timed comparison,
and additional joins cannot exceed additional waits. A wait may time out.

Each HTTP order must improve **aggregate median TTFT by more than 1%**
and **output throughput by more than 2%**, clearing the learned throughput
floor as well. Each comparison uses the stronger same-order control for
that metric. All existing accuracy, latency, per-width and quality checks
still apply. A search score, an isolated record or one successful order
cannot advance the generation. The CPU verifier reconstructs each probe
choice and checks the nomination, the specialized run and both orders.
Once a latency strategy has been tried, later strategy rounds on that
branch continue with the same objective.

### Mixed requests on a locally qualified layout branch

The `short-prefill-v2` search runs automatically during a new SM86 layout
trial. It keeps the winning decode configuration fixed while testing
prefill caps of two, three and four. Only adjacent, equally long, cold
prompts of 2–64 tokens can use the wider batches. Longer inputs keep
their existing grouping. There is no padding, extra wait for a group,
or reordering to fill a batch. A cap of four also permits triples.
A different cap gets a separate numerical gate identity.

Each direct probe includes two simultaneous mixed waves plus two
staggered waves. The second group enters after the first token, with
2+14 and 10+6 arrivals. Each eligible cap needs two matching probes.
The controller checks the output fingerprints and actual group counts.
For wider caps it checks grouped greedy answers against ungrouped
execution. It compares the slower repeat with the faster parent control
for each metric. The score weighs median first-token time, tail and
completion time, then adds penalties for the worst slowdown, projected
decode cost and learned regressions. Keeping pairs is a valid outcome.

When pairs are the only eligible cap, compare the other burst setting
with identical decode parameters. Reuse up to two existing measurements
of that exact proposal. A switch needs two passing measurements,
a lower mixed cost, no projected loss against the original choice
and a projected gain over 2% against the parent. One sample cannot
justify a switch. The full HTTP comparison remains mandatory.

The independent watcher replays the selection and checks the compiled
strategy, the measured grouping counters and the two HTTP orders.
A selected wider cap must exercise a triple or quad on mixed inputs in
each applicable arm. A direct timing can nominate a candidate only.
The paired study protects throughput on regular loads and median and
p95 first-token and completion latency on both regular and mixed loads.
Both orders in v2 also require no loss in mixed output tokens per
second, median tokens per second per user, or requests per second.
Each uses the higher control. This closes a gap where faster pooled
latencies could hide a slower second mixed wave. Each failed probe is
excluded from the per-column fit. A frozen parent that used long
triples can serve as a control with exactly its original grouping.

The standard HTTP gates above still apply. The earlier v1 protocol
checked mixed latency and accuracy and left throughput gates on the
regular waves. The verifier retains these rules only when replaying
those older receipts. New hardware or a new runtime requires local
qualification.

#### Paired burst counterprobe and staggered admissions

To test a specific prior hypothesis, set `IRONMULE_BURST_COUNTERPROBE`
to a local JSON file before starting a fresh lineage. Keep the same
content for G1, all later commands and recovery. The file is optional.
Its contents become part of the runtime identity. Changing the content
requires a new local qualification. Use only a verified earlier bundle
as the source of the settings. The caller verifies the source archive
digest. The runtime binds the declared digest and settings. It cannot
establish provenance from the digest alone.

The input is one object, at most 4,096 bytes. It contains the version
`paired-burst-v1`, the earlier archive SHA-256 in `source`, the model
digest in `gguf_sha256`, the reduction `shape`, the CUDA layout digest
in `header`, the route digest in `routing`, and the paired burst-on
`plan` without a layout. See [the validator](../ironmule/burst_probe.py).
There are no timing samples or admission rights in this file. The
local champion, routing evidence and generated header must match.
The strategy is rebound to the new G1 decision.

On the first layout trial directly after a passed reduction, this mode
runs G1, burst on, burst off, burst off, burst on, G1. Only the burst
bit changes between the variants. Both keep the original zero waits.
This is a fixed nomination of the off variant, including when a direct
timing favors on. A wrong answer or dispatch invalidates the comparison.
The worker must still compile the off variant, verify it again and
pass both HTTP orders against the current G1. The short mixed waves
contain only 603 input tokens, below the ordinary 1,024-token budget.
The regular long waves supply the burst dispatch counts. Mixed timing
differences alone cannot establish that budget expansion caused them.
A veto leaves the prior champion active. Subsequent screens revert to
autonomous selection, retaining the veto and excluding the tried plan.

The measured `staggered-lead-v1` search adds one option. When the
preferred short cap is two, the search can measure one early admission
before accepting the next arrivals. It uses one prompt or the leading
equal-length pair on a partial, cold, mixed queue of short prompts.
Pending work keeps its slots. No extra wait is inserted. Long prompts,
full queues and homogeneous initial waves keep their existing behavior.
A variant with `lead=1` needs two matching probes with one observed
early step in each staggered wave, lower mixed cost and the same
projected decode protection as the burst switch. The watcher checks
the actual HTTP counters against queue and prompt coverage. An inactive
variant cannot qualify. Contradictory counts invalidate the receipt.

The subsequent `staggered-lead-v2` protocol keeps the original joint
output digest and adds two ordered fingerprints of token sequences
and finish reasons, one per arrival split. Every direct probe and the
specialized confirmation carry these fields. A changed output remains
ineligible. Two repeats with a changed 2+14 fingerprint and an unchanged
10+6 fingerprint, matching regular outputs and valid dispatch allow
exactly one further variant to be tried. The failed timings do not
count toward its score. Old evidence contains only the joint digest
and cannot justify this additional choice.

The new variant (`lead=2`) takes an early step only when more than a
quarter of the available sequence capacity is pending and the queue
is still partial. With 16 slots this means 5 through 15 live requests.
The engine rechecks the count after cancellation. It does not inspect
future arrivals. Two fresh direct probes must each show zero early
steps in the first split and one in the second, match both fingerprints
and the joint output, and clear the usual latency and projected decode
guards. The separate CUDA marker, gate key, HTTP checks and rollout
rules apply unchanged. Queue receipts bound the possible number of
early steps. They cannot establish exactly when each request arrived
inside a native call. This protocol requires fresh local qualification.

The later `staggered-split-v3` protocol handles the opposite failure
as well. If the unrestricted lead twice matches 2+14 but changes 10+6,
the search may measure `lead=3` on a dual CUDA layout. It starts early
only for two to four pending jobs, at most a quarter of capacity, and
rechecks after cancellation. Both fresh probes must demonstrate an
early step on 2+14 and none on 10+6. Both separate output digests and
the combined digest must match the reference. The cost and decode
checks remain in force. Ambiguous failures earn no additional probes.
At most one of the two restricted modes can follow the same failed
pair of unrestricted trials. The independent watcher checks the range
of possible initial queue depths, including FIFO joins. A previous
protocol cannot authorize the new mode.

## Generating a fused Q4_K layout

On a locally qualified SM86 branch, supply two disjoint partitions of
expert labels as described in [the synthesis study](SYNTHESIS.md).
Use the original JSON trace file. No supplied CUDA source is accepted.

```bash
python -m lab.portable_gpu.cuda_dream "${trial[@]}" --layout-traces "$ROUTES" --rounds 1
```

The option enables evolution and the pooled first-token objective.
A new scope still needs its own G1. A one-round invocation on an empty
scope only tries the first reduction. Supply the trace file again when
starting the first layout trial. Once a layout wins, later rounds can
recover its traces from the local proposal even without the file.
The same applies to a verified layout veto with matching answers on
the current parent. This keeps the probe protocol and learned corrections
across restarts. An explicit trace file takes precedence. Rollback
ends that search. Without a local layout or explicit traces, a fresh SM86
G1 may reuse physical labels from a separately replayed study. The reader
checks the source and routing digest again. The local search regenerates
the header and runs its own numerical, dispatch and HTTP checks. No foreign
worker, timings or permission to serve transfer to the new device.

The controller checks 405 columns and eight row tiles per trace and
reconstructs a feasible expert assignment for each one. It selects a
row-bit expression on training traces, then checks the held-out cost.
The exact layout binds the active journal decision, the canonical trace
digest, the bits and the generated header digest. A changed parent ID
alone cannot make an already tested plan eligible again.

Under `layout_feedback=paired-layout-v1`, a veto can also change the
generated CUDA expression. If median TTFT regressed by more than 1% at
the **same load in both orders**, Dream excludes that header for the
current parent. It ranks the remaining expressions on training data
and sends just the best one to the held-out check. One unsuccessful
held-out comparison stops the attempt before opening a pending trial or
compiling a worker. The command reports `layout-unavailable` with the
active decision and routing digest. Invalid or overlapping traces still
raise an error. Different loads, different
workers, single-order losses and older branches cannot exclude a header.
That decision explores a different implementation. The experiment alone
cannot identify which setting caused the slowdown.

Before the service build, the [device check](../lab/portable_gpu/layout_check.py)
compiles isolated upstream and instrumented MMQ programs and runs both
control orders. Only a locally recorded check on the same parent,
hardware, source and inputs may be reused. CPU replay checks the stored
host and device arrays against independent arithmetic. The watcher
recomputes the captured grid, output digests across arms, device counter
sequence and both sets of timing comparisons from the receipt. A missing
or mismatched receipt blocks the trial. A microbenchmark cannot advance
the branch, and its times never enter the HTTP records.

The build locks its private checkout and redirects only the Q4_K
translation unit to verified private headers. The original template
and the two edited MoE files are restored after build success or failure.
Restart recovers a recognized interrupted edit and refuses unknown files.
The first and last control probes use the frozen incumbent. The other
probes use a separate frozen screen build, followed by a frozen,
specialized confirmation. The layout search keeps paired prefill and
native tile selection to preserve the measured fused path. It varies
decode stripes, burst, packing and ordering. Older layout searches
fixed admission delay at zero. New searches use the HTTP evidence below.

The [build verifier](../lab/portable_gpu/generation_build.py) checks
the linked CUDA exports and embedded header digest before model load.
A specialized build must also embed the proposed strategy. Returning
to an ordinary reduction must remove the layout exports. Every activation
uses the exact frozen files and their original hashes.

In `ttft-layout-v2` the supervisor verifies all five native libraries
before and after each probe. The worker identifies the libraries it
actually loaded and reports launch deltas after warmup. Each regular
wave requires at least 39 launches per pair on the pinned 149-token
workload. Widths 2, 4, 8 and 16 run twice each. The minimum counts
are 39, 39, 78, 78, 156, 156, 312 and 312. Additional launches in
the two mixed waves cannot cover a missing regular wave. Readbacks
take place outside the timers. The first failed probe stops a layout
search because the remaining proposals share the same screen build.

The HTTP watcher checks both orders for new launches in each arm
assigned a layout. Startup also requires actual dispatch. The decision stores the generated
`layout.cuh` beside the reduction and links the local numerical check.
The trial directory adds `layout-test.json` for portable replay. All
throughput, latency, accuracy and rollback rules above still apply.
The exported arrays and receipts allow consistency checks. They cannot
authenticate a remote device or grant local serving permission.

### Generating and checking the short-prompt path

With `mixed_cuda=short-mmq-v1` the layout trial also emits a J=8
branch in the same private header. The host checks GA10x, fused Q4_K,
routed input, eight row tiles, 1 to 4096 column tiles and 129 to 1024
routed slots. With eight experts selected per token, 17 to 128 prompt
tokens qualify. The device remaps the grid and skips the initial identity
write and barrier only on those grids. Each live block still installs
its routed destination indices and synchronizes before reading them.
The other branches retain their original addressing and arithmetic.

The generator combines 20 long expressions with three short ones.
Each pair has its own pinned header digest and independent device counters.
The CPU projects each long trace onto the short fixture by retaining the
first tile per expert and scaling repeated tiles by 62/149, rounded down.
It pads to 318 columns. Training chooses among eligible expressions and
a disjoint holdout can veto the result. These are projected lengths.
The inputs do not contain measured short-prompt execution times.

The [short numerical check](../lab/portable_gpu/short_oracle.py) adds
three 62-token routed fixtures with 512 rows and depth 2048. It checks
761,856 values per arm, destination order, launch dimensions and counter
increments including graph replays. The original J=16 checks remain.
Each stored host or device artifact concatenates the long and short
frames. The verifier splits them and repeats the independent calculations.
Missing or additional bytes invalidate the receipt.

The direct worker reads both counters outside the timers. A short counter
must stay still throughout all eight regular waves. Each sorted mixed wave
requires 10, 7 or 6 eligible batches at caps 2, 3 or 4 respectively.
The fixed 2+14 and 10+6 admission probes have their own bounds. The
HTTP watcher reconstructs feasible groupings from the actual prompt
lengths, group sizes and row counts. It requires positive J=8 execution
in each mixed wave in both orders and zero in every copy wave. Counts
are bounded at 39 to 40 launches per eligible batch over the wave.
This checks aggregate coverage and does not identify individual layers.

A mixed median or p95 first-token loss in both HTTP orders retires the
short expression for that local parent. The J=16 rule is independent.
The later `staggered-split-v3` search also uses confirmed losses in
output tokens per second, per-user rate and requests per second.
It compares each metric with the better control in that order. A loss
must recur in the same metric. The milder of the two log losses enters
a bounded penalty for that burst setting, with four zero-loss priors and
at most one contribution per trial. Switching headers cannot erase it.
The new code can generate a different proposal. It cannot change a
recorded verdict or the HTTP thresholds.

### Scope of the mixed CUDA update

A new SM86 layout search without a pinned burst counterprobe uses
`short-mmq-v1` with `staggered-split-v3`. The measured predecessor
used `staggered-lead-v2`. A fixed legacy counterprobe retains its own
protocol. The source and runtime identity are part of each journal
binding. Keep the previous source, native images, key and journal
together. The new source can replay that evidence offline. It cannot
take the place of the previous serving binary or inherit its authority.

Respect the most recent cooldown before starting a new study. Use
fresh private state and a fresh build for the changed binding. Existing
G1 evidence may suggest the reduction shape. The new worker must first
qualify that shape locally. Only then can it compare a new mixed
layout with that G1. The later CPU policy has no 35B trial yet.

### Learning queue waits and CUDA launch geometry

New generation runs record `wave_policy=paired-waves-v1` as part of
their runtime identity. Each worker warms up with one separate request.
After all streams in a wave finish, the supervisor reads the worker
counters before starting another wave. It allows up to half a second
for completion accounting within the original deadline. Timers stop
before each readback. The two orders each contain three workers, each
with 14 copy waves and two quality waves. The
[watcher](../lab/portable_gpu/wave_watch.py) checks the 96 readings
against worker identities, request counts, exact compact token counts
and the final snapshots. It reconstructs whether any grouping of the
observed prompt lengths could produce the reported pair, triple and
row counts. A regular layout wave needs at least 39 launches per actual
pair. A mixed quality wave cannot make up for missing regular launches.

The current generation runtime uses `fifo-enqueue-v2-drain-v1`, which extends
the `fifo-enqueue-v2` insertion clock. Its
[trial recorder](../ironmule_product/queue_arrivals.py) publishes the
last 16 completed scheduler groups and cumulative request and group
counts. Each event contains the queue depth after draining available
work, capacity, chosen budget, elapsed wait in microseconds, whether a
partner was accepted, how many later streams actually ran and the
first additional enqueue offset. The instrumented FIFO timestamps an
accepted insertion under its own mutex before waking the consumer.
The latency clock still starts at submission. V1 studies retain their
session-construction clock and cannot supply V2 training labels.
Zero includes insertions before the drain ended. The offset gives no
guarantee that the request was compatible. The recorder stores
no text, request IDs or absolute timestamps. Handed-back streams keep
their FIFO place and count only when served.

For the isolated GGML strategy with `burst=1`, the scheduler can make one
additional nonblocking pass over requests already present before sending
the initial batch. It cannot extend the paid wait, retry an expired wait
or bypass the FIFO head. The [watcher](../lab/portable_gpu/arrival_watch.py)
reconstructs the scan, checks insertion offsets, reconciles total checked
groups and extra admissions, and keeps these separate from a timed join
and later streamed requests. A check can find no work. Only a fresh paired
HTTP trial can establish whether it helped. This change is private to the
versioned laboratory schedule. Ordinary product serving keeps its policy.

The [CPU controller](../ironmule/arrival_policy.py) proposes a wait for
each odd depth from 1 to 15, indexed by the work already present.
Even and full groups proceed immediately. It learns from at most
eight matched candidate trials on the active local branch, stopping
at the promotion or a revocation. Only regular, even-width waves
served by one scheduler group under a pair policy supply labels.

* At zero wait, a missed pair and a later insertion support a window
  that could have covered the gap.
* A tested wait earns support for a completed join with full prefill
  coverage. A missed pair with a gap beyond the tried window can
  suggest a longer window. A regressing trial that waited supplies
  no positive vote for that wait or its extension.
* For each depth and order the estimated rate is
  `(support + 1) / (observations + 2)`. Choose the shorter of 2 and
  4 ms that covers the observed gaps often enough to reach 60% in
  **both** orders. If neither qualifies use zero. If an order lacks
  evidence at this depth, retain the active map entry or zero for
  an initial plan. The estimates describe opportunities only.
* Opening or lengthening a wait also requires the same depth in control
  workers. Count each of A and AA at most once per trial and order.
  The fraction `(workers + 1) / (2 * trials + 2)` must reach 60% in
  each order. For the first trial this requires both controls in both
  orders. A shorter wait or its removal remains possible.

All new layout candidates in one search share the same map. The
strategy marker in the generated library binds the eight entries
and their maximum. The scheduler checks cancellation, shutdown,
the earliest deadline and compatibility before committing a partner.
A timeout may return late. A late partner cannot count as a join.

The [independent replay](../lab/portable_gpu/arrival_watch.py) verifies
ring continuity, admission deltas, the wait selected at the initial
depth, elapsed time against the HTTP wave, and enough room for all
reported pairs and triples within scheduler groups. Every nonzero
map entry must be exercised in a regular single-group wave on each
assigned trial worker. A startup pair must run within one group.
A trial needs the same end-to-end quality, speed, latency and restart
checks as before. Old measurements cannot supply missing arrival
data or authorize the new runtime.

For earlier experiments with wave counters alone the
[original CPU policy](../ironmule/wave_policy.py) uses the most recent
eligible local observation on the active branch. It counts ungrouped
copy prompts separately in each order. If both orders left prompts
ungrouped at zero wait, the next layout search tries 2 ms. If both
still have ungrouped prompts at 2 ms and each order has more waits
than joins, the next search tries 4 ms. Otherwise it uses the active
setting. A wait without a join can also indicate an incompatible
arrival. These counts do not identify a cause. Matching answers and
token counts are required for feedback, even after a veto. Imported
measurements cannot set the wait. A direct probe has all requests
available at once, so every new plan in a search uses the same wait.

After repeating both finalists, the controller can synthesize a third
plan with `stripe_map` for 2, 4 and 8 MMVQ columns. It holds the other
edits of the leading finalist fixed. For each width it compares the
slowest observed mean decode step of a stripe choice with the faster
of two incumbent probes. Only a speed ratio above 1.01 replaces the
inherited choice. Each entry is 0 (original grid), 8 or 32 row blocks.
Other widths keep the native launch. A new map receives two more
direct probes, for up to 17 probes. With `paired-continuation-v1`, a
mixed launch that already qualified can also compete with only its wait
map changed, provided the generated header still matches. This takes at
most two more probes, bringing the limit to 19. Duplicate or previously
rejected configurations get no extra probes. Direct probes do not time
HTTP waits. A new combination must win the repeated comparison, pass
specialized confirmation and clear both full HTTP orders.

The generated CUDA library embeds the map and exports its launch
function. Each striped grid with more than one Z slice increments a
device counter once, including graph replays. The verifier checks
the loaded function against the map, reads back the nine counters
after each wave and rejects activity at unselected columns. Each
selected column count must run in both direct waves of that width
and in at least one regular matching HTTP wave per assigned worker.
Older archives replay under their recorded protocol. Their aggregate
counters cannot supply the new per-wave evidence.

### Spending one trial on a new column map

Use `--require-column-map` to restrict the next full comparison to a mixed
map. This enables TTFT search for one round. It requires an existing
local winner with wave history and either `--layout-traces` or locally
replayable routing labels. Missing labels stop the command before a
trial starts. The same search still
ranks the finalists and the generated map. A map must assign at least
two different grid choices across 2, 4 and 8 columns. Parent IDs and
routing labels cannot make an already tried strategy eligible again.

If the validated winner does not qualify, the loop stops before
specialization and HTTP measurement. The `screen-only-<time>` directory
contains the direct samples and a `screen-only.json` explanation. The
controller leaves its local journal and completed generation bundle
unchanged. Such a stop adds no veto, reward, record or serving right.
Missing measurements and corrupted screens remain errors.

The local `column-screens` journal under the experience directory keeps
the direct samples separately. Before a guarded rerun, the controller
checks their authentication against the original local journal key,
then recomputes the nomination. A replayed stop avoids even the layout
check and calibration. Its scope contains the hardware, runtime, model,
current decision, most recent event and generated header digest.
Changing labels alone cannot reopen an identical search. A new event,
device or executable layout has its own scope. Imported observations
are ignored. A damaged local observation aborts the guarded search.
This cache never enters the portable winner export or the HTTP
training history. Ordinary learning remains available.

### Checking frozen MMVQ libraries

New layout trials record `mmvq_oracle=frozen-mmvq-v2`. Before loading
the specialized model for confirmation, the [supervisor](../lab/portable_gpu/mmvq_check.py)
compiles a pinned [test program](../lab/portable_gpu/mmvq_oracle.cu)
against verified headers. It launches fresh processes with the frozen
original, current winner and candidate in turn. The program checks which
libraries supplied the CUDA function and GGML type information. A change
to a frozen image, the selected GPU or the test executable stops the trial.

The test uses synthetic inputs, 11 routed experts, eight slots and padded
ID rows. It exercises 2, 3, 4 and 8 token columns. Three is an unselected
width for the column map. The fixed shapes are a 2,048-input Q4_K SwiGLU
projection with 512 rows, a 512-input Q5_K projection with 2,048 rows,
a 65-row Q6_K projection with bias and gate, a 65-row Q4_K projection
with an additional shared expert, and a 16-row Q5_K boundary case.
An extra readable weight row protects the original implementation on odd
shapes. The CUDA program calls the loaded `ggml_cuda_mul_mat_vec_q`
entry point. It checks guard regions, finite outputs, direct and graph
execution, the captured grid and the launch counters for mapped builds.
The graph must contain the dependency from quantization to MMVQ.
The first replay must reproduce the direct output bit for bit. For the
second replay the test rotates both activations and routing in their
original buffers by one token. Every output, including the shared
expert, must move with its token. This exposes stale quantized inputs
left by the first run. All three images must produce identical bits
on this fixture. With 65 rows and two rows per block, the shared
expert crosses even the 32-block boundary. The guard regions test
writes. They cannot establish the absence of invalid reads.

The [independent checker](../lab/portable_gpu/mmvq_oracle.py) reconstructs
369,121 outputs using signed integer codes. Each Q8_1 group contains
both extrema and has an exact scale of 1/256. Unfused values must match
exactly. For SwiGLU, the maximum allowed error against the mathematical
reference is `2e-7 + 3e-5 * abs(reference)`. The bitwise comparison between
images still applies. The archive keeps a single copy of the common
values and all three launch reports inside `mmvq_test`. The watcher
recomputes the values and grids, and the journal checks the original
against the first calibration. The check grants no performance record.

Host mode uses the frozen GGML dequantizers and scalar arithmetic.
It can verify the fixture, loader and mapping functions without a GPU.
Its report cannot satisfy the device check. A historical trial keeps its
recorded protocol. A column map always requires device verification.
The direct probe checks the specific MoE function in isolation. The
per-wave checks above separately establish its use in a real workload.

## How a trial is decided

The watcher checks each initial and final worker snapshot and the
startup canary. The measured perplexity ratio must lie inside its
positive finite interval and the upper endpoint must be strictly
below 1.005. A worker's pass flag alone cannot satisfy this check.

1. An [authenticated pointer](../lab/portable_gpu/champion_store.py) identifies
   the local branch for this device, model, code, bindings, runtime settings
   and workloads. The revision counts committed events, including vetoes.
   The [loader](../lab/portable_gpu/generation_history.py) verifies the journal,
   follows the committed predecessor links and independently replays past
   decisions. A changed identity starts from generation zero.
2. A new calibration adds 90 real GPU timings. The
   [CPU policy](../ironmule/reduction_policy.py) refits the regularized log
   time model to the verified grids. It replays results to the Rust planner
   and adjusts the estimates for nearby untried shapes using observed
   residuals and failure penalties. The incumbent's predicted cost is the
   reference for reduction search. Strategy trials keep the reduction fixed
   and use the separate measured ranking above.
   A withdrawn pass counts as a failure. Kernel predictions grant no traffic.
3. The generator produces a specialized CUDA implementation and checks it
   against NumPy. [Build snapshots](../lab/portable_gpu/generation_build.py)
   retain the full original control and later versions in separate private
   directories named by the binary manifest digest. Relinking the reusable
   build cannot overwrite the champion. Each new worker reports its loaded
   native libraries and dispatch counters.
4. The [runner](../lab/portable_gpu/generations.py) starts six fresh workers.
   A and AA always load the current champion, or the frozen original when no
   winner exists. B loads the new specialization. Once the champion uses
   paired prefill and compact selection, **both controls must also use them**.
   The observer rejects controls accidentally running the original path.
   The seeds, order, quality tasks, TTFT and other metrics are defined in
   [the HTTP protocol](CUDA_DREAM.md#what-qualifies-a-proposal).
5. The [independent watcher](../lab/portable_gpu/paired_watch.py) recomputes
   scores and verifies images, settings, generation identity, matching
   answers and use of the assigned code. Quality or dispatch failures,
   latency regressions, any per-load regression or any fallback block a
   promotion. In each order the aggregate output throughput must exceed
   the better control by **more than 1%** and clear the learned threshold.
   Different metrics can have different stronger controls.
6. A promotion requires a passing replay and a startup check on a separate
   worker. It starts with two requests. A column map also requires a fresh
   wave at each selected width, all within the same 90-second deadline.
   The journal regrades the answers and checks compact token counts and
   the increase in the matching dispatch counter. A compare-and-swap on the expected
   predecessor rejects decisions taken against a stale winner. Dream then
   loads the new branch before proposing another trial. Vetoes change
   learning history without changing the champion.

## What the watcher learns

The [watcher model](../lab/portable_gpu/watcher_learning.py) estimates
control variability and the rate of adverse outcomes from the most recent
24 local events. For each completed comparison it takes the larger of the
two absolute A/AA aggregate output-rate differences divided by the faster
rate. The learned floor is the larger of 1% and the nearest-rank 75th
percentile of those spreads, plus a reliability penalty. With no observations
the floor is 1%. The penalty is 0.02 times the number of vetoes, revocations
and incomplete events divided by the number of events plus four. A later
withdrawal counts as new evidence. Historical decisions retain the precise
training history available at their own time. This is a conservative
adaptive rule, not an estimate of statistical significance.

Three measured vetoes of distinct plans against an unchanged champion among the last
six measured vetoes in 48 hours pause the search for an hour. An unsuccessful
re-probe renews the pause. A promotion or rollback starts a new streak.
Failures alone cannot establish stagnation. Exhausting the finite schedule
pool stops new proposals for that binding. Neither condition establishes the
physical limit of a GPU. A changed search space or runtime needs fresh local
qualification.

### Learning where direct probes were too optimistic

New generation scopes include `ttft_feedback=paired-width-v1`. The
[CPU model](../ironmule/ttft_feedback.py) compares a nomination's direct
probe with its two subsequent HTTP orders. The independent watcher
reconstructs this example after completing both orders. Every new
search starts from the authenticated active decision. The runtime,
device, exact parent, protocol and optional CUDA header must match.

For each width 2, 4, 8 and 16, the model separately tracks median and
p95 first-token latency and output rate. Direct latency samples are
pooled within the width. The throughput forecast uses the measured
12-token time plus 108 estimated decode steps. Each forecast compares
the slower proposal repeat with the faster reference, separately per
metric. The specialized probe is recorded for diagnosis. The observed
target is the smaller gain from the two HTTP orders. Ratios are in log
units, with positive values always indicating improvement.

A completed veto with matching answers and token counts contributes
one vector of twelve errors. The
controller clips each signed error to ±log(1.20), averages up to 24
matching vectors with four zero-error priors and keeps the positive
part. Only an unexplained shortfall raises a search score. The penalty
is the mean of the average and maximum remaining shortfalls. It
applies to new combinations, ranking and repeated finalists. This
does not adjust reported HTTP metrics, throughput floors or the
qualification decision. A promotion or rollback starts a fresh fit.

The decision stores both observed orders and the forecast. The next
proposal includes the number of examples, twelve corrections and the
digest of the ordered history. Replay checks these values against
the preceding verified decisions. A type change such as replacing a
zero measurement with a Boolean invalidates the comparison before
commit. Incomplete attempts, imports and
different bindings cannot contribute training data. Older studies
retain their original scoring and replay behavior.

## Serving, rollback and recovery

```bash
python -m lab.portable_gpu.cuda_dream "${trial[@]}" --action serve
# Optional supervision with a new endpoint after a verified withdrawal
python -m lab.portable_gpu.cuda_dream "${trial[@]}" --action serve --resume-parent
# After stopping the server, withdraw the current winner if necessary.
python -m lab.portable_gpu.cuda_dream "${trial[@]}" --action rollback
python -m lab.portable_gpu.cuda_dream "${trial[@]}" --action status
```

Serving prints a private loopback URL and the generation identity. The
managed worker runs its startup check again. For example, a map of
`[0, 8, 32]` needs 2 + 4 + 8 correct replies and new launches at four
and eight columns. Earlier qualification counts cannot satisfy these
checks. A startup failure withdraws
the broken champion and tries its parent. A failure during use withdraws
the champion and propagates the error. The next launch starts at the
parent. With no champion left, the original uses full logits and individual
prefill. Learning, serving and rollback use an exclusive study lock.
A missing or corrupt authenticated history blocks activation. Do not copy
an activation pointer to a different machine.

The [supervisor](../lab/portable_gpu/managed_worker.py) checks the authenticated
revision every ten seconds alongside worker identity and health. With
`--resume-parent`, it may reopen the immediate parent only after confirming
the exact managed withdrawal. If that parent fails its own startup check,
its separate signed withdrawal must match before the next ancestor can
start. The supervisor emits a **new loopback URL** after a successful
startup check. Clients must reconnect. Requests are never replayed. A broken
original, unexpected revision or missing commit stops recovery.
This flag handles worker failures while the supervisor is
running. Restarting a terminated supervisor still requires launching it.

For the [paired-prefix trial](KERNEL_PROFILE.md#checking-the-5526-worker-before-a-new-device-study),
startup includes two 55/26 pairs after the two equal-length requests.
During service the supervisor checks the CUDA header and both panel
identities against the local trial. It compares all five profile counters
with the **last accepted poll**, including the completed prefix count.
A counter reset, missing field or substituted panel triggers withdrawal.
An idle poll, an in-flight submission or a cancelled request may leave
these counts unchanged. G1 and the original must remain free of candidate
profile markers. These checks do not assign performance credit.

The following audit uses a private copy for corruption, hardware-identity
substitution and import checks. With an active champion,
`--exercise-worker` starts the real champion, injects a managed session
failure, attempts an older restore and starts the actual parent. Leave
that flag out for a journal-only audit.

```bash
python -m lab.portable_gpu.generation_audit "${trial[@]}" --exercise-worker
```

### Recovering the active generation

The [champion store](../lab/portable_gpu/champion_store.py) keeps a private
`.revision` file beside each local pointer. It authenticates the exact
state, including the last decision and revision. A veto can change the
revision while keeping the same active binary. Replacing either file
on its own with a previous valid version blocks both loading and committing.

Under the same directory lock, a transition first records the old state
and the single intended successor in the receipt. It then replaces the
pointer and finally confirms the successor. Each write is atomic and
synchronizes both the file and directory. After an interruption, only the
authenticated pointer chooses which side of that prepared transition
survived. The next open verifies the journal and artifacts and closes the
pending receipt. An already withdrawn worker stays blocked, even if the
pointer still names it. Uncommitted observations cannot promote themselves.

Only a scope without a local decision can initialize a missing receipt.
Keep a consistent private backup of the study directory, the original key,
both pointer files, withdrawal seals and frozen builds. Keep these files
outside portable exports. The private audit also removes the receipt on
a disposable copy and verifies that loading stops. Older studies without
receipts retain their own runtime and evidence. Use their pinned code
for historical inspection and qualify the new runtime locally.

This detects an older database missing the committed event or an isolated
rollback of either pointer file. There is no independent external clock
or monotonic counter. Restoring both private files to a matching older
pair or restoring the entire directory together is outside this guarantee.

### Finishing a trial after a process exit

For new studies, the controller starts in a private `pending-<number>`
directory under the study lock. Its authenticated `.entry` binds the
runtime, device, trial number and starting snapshot. Before committing,
the controller checks the raw files against the actual inputs to its
decision. The decision binds their exact bytes, including the generated
code, calibration, specialization timings, both orders of A, B and AA,
and the startup evidence for a successful candidate. The protocol name
is `committed-trial-v1`. Earlier exported trials keep their original replay
rules and need fresh local qualification on this runtime.

On restart, a learning invocation that finds unfinished work handles
that work and returns. Invoke learning again to request a new trial.
Serving and rollback resolve a pending trial before their usual checks.
Use the following [CPU recovery command](../lab/portable_gpu/generation_recovery.py)
with the original private files, experience directory and source version.
It requires no compiler, model or GPU. The second command optionally
publishes a verified ZIP to a new path while preserving any operator
`status.json`.

```bash
STUDY="$WORK/generations"
python -m lab.portable_gpu.generation_recovery "$STUDY"
python -m lab.portable_gpu.generation_recovery "$STUDY" --bundle "$TRANSFER.zip"
```

| Result | Meaning |
| --- | --- |
| `clean` | No pending trial directory. This alone says nothing about worker health. |
| `interrupted` | The original pointer survived. The raw files remain in `interrupted-<number>`. An uncommitted append stays in private memory and earns no record. |
| `failed` | The journal recorded a failed worker. Diagnostics remain in `failed-<number>`. |
| `recovered` | The signed pointer already committed a pass or veto. Independent replay succeeded and the complete trial was published under its number. |
| `recovered-local` | Local replay succeeded. A rollback, worker failure or transport size limit prevents a complete study export. |

Recovery can recreate the derived `after.json` and journal export only.
Missing or altered measurement inputs, conflicting completion files,
unknown identity or overlapping pending trials block publication. Keep
the private directory intact for diagnosis. The CPU command can finish
the original device's pending trial after a device switch. It grants no
authority to the new device.

The optional ZIP covers the branch of the most recent numbered trial.
Each trial and its predecessor must belong to that exact local scope.
Only the confirmed journal dependencies and their blobs travel. This
allows interleaved trials on different devices to keep separate histories.
Backups still include the entire journal. The regular bundle command
below expects a single complete series.

An interrupted **withdrawal** is a separate transition. A sealed
withdrawal immediately blocks the old worker. The next matching
Dream learning, rollback or serving command can verify the signed
withdrawal request and finish the exact transition to the direct parent.
An immediate retry during the prepared swap reuses the original request.
After a completed transition, each further explicit rollback requests
another generation. Check the active revision before requesting one.
An invalid withdrawal marker continues to block activation. Keep the
markers and `.entry` files private along with the other recovery data.

## Interpret the results

The [records report](../lab/portable_gpu/generation_records.py) separates
the two seeds, parent identities, loads, metrics, accepted results and
vetoes. It follows the authenticated local revision for each scope and
excludes abandoned appends. A peak in a vetoed trial is diagnostic. Compare a new candidate
against its fresh same-order controls. An old scalar such as 355.58 tok/s
is insufficient as a baseline on a different run. Do not compound
percentages across unstable conditions to claim an end-to-end gain.

Each trial directory contains before/after snapshots, the calibration,
proposal, generated code, verification, worker data, the full HTTP archive,
the independent verdict and a portable journal. Partial runs may lack final
files. Replay a complete trial with the following command.

```bash
python -m lab.portable_gpu.paired_watch < "$RUN/archive.json"
```

For separate kernel synthesis and routing experiments see [CUDA synthesis](SYNTHESIS.md).

The measured experiment applies to one pinned model and the finite
18-shape reduction search with paired input processing. The generator does
not rewrite arbitrary source or modify the language model's weights.

For a complete, uninterrupted export starting at generation zero, run
[the CPU verifier](../lab/portable_gpu/verify_generations.py) on the folder
containing the numeric trial subdirectories and `status.json`. To produce
that file, redirect the output of the separate `--action status` invocation
after the last trial. Use a sequence with no intervening live rollback or
failed infrastructure event. The verifier checks the export, every arm,
predecessor, verdict, learned threshold, canary and final winner. It imports
into a new temporary directory and asserts that no serving authority was
transferred. A portable replay checks consistency and cannot authenticate the
measuring host.

```bash
python -m lab.portable_gpu.verify_generations "$WORK/generations" --records --explain
```

The optional `--explain` flag adds a `diagnosis` to each verified trial.
It gives the training count, any unseeded choice, the effective strict
gain thresholds and the throughput and first-token results for A, AA
and B in each order. Gains are fractions. A positive TTFT gain means
less waiting. `repeated_losses` requires a regression of the same metric
at the same load in both orders. `loss_at_least` gives the smaller loss.
Single-order regressions can still veto a trial. The complete reasons
come from the independent watcher. No diagnostic changes a decision.

The optional `--records` flag rebuilds `historical_records` from verified
verdicts. It ignores any supplied `records.json` and keeps the original
binary, each parent, seed, load, metric and outcome distinct. Historical
records have no effect on the receiving machine's active champion.

### Transferring a completed study

Use the [bundle tool](../lab/portable_gpu/generation_bundle.py) after
writing the final status. Choose a new archive and a new destination.

```bash
python -m lab.portable_gpu.generation_bundle pack "$STUDY" "$TRANSFER.zip"
# At the receiver, obtain the printed SHA-256 through a trusted channel.
python -m lab.portable_gpu.generation_bundle unpack "$TRANSFER.zip" "$NEW_STUDY" "$EXPECTED_SHA256"
```

Packing and receiving each replay the decisions and the numerical
checks. The archive carries the files required for replay and one final
portable journal. Local keys, databases, private backups, native images
and logs stay at the source. Each file is limited to 8 MiB, with up to
128 MiB for the journal and 192 MiB overall before compression. A layout
adds two arrays of 14,647,296 bytes each. A frozen MMVQ check also
records 1,447,108 bytes of floating-point results as base64 in the
trial report and in its journal copy. A receiver first verifies the
external digest, stages the data privately and publishes a directory only
after successful replay. It still needs its own local qualification.

### Limiting an unattended A40 study

The [dated study guard](../lab/rp/bounded.py) requires a provider adapter
with a complete inventory, a price quote, a deadline for PID 1 and a
separate server cutoff. It locks the cumulative ledger, rounds prior
costs up to cents and reserves USD 1.43 before a single create request.
The maximum work period is 80 minutes. Termination runs on exit and
requires two empty inventories with zero hourly spend. A disputed
reservation stays blocked for reconciliation. These checks apply only
to callers using the guard. The standalone Dream CLI cannot manage a
provider account.

## Learning from repeated first-token slowdowns

A strategy can win on pooled TTFT while losing at one concurrency level or
on mixed requests. New trials bind `panel_feedback=paired-panels-v1`.
The CPU model keeps separate medians and p95s for four regular widths and
the mixed panel. In each cell it compares the least favorable repeated
direct-probe gain to both HTTP measurement orders. Only a slowdown over
one percent in **both** orders can add a warning. A warning cannot give a
candidate a bonus. The watcher retains its independent zero-regression
check, including smaller losses and losses seen in only one order.

Each warning uses the less severe HTTP regression, caps the overestimate
at log(1.20), then shrinks the average toward zero with four zero priors.
The fit uses up to 24 different vetoed plans for the current local parent,
protocol and frozen worker. It separates the two burst modes. A different
CUDA header alone cannot discard this warning. The search applies the
larger of the old header-specific penalty and the uncovered panel warning
when choosing probes and finalists. It resets after promotion or rollback.
The fit estimates risk for a combination of settings and cannot identify
the cause of a slowdown. Old measurements remain readable with their
original search protocol. They cannot train a new runtime automatically.

## Watch a study locally

From the checkout, run this on a local CPU with read access to a CUDA Dream
study. Choose a free port, then open the printed loopback address.

```bash
python -m lab.portable_gpu.dashboard "$WORK/generations" --port 8765
```

This German-language view checks for new trial directories every five
seconds while the page is open. It reports an unfinished trial as pending.
Completed trials are independently replayed from immutable copies of the
HTTP evidence and the portable journal in a temporary directory. A missing
or damaged comparison clears the scores. Replay can take several seconds
for a large study. Prefer a separate CPU for monitoring during a benchmark.
The view also works on an unpacked, contiguous study beginning at generation
zero. Interrupt the command to close the listener.

The displayed best generation describes the measured sequence. It cannot
tell whether a worker is still running, whether an operator later rolled it
back, or whether the underlying inputs originated in a simulation. Use only
studies of known provenance. A rollback breaks the continuous chain and
requires separate records. The observer never reads the live database, keys,
or server logs. Only the page and aggregate results are exposed on loopback.
It has no billing connection, start button or activation authority. For
request-level telemetry from an ordinary running server, use its own
[`/live` view](../README.md#connect-an-app).

## Native-first worker submission

In a fresh private trial with `stream_dispatch=native-first-v1`, a dual-layout candidate sends the initial batch to the worker before starting its stream consumers. The original and the reduction-only parent retain their previous submission order. Only the opted-in candidate records the offsets from each group's queue decision to batch entry, the optional drain, pipe submission, consumer readiness and the first processed worker frame. The watcher checks ordering, initial consumer count and the elapsed wave boundary. These offsets cannot substitute for client TTFT.

A candidate using the split mode 3 must exercise its lead in each order's mixed wave of 16 requests. The two-request wave alone cannot qualify it. Legacy receipts retain their original contract. The first 35B study under this binding ended at the parent veto, so only model-free loopback tests exercised the changed submission path in that study.

## Bounded admission before long prefill

In the `first-long-v1` trial a compact, grouped worker processing a single prompt longer than 64 tokens can check for additional input after the first empty admission. It tries up to eight times at 250 microsecond intervals, checks cancellation and the deadline again after sleeping, and initiates no retry at or beyond two milliseconds. The operating system may resume a sleeping thread after that point. A scheduler wait for queue depth one disables this worker wait. The original, short mixed prompts and ordinary serving keep their existing behavior.

The independent watcher checks cumulative integer counts for eligible checks, empty first admissions, successful retries and the maximum retry offset. Each HTTP wave has its own counter deltas. A retry requires an initial singleton and a successful retry needs a streamed arrival. The watcher rejects changes on the mixed short panel, counter resets and offsets beyond the bound. A successful retry says that work arrived. It cannot by itself establish that the model paired those prompts or that throughput improved.

The AMD-host study used native-first submission on all three paired successors, with separate client and worker clocks. The new G1 and both G1 controls in every successor trial used the bounded admission policy. Each successor ran its own compiled code. The worker receipt and scoring are tied to the measured runtime and the local parent.

## Paired dispatch and two activation slabs

The paired-first-v1 generation profile requires first-long-v1, native-first-v1, the matched J8 and J16 layout and the FIFO wait map. The strategy descriptor binds dual=true to the exact generated header. On eligible routed fused Q4_K tiles at shape 512×2048 on SM86, a second Q8 activation buffer allows two barriers per iteration, preserving the order of the dot products. The device oracle requires 45,120 shared bytes for J16 and 43,040 for J8 in the new kernel. The stock controls require 42,048 and 40,992 respectively. Historical descriptors keep their own digests.

The trial starts consumers for the entire accepted FIFO suffix after the pipe write. Later stream joiners start with their first frame so an unserved request can return to the queue. Strategy reads copy only the current strategy. The bound GGML worker reads its constant configuration directly and keeps full identity checks at startup and completion. A dispatch record adds second_us, the offset of the first token of the second distinct member, measured from the FIFO decision. Zero is reserved for singletons. The independent watcher checks counts, order and wave duration. Qualification still uses client timing.

The CPU search compares each two-request wave with the best corresponding control for p95 and projected duration. It learns a separate loss margin by burst mode when both HTTP orders agree on a loss. These projections rank proposals only. Every new candidate must pass both HTTP orders and all per-load, mixed, correctness and device checks locally.

## Load-aware search

The `load-aware-v1` profile extends the paired SM86 study. Each fresh journal must qualify its parent on the current GPU. A validated summary of an earlier study can seed the search order. Keep the journal and the private advice store local. After independently replaying the previous study, obtain the expected digest from its trusted aggregate and use the same binding for the lifetime of the journal.

```bash
mkdir -p "$PRIVATE"
python -m lab.portable_gpu.load_advice "$PREVIOUS/measurement.json" \
  --sha256 "$EXPECTED_SHA256" --store "$PRIVATE" > "$PRIVATE/advice.json"
export IRONMULE_LOAD_ADVICE="$(cat "$PRIVATE/advice.json")"
```

The compact record contains a source digest and settings from load panels that cleared all seven metrics in both orders. It carries no worker, model weights, hardware identifier or authorization to serve. With no advice, the search uses its default order. A changed runtime needs a separate journal.

The planner compares 8, 16 and 32 blocks per stripe with packing off and on. It repeats these six combinations in reverse order between two frozen controls. Wrong outputs, a changed compact count or a mismatch in either staggered split exclude the entire pair. For each of 2, 4 and 8 CUDA columns, the slower repeated decode cost times 1.01 must beat the faster control to substitute a new stripe in a composed map. Other widths use the original launch. These are execution shapes observed inside the kernel. A wave of 16 HTTP requests can produce several smaller shapes.

A distinct combination gets two new measurements. The best eligible proposal for each packing mode can also try `late-bins-v1`. On an eligible cold late arrival the scheduler changes the assignment of unused sequence IDs in groups of equal prompt length, preserving the original jobs, prompt order and output association. Both 2+14 and 10+6 splits must exercise the change in both probes and the frozen confirmation. HTTP counters record actual use separately. When no placement is eligible, the ordinary assignment applies.

The optional odd-prefix rendezvous operates only with a zero FIFO wait map and a bound paired layout. It can check for a missing long-prompt partner before the first frame, within a single two-millisecond window. Short mixed prompts receive no extra wait. The watcher checks the time window and counters independently of the HTTP latency measurements.

Candidates must protect projected long decode throughput and improve the mixed score to adopt a late placement or switch off burst. Estimates affect nomination only. A complete HTTP trial compares each successor with the immutable G1 twice in each order. The per-load safeguards, learned throughput floor, TTFT goal, exact answer checks, device oracles and perplexity bound still apply. The selected image embeds a fixed policy and dispatches by observed shape. Search, compilation and promotion run in a separate experiment. The serving worker does not rewrite itself while answering a request.

## Learning an arrival split

The `observed-split-v1` profile adds one direct arrival pattern to the two fixed controls. Use the complete, privately replayed evidence from a compatible study. In that directory retain the original compressed trials, audit, `measurement.json` and either `mixed.json` or `timelines.json`. Check the expected digest against the trusted summary before using it. In a separate journal and a clean shell, prepare the optional inputs before starting a layout search.

```bash
set -eu
mkdir -p "$PRIVATE"
advice=$(python -m lab.portable_gpu.load_advice "$PREVIOUS/measurement.json" \
  --sha256 "$EXPECTED_SHA256" --store "$PRIVATE")
prefix=$(python -m lab.portable_gpu.load_advice "$PREVIOUS/measurement.json" \
  --sha256 "$EXPECTED_SHA256" --store "$PRIVATE" --stagger)
export IRONMULE_LOAD_ADVICE="$advice"
unset IRONMULE_STAGGER_PREFIX IRONMULE_STAGGER_FEEDBACK
if [ "$prefix" != null ]; then
  export IRONMULE_STAGGER_PREFIX="$prefix"
fi
```

The measured dispatch counters supply the initial size of a single group of 16 mixed requests. Candidates for the extra probe are sizes 5 through 8 with support from both measurement orders. Only a compact setting and an integer need to reach a new experiment. Keep these inputs fixed for that journal. A new GPU must still qualify a local parent. Without a supported split the ordinary load-aware search remains available.

Each device probe retains its original 2+14 and 10+6 output hashes. The added wave records a separate hash, 16 first-token times, elapsed time, the pair count and the short-kernel counter. The scheduler may try a policy that starts all complete equal-length pairs and reserves the unpaired requests for the next normal admission. It is eligible for a cold, partial group of heterogeneous short prompts within one request of the observed prefix. It does not sleep or use future arrival data. Without later arrivals the remaining jobs still run. Active sequence states stay in place.

The search tests the ordinary, late-placement and pair-first variants separately. A new action needs activation in both direct repeats and the final compiled confirmation. Timing estimates can only nominate a challenger. The HTTP watcher checks actual use separately, including the feasibility of the reported counts given the arriving prompt lengths. A recorded worker dispatch need not correspond to a single GPU batch. Real HTTP traffic is never forced to reproduce a 7+9 split. The original response checks, speed floors, both orders and rollback protections still apply.

### Retaining a verified split after output divergence

The optional follow-up search uses two pinned private studies. A split observed in both orders of the latest study takes priority. Otherwise the earlier study must independently support the split in both orders and the latest study must show that same split again. Two one-sided observations cannot establish a new split. Keep the two original measurement directories and the local memory store separate. Obtain both SHA-256 values from your trusted, independently replayed summaries.

```bash
set -eu
unset IRONMULE_STAGGER_PREFIX IRONMULE_STAGGER_FEEDBACK
prefix=$(python -m lab.portable_gpu.stagger_history "$LATEST/measurement.json" \
  --sha256 "$LATEST_SHA" --prior "$PREVIOUS/measurement.json" \
  --prior-sha256 "$PREVIOUS_SHA" --store "$PRIVATE")
advice=$(python -m lab.portable_gpu.load_advice "$LATEST/measurement.json" \
  --sha256 "$LATEST_SHA" --store "$PRIVATE")
feedback=$(python -m lab.portable_gpu.stagger_feedback "$LATEST/measurement.json" \
  --sha256 "$LATEST_SHA" --store "$PRIVATE")
export IRONMULE_LOAD_ADVICE="$advice"
if [ "$prefix" != null ]; then
  export IRONMULE_STAGGER_PREFIX="$prefix"
  if [ "$feedback" != null ] && [ "$(printf '%s' "$feedback" | python -c 'import json,sys; print(json.load(sys.stdin)["split"])')" = "$prefix" ]; then
    export IRONMULE_STAGGER_FEEDBACK="$feedback"
  fi
fi
```

The feedback reader requires two or three distinct complete vetoes, two packing modes per search and both repeats. It compares each changed configuration to its ordinary counterpart with the same CUDA layout and launch parameters. The original, 2+14 and 10+6 output checks must match. Only a consistent divergence confined to the added split can exclude the deferral action for this study. No raw tasks or device identifiers need to be sent to a worker.

The resulting `observed-split-v2` search retains the direct split itself. It spends the vacated probes on an additional CUDA grid for one previously strong width if both local uniform probes beat the faster control with the usual 1.01 factor. Other columns inherit the parent's grid. It skips duplicate maps. A new combination must repeat, match outputs, protect projected decode throughput and improve the local mixed score before nomination. The 30-probe ceiling, both original waves, no-burst counterprobe, full HTTP trials, independent watcher, quality gates and device-local rollback remain in effect. An advisory cannot authorize serving. Start a fresh experimental lineage for a changed runtime and retain the original one.

The retained-split study records isolated launch comparisons in its private evidence. The time to first token on a direct probe starts at the beginning of the wave. The paired HTTP clients measure from the shared wave barrier to the first token for each request. A probe timing or a single supported width cannot authorize serving.

### Comparing dispatch patterns with measured HTTP outcomes

The post-run analysis in the delivered source reads the trusted measurement and verifies each referenced bundle before calculating the two mixed wave durations. Run it from the source directory with the extracted evidence directory and a trusted SHA-256 digest.

```bash
PYTHONPATH=. python -m lab.portable_gpu.stagger_outcomes "$STUDY/measurement.json" --sha256 "$EXPECTED_SHA256"
```

Each row reports the candidate's actual FIFO groups and both independent controls. Durations are ordered by widths 16 and 2. Positive time differences mean slower completion. For the pooled output rate the comparison uses a single complete faster control with the same output lengths. Combining the fastest individual waves of different controls would invent an unattained rate. The report is diagnostic only. It cannot change a watcher decision or authorize serving.

## Joint decode after staggered arrivals

If one batch starts before all requests are ready, its active streams may be one token ahead of the newcomers. During their prefill, the early streams' first tokens are already waiting in the next decode call. The experimental scheduler can append the newcomers' first tokens to that call. It leaves prompt ordering, slot ownership and delivery of the first token unchanged. No wait is added to collect more requests.

The scheduler takes this opportunity only once. It requires at least three early and two late streams, at most 16 in all, short prompts and short generation limits (2 to 64 tokens). Every stream must have produced its first token. Cached, cancelled, finished, speculative or non-contiguous groups take the original path. The synchronized version can change floating-point results. It must pass the complete output and accuracy checks before promotion.

The previous study must show repeated losses on staggered arrivals and repeated gains on complete batches in both test orders. Recreate this advice with the extracted Mixed-Retained evidence package as PREVIOUS.

```bash
python -m lab.portable_gpu.join_history "$PREVIOUS/measurement.json" \
  --sha256 fcf17f4b2b7a29f64c43d992ba8e22f61d4b17e13d32818814167a152981826f
```

The compact JSON can be supplied as `IRONMULE_JOIN_ADVICE` in the isolated lab alongside the original load advice, retained split and pairing exclusion. The prior and current study identities stay separate. Missing evidence leaves the earlier search unchanged. An inconsistent binding stops the trial.

The CPU planner may spend one repeated proposal per packing mode on the new schedule. The candidate must beat its matched anchor in mixed scoring while protecting projected decode throughput. It must agree on each output digest and activate on 10+6 and 7+9 while leaving 2+14 alone. The maximum remains 30 direct probes per search including matched no-burst runs. Confirmation repeats the checks with the compiled strategy in the frozen image.

Only the HTTP comparison can advance a generation. The watcher checks the number of synchronized steps and early and late stream counts against queue events, timing, prompt lengths and prefill calls. A candidate carrying the join flag must actually use it on the mixed wave in both orders. Naturally occurring HTTP arrivals can differ from 7+9. Direct timings start at wave start. HTTP time to first token includes the delay from the shared wave barrier to each client sending its request. The device, model, throughput, latency, accuracy, recovery and rollback checks remain in force.

## Streaming a partial FIFO group

The previous experiments ruled out moving unmatched prompts and synchronizing the first decode. Each intervention changed the direct 7+9 output fingerprint in all twelve assigned probes. The next experiment leaves both actions disabled. The model still receives the two fixed splits and the additional 7+9 probe with separate output checks.

The cutoff comes from a verified comparison in which four partially filled 16-request waves lost to G1, including 7+9 in both orders. The smaller partial wave and a full wave won. The lowest observed losing width was six, seen once. The sample is small. This is a reason to run an experiment, with no causal claim. Recreate the input after independently verifying the preceding Mixed-Join study.

```bash
python -m lab.portable_gpu.partial_history "$PREVIOUS/measurement.json" \
  --sha256 0a9a239da45c91aa1282b62e91003bb73992a039470501aed332496d4e85cf3d
```

The compact JSON becomes `IRONMULE_PARTIAL_ADVICE` in the isolated lab. Keep the prior load advice, retained split and pairing exclusion. Conflicting advice stops the trial. A new search can also drop the stripe override at two CUDA columns while preserving both wider settings. The alternative must improve the slower of two repeated two-column measurements, the mixed score and preserve the original decode projection guard. No repeated loss on a specific machine can grant permission to serve elsewhere.

The HTTP scheduler considers the additional rule only during an existing no-wait FIFO scan with a dual layout and burst enabled. For one to three initial streams, a validated snapshot with at least the learned threshold but fewer than 16 short requests can leave the suffix in FIFO for ordinary stream admission. The rule uses the current queue alone. Full batches and smaller groups take their original path. Cancellation, deadline, compatibility and capacity checks still apply.

The watcher verifies the held suffix against the stream that actually joined, including order and enqueue timing. A candidate assigned this rule must activate it in at least one of the two measured mixed comparisons. Every original per-load throughput, latency, output and accuracy constraint still applies to each order separately. The per-request timing starts when the client issues its request. The direct 7+9 test has a shared wave clock. An offered width of seven need not correspond to seven requests in the first native call.

## Protecting long waits while ranking CUDA programs

The Mixed-Tail trial retains the FIFO cutoff learned in Mixed-Join. The two older interventions that changed output for 7+9 remain excluded. Mixed-FIFO now supplies two extra observations. Its final successor improved all three throughput measures at every tested load and reduced mixed median TTFT in both orders. It increased mixed P95 TTFT in both orders and four-client P95 TTFT in one. Reconstruct the small advice record using the verified Mixed-FIFO evidence.

```bash
python -m lab.portable_gpu.tail_history "$PREVIOUS/measurement.json"   --sha256 11a9cf5df4054bf0404b8692358e5c926635b67cfb038aeb73cafdb368722ee4
```

The lab binds the result as IRONMULE_TAIL_ADVICE alongside the existing FIFO, load and staggered history. The search compares the worse local candidate repetition with the faster local reference for each prompt group separately. Only positive log ratios of first-token tail times add cost. The highest such cost across the two four-client waves gets weight one half. The maximum over the two full mixed waves, the two fixed staggered splits and the extra 7+9 split gets weight one. These fractions reflect how often the last trial lost the corresponding HTTP comparison. They convey no timings from other hosts.

Each packing mode can spend an optional pair of probes on native dispatch at four CUDA columns if the local finalist uses stripes at four and at least one other width. The two other widths retain their settings. The new map must strictly reduce the worst four-client P95 across the two waves and two repetitions, improve the mixed ranking and preserve the decode projection. The no-burst pair and all distribution and throughput guards remain in force. Direct probes only rank candidates. Both natural HTTP orders, both local controls and the independent watcher are required for qualification.

## Earlier FIFO joins after the first write

After the first command, the scheduler can send requests already in the queue before it starts the original group’s reader threads. The additional poll has no gather delay. It checks placement, token budget, deadlines, cancellation and queue order. It only targets odd initial groups of long requests or validated short suffixes held by the previous partial policy. Joiners remain provisional until the worker has either served them or returned them to the scheduler.

The experiment retains the earlier tail and FIFO policies. Reconstruct the additional evidence from the verified Mixed-Tail archive with the following command.

```bash
python -m lab.portable_gpu.early_history "$PREVIOUS/measurement.json"   --sha256 aa8d630340b03e0c8b8b18adb27744f1376560cb12ef88a594a86270bfc9c01c
```

Only eligible no-wait HTTP successors can activate the additional poll. The watcher requires successful transfer before reader startup and verifies the enqueue offsets and identity matches after handback. An assigned candidate needs a real early write across the two orders as well as a real partial stream activation. The unchanged quality, throughput, median latency and tail latency checks apply independently in both orders. Direct probes and local pipe tests have no vote.

## Selective triples for odd runs

This isolated study only considers the new action when the previous queue, dual-layout, early-dispatch and 7+9 evidence profiles are bound. The CPU controller tries the option separately on the local winner of each packing mode. It spends the former optional native four-column probes on two observations of each new candidate. The original probes, paired counterchecks and no-burst search stay in the 30-probe budget. Direct probes cannot promote a candidate.

In a run of at least three cold prompts of equal length between 43 and 64 tokens, one triple can replace a pair and a singleton when the run length is odd. The remaining requests keep their original sequence IDs and adjacent pairs. At these lengths two requests fit within 128 prompt rows, three exceed that boundary. The odd triple stays within the native batch and context bounds. This path is separate from the earlier wait for a partner on a long request. Cached prefixes and incompatible execution modes cannot use it.

The original short-prompt greedy test is retained. The candidate must additionally preserve held-out greedy outputs at 43, 55 and 64 tokens. Its repeated sorted and staggered tests require exact digests. With seven initial prompts and nine joining after the first token, it must actually use one triple and four pairs. Nine eligible groups then account for 351 to 360 short MMQ launches. Without the selective triple the corresponding checks remain five pairs and 429 to 440 launches. The frozen HTTP candidate receives a veto if assigned but never active. The watcher checks the measured rows, prompt lengths and arrival groups. Neither direct probes nor controls may substitute for its own HTTP evidence.

To reproduce the offline advice, set TAIL to the extracted Mixed-Tail evidence directory.

```bash
python -m lab.portable_gpu.odd_history "$TAIL/measurement.json" --sha256 aa8d630340b03e0c8b8b18adb27744f1376560cb12ef88a594a86270bfc9c01c
```

## Choosing a recovery experiment from rejected mixed studies

The recovery path applies only to the pinned Qwen3.5-35B-A3B task and SM86.
The training data contains observations of the controller. The served model
keeps its weights. All decisions about serving still require fresh local
comparisons. The previous mixed studies are read-only sources of hypotheses.

Use a new private state and build on a dedicated, already provisioned GPU.
Do not start a rental from this example. The command does not check provider
prices, cap charges or arrange a shutdown. Set the budget externally.
Use the normal configuration from the start of this document in a clean shell
without experimental search or worker overrides. Supply one directory per
study, containing its measurement.json, audit.json, g1.zip, g2.zip, retry.zip,
last.zip and the original mixed.json and timelines.json. Use trusted hashes
from the measurement reports. A single supported prior study suffices for
the mixed recovery path. The earlier, independent four-client study is optional.

```bash
prior=(--prior-study "$ODD/measurement.json" --prior-sha256 "$ODD_SHA256")
earlier=(--four-study "$EARLY/measurement.json" --four-sha256 "$EARLY_SHA256")
inputs=("${prior[@]}" "${earlier[@]}")
python -m lab.portable_gpu.cuda_dream "${trial[@]}" "${inputs[@]}" --action status
python -m lab.portable_gpu.cuda_dream "${trial[@]}" "${inputs[@]}" --action learn --rounds 1
```

Use the same arguments on restart and pass the same input arguments to
`lab.portable_gpu.generation_audit`. A three-veto pause survives restart.
The first local qualification compares the new worker to the local original.
After G1, local measurements and verified routing labels drive the next
search. The three historical searches must agree on their physical routing
labels before this fallback can be used. Only a fresh, unchanged local G1
can receive them. The controller regenerates the proposed header for the
local parent, tests new native code and grades both HTTP orders.

### What the controller can decide

* Repeated failures of the additional greedy gate can exclude the selective
  triple. A future explicit triple test records the failing shape and reason.
  The old receipts contain only a boolean. They cannot establish its cause.
* In each packing mode the two-client decode cost and four-client P95 are
  compared with controls from the new local screen. One isolated change
  can restore the native grid for the weaker width. Two measured repeats
  and protection of both widths are required. If that exact strategy was
  already tried, the other width can use the same two slots. A different
  packing mode or burst setting does not count as a repeat. The search keeps both burst
  counterchecks within its cap of 30 direct probes per attempt.
* When the two G1 controls repeatedly differ in pairing and the last
  first token consistently favors more pairs, the scheduler may try one
  FIFO command for an already complete group of 16 short requests.
  At least one validated full suffix must have arrived strictly before
  the recorded end of the initial write. The later reader poll alone
  cannot support this experiment. This is a necessary timing check,
  since the snapshot itself occurs even earlier. The live scheduler
  checks membership and cancellation before the first byte. It adds no
  wait for a future request. The watcher requires observed coalescence
  and six pair calls on the full mixed wave.
* The four-client experiment can poll once after the first native pair of
  a cold triple. It requires two fully replayed studies, both order positions
  and complete controls throughout. A single ambiguous order disables this
  action. The decision remains in local memory. Independently supported mixed
  suggestions can still run. Corrupt or missing input blocks the review.
* A frozen worker with that poll assigned must match a simultaneous four-way
  control on identical tokens and stop reasons for a forced 3+1 holdout.
  Both arms must have two native pairs, 596 prompt rows and at least 78
  layout launches. The forced holdout has no performance vote. At least one
  real catch at width four in the two measured HTTP orders is also mandatory.
  An eight-client hit or a warmup does not count.

The watcher stores both four-client partitions in
`observation.late_pair_orders` when the experiment is configured. An offline
measurement exporter must include those five fields under each corresponding
`raw_recalculation[i].orders[j].arrivals.B["4"]`, even for disabled strategies.
The archive reader reconstructs these fields and the verdict from the raw
receipts. Missing, relabeled or extra observations cannot qualify a trial.

### Recovery after losing an old study directory

If the historical ZIPs are lost, only a withdrawal can use the two digests
without their paths. Omit the earlier digest for a single-study experiment.

```bash
python -m lab.portable_gpu.cuda_dream "${trial[@]}" --action rollback \
  --prior-sha256 "$ODD_SHA256" --four-sha256 "$EARLY_SHA256"
```

This changes the active local revision. The local review journal, generation
history, host identity and code must still match. Imported records cannot
substitute for a local review. Learning and serving always require the full
bound sources. Keep the original and every predecessor for audit.

### Offline first-pair experiment

Run the private review on the pinned study after restoring its complete
evidence directory. The review independently recovers both HTTP orders
from each veto, including the controls and the FIFO records.

```bash
python -m lab.portable_gpu.pair_first_history "$ODD/measurement.json" \
  --sha256 "$ODD_SHA256" --store "$PRIVATE"
```

The command returns a suggestion or abstention for isolated probes only.
The journal links it to the exact triple exclusion. A restart needs the
original receipts. A complete group must arrive after the first write and
the initial scan must guarantee at least one equal-length pair and a mix of
lengths. A control forming more pairs must also have a lower first-token P95.
Every such control must agree. Support must span two distinct successors and
both order positions. One contrary complete group blocks the suggestion.

The lab adapter in [pair_first.py](../lab/portable_gpu/pair_first.py)
uses only the tokenized prefix available now. On an eligible incomplete
mixed prefix with an unmatched prompt, it starts one shortest equal-length
pair. Remaining requests keep their reserved slots. The next admission
combines them with whatever has arrived. No timer is added. Each result
stays attached to the original request. The receipt distinguishes selection,
delivery of the pair and the number of actual newcomers at this admission.

This experiment is outside the serving, generation and promotion paths.
A future trial needs a versioned arm and independent verification of actual
execution in the real worker, prompt rows, output identity and both orders.
In particular the current 7+9 control requires five pairs, while the new
experiment can produce six. Preserve the five-pair check on that control.
Never use an old controller or reinterpret a result from another shape.

### Replaying the isolated CPU worker

The [worker probe](../lab/portable_gpu/pair_first_worker.py) now exercises
the grouped worker, GGUF template, streamed answers and the bridge in a
dedicated CPU process. Its synchronous token callback queues one suffix.
The trace distinguishes that event from the next successful admission.
Only a successful native call with matching token IDs, positions, output
rows and stream IDs can count as a pair. This skips IPC, HTTP and the
actual race between tokenization and execution. There are no timings.

The [review](../lab/portable_gpu/pair_first_study.py) needs the local
suggestion above, its original measurement package and a CPU-only GGML
installation. Set `IRONMULE_GGML_BINDINGS`, `LLAMA_CPP_LIB_PATH` and the
corresponding library search path in a clean Linux environment. Use the
pinned Qwen3.5-0.8B Q4_K_M file. The CPU registry must contain only the
three core libraries and the CPU backend. The two workers inherit an
explicit list of settings and run sequentially under a single state lock.

```bash
python -m lab.portable_gpu.pair_first_study --model "$SMALL_GGUF" \
  --measurement "$ODD/measurement.json" --sha256 "$ODD_SHA256" \
  --store "$PRIVATE" --run
```

With a matching observation the command replays it without generating more
tokens. Omit `--run` to require existing results. The alternative
`--receipts DIR` reads worker outputs `44021.json`, `44117.json` and the
matching pre-run source manifest `pinned.sha256`. Keep that data private.
Receipts are diagnostic data, including when ingested from disk. They carry
no attestation that someone ran the code. The original, unmodified model
and runtime are needed for regrading. A change to the CPU backend or worker
sources rules out reuse of the previous result. Use a separate private
study directory for an independent replication.

The [order verifier](../lab/portable_gpu/pair_first_guard.py) reconstructs
both controls and the candidate from lengths, the release boundary and
verified two-token stops. The review independently renders prompts, checks
the entire answer and stop reason and grades the decoded text. It retains
incorrect answers and control disagreement. A restart verifies the journal,
its dependencies, artifacts and the full result. No CPU record can qualify
a CUDA arm, replace a generation or authorize serving. A GPU study still
needs its own worker, independent watcher, both G1 controls and unforced
arrivals at the HTTP boundary.
