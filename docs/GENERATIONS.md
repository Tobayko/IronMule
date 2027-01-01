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

The [January CPU journal](HYBRID_STUDY.md#replay-the-evidence) replays
rejections and forecasts in its own research domain. It cannot change
the champion. The isolated live worker now stages the learning modules
alongside the runtime and checks their identities against a separate
receiver manifest. An incomplete staging archive stops before a trial.
The [CPU preflight](../lab/portable_gpu/results/live-worker-20270101.json)
bound 371 files, including 21 sources for learning and performance
accounting. Changing Autopilot invalidated the earlier archive as
expected. Rebuilding with just that file and the matching inventory
changed reproduced the new digest. The planner restart was synthetic.
It grants no device trial.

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

## Checking Dream's predictions

Run the public comparison from the repository root with the usual Python environment.

```sh
python -m lab.portable_gpu.dream_replay > dream-replay.json
```

This CPU command verifies the digest of the [compact 35B measurements](../lab/portable_gpu/results/rtx-a6000-dream-inputs-20261226.json).
It recomputes the full training curve, the fixed-count and elapsed-time comparisons,
the matched interactions and the HTTP diagnosis. The [summary](../lab/portable_gpu/results/rtx-a6000-dream-learning-20261226.json)
also records agreement with measured HTTP plans. Checking binary and plan identity
for that last step requires the original private archives.

For maintainers with the original sealed study directories, pass their parent as
`ROOT` and use a new private directory as `STATE`. Keep the terminal ID separately.

```sh
python -m lab.portable_gpu.dream_study --root "$ROOT" --state "$STATE" > full.json
tip=$(python -c 'import json; print(json.load(open("full.json"))["tip"])')
python -m lab.portable_gpu.dream_study --root "$ROOT" --state "$STATE" --tip "$tip" > replayed.json
cmp full.json replayed.json
```

[The study](../lab/portable_gpu/dream_study.py) verifies the chronological index,
audit, cumulative receipts, model, physical devices, controls, quality and active
parent. It links forecasts, measured errors, fit revisions, selections, reverse
checks, service outcomes and counterexperiments in the local experience store.
A changed dependency, missing record, extra record or wrong external ID stops
replay. A new run cannot overwrite that state. Keep private journals and their
keys off shared systems. The compact data can check the calculations alone.

### How an investigation stops

In the native tuner, each one-knob screen records its parent's forecast before
measurement. The log shows actual minus predicted log cost and separate prefill
and decode changes. Two predictive standard deviations mark an unusual result
for diagnosis only. A slower second change can trigger one missing comparison
per tree. For a path from defaults to change A to A plus B, try B alone if the
planner is still open, the arm is eligible and the setting has never been tried.
The interaction compares the effect of B with and without A. Unsupported plans,
output changes, unstable output and crashes count as failures and supply no speed
label. A screen always needs independent confirmation.

[The 35B lab session](../lab/portable_gpu/dream_session.py) has a separate
diagnostic API. A supervisor with a current locally qualified parent, frozen
layout screen and existing worker budget can call
`diagnose_local(args, model, deadline=absolute_monotonic_deadline)`.
The fit comes from `dream_learning.fit(training)` with verified earlier hosts.
This supports the mirrored layout protocol with a 7+9 split. It does not cover
the separate profiled J8/J16 service build. The supervisor owns the resource
deadline, cleanup and evidence retention. The diagnostic has no rental API.

The session checks the active revision, cooldown, device identity and time
before issuing probes. Two parent controls bracket four distinct settings
and their four repeats in reverse. The forecast precedes the first repeat.
A wrong output, changed dispatch, timeout or repeated sample ends the session.
`step` can verify an existing ticket without launching anything. Keep the latest
ticket externally. Report an interrupted worker as a failure. Never re-run an
outstanding request. A completed review grants no qualification rights.
Only the independent Watcher may qualify an actual service comparison.

## Live kernel admission and mixed-load feedback

This private experimental path needs the frozen seed archive and two
fresh device panels. The [builder](../lab/portable_gpu/profile_live_worker.py)
reconstructs the worker from the seed and current sources. The supervisor
pins the release digest before transferring it and holds the study ID,
last checkpoint and ticket digest separately. It supplies all three
anchors to every stage. The process receiving the ticket has no access to
the journal keys. An earlier ticket cannot authorize a new hardware scope.

1. Recheck both panels against the device and the pinned executables. Use
   a separate interpreter on the receiver. The historical mode accepts
   only the closed panel pair and zero HTTP bundles.
2. Run the new G1 against the original. Only a local winner can become
   the parent. Freeze the screen and read its real library digests in a
   separate supervisor observation. Use `frozen_screen` and `screen_pin`
   in the [service](../lab/portable_gpu/profile_live_service.py) with
   the current ticket and preceding verified bundle digest. Keep that pin
   outside the candidate archive for every proposed successor.
3. Before ranking, run a disposable 55/26 prompt check against G1.
   Repeat it for the selected specialization before confirmation.
   Each answer digest must match. In the candidate, the first synchronized
   submission must add 39 J8 calls on 52 rows. The next must add 39 on 29
   rows. Reject extra shapes. The preflights contribute no performance
   samples. The HTTP watcher and the restart canary check the same split.
   These counters measure host submissions and exclude CUDA graph replays.
4. The [receiver](../lab/portable_gpu/profile_live_receiver.py) rebuilds
   the identity, checks the entire chain from G1, and verifies the external
   screen pins. A successful replay grants no import or serving rights.
   Retain each predecessor and require the separate recovery checks.

The [feedback model](../ironmule/ttft_feedback.py) keeps candidate and
control triples for mixed output tokens/s, per-user tokens/s and requests/s,
plus two- and four-client copy output tokens/s. It records matched answers
from passes and vetoes. A changed parent starts a new fit. For a setting
warning, two local vetoes must differ only in stripe or packing. The same
metric must lose to both controls and to the peer in both orders. The loss
must also survive comparing the weaker control for the losing setting
against the stronger one for its peer. The maximum supported penalty is
`log(1.20) / 5`. It applies only when modifying the other setting with
all remaining fields fixed. Keep the largest single warning, so related
rates cannot multiply the evidence. No positive credit or extra attempts
are awarded. The existing per-load latency checks remain mandatory.

Run `python -m pytest -n 0 tests/engine/test_ttft_live_feedback.py tests/engine/test_profile_live_counters.py tests/engine/test_profile_live_service.py`
for CPU checks of the learning rule and the evidence boundaries. These
fixtures exercise the policy and supply no measured throughput.

## Learning from G1 and checking search errors

Run these commands from the source directory in the project environment.

```sh
python -m lab.portable_gpu.dream_parent_replay > parent.json
python -m lab.portable_gpu.dream_regret > search-errors.json
```

The [parent replay](../lab/portable_gpu/dream_parent_replay.py) checks the
digest of 21 projected studies before reading them. The projections came from
full, individually regraded service archives. To extend this history locally
use a trusted transport digest obtained independently of the archive.

```sh
python -m lab.portable_gpu.dream_parent_replay --journal "$PRIVATE/parents" \
    --additional "$NEW_G1" "$EXPECTED_SHA256"
```

An additional transfer must pass the full bundle replay, including the
independent Watcher, both original controls, both orders and all answers.
Only first-generation attempts with the same model, workloads, shape and
generated source are comparable. Runtime and binary hashes remain distinct.
A journal links a complete analysis to its inputs. Restarts reuse complete
local analyses, ignore imported decisions and uncommitted observations,
and reject changed evidence. Resubmitting identical observations does not
increase support. This command never starts a worker.

The [diagnostic](../lab/portable_gpu/dream_parent.py) estimates the risk
that at least one of two p95 times regressed at two clients. It uses
observed prefill counters after dispatch and holds out every run on the
target card. For each order, every other card contributes one average.
Each class gets a half-count. The control ablation drops the grouping
feature and retains order and card weighting. The Brier scores were
0.00339 with grouping and 0.04242 without. Lower is better. Only two
cards showed the signal and each had just one positive peer. The feature
was selected after inspecting the losses. This exploratory result needs
unseen cards and an intervention before any causal claim.

The proposed counterexperiment crosses both seeds and orders with two
unchanged controls, one bounded retry after an empty worker take and
a real singleton check. The plan stops after one sweep. It cannot change
admission, authorize a lease or relax the full HTTP gates. See the
[observations and limitations](LAB.md#2026-12-26--g1-veto-at-two-clients).

The [search diagnostic](../lab/portable_gpu/dream_regret.py) fixes every
strategy's order and selection before scoring the reverse measurements.
It uses one common risk scale across all six settings. The loss from
unseen settings is the best observed cost minus the best available cost.
The selection loss is the chosen cost minus the best observed cost.
Their sum must match the earlier result on every card under both budgets.
Random comparisons retain the full weights of ten subsets and 120 timed
paths, including prefixes cut short by the clock.

## Testing a second take and a new ranking model

The [CPU study](../lab/portable_gpu/dream_take_study.py) reconstructs the
G1 diagnosis and requires the exact one-sweep proposal. A separate
[worker](../lab/portable_gpu/dream_take_worker.py) runs Qwen3.5-0.8B
Q4_K_M on native CPU GGML. The worker has no registration in the product.
It uses one secondary dequeue at most. The two millisecond limit bounds
the **start** of a retry after the first empty take. A dequeued job must
still be delivered if rendering finishes late. The review counts that as
a failure. Time spent waking a thread can also exceed a requested timeout.

Use a new private directory and the CPU-only GGML setup described in
[the worker instructions](#replaying-the-isolated-cpu-worker). The model
SHA-256 must equal `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`.

```sh
export CUDA_VISIBLE_DEVICES=-1 IRONMULE_GGML_GPU_LAYERS=0
python -m lab.portable_gpu.dream_rank_replay --journal "$PRIVATE/experience"
python -m lab.portable_gpu.dream_take_study --model "$SMALL_GGUF" --store "$PRIVATE" --run
python -m lab.portable_gpu.dream_take_study --model "$SMALL_GGUF" --store "$PRIVATE"
```

Omit `--run` for offline replay. To review an existing transfer in a fresh
directory use `--receipts "$RAW" --sha256 "$MANIFEST_SHA256"` instead.
Supply the trusted SHA-256 of `manifest.json` independently. The receipt
digest binds all four blocks and the worker sources. Identical repeated
commands in the same store reuse a completed observation. A prior claim
without a complete result blocks automatic relaunch, even on restart.
A different native backend, model or altered journal invalidates replay.
A transfer is evidence for analysis only. It cannot attest to execution
or grant deployment rights.

The CPU study records the first verified block and a
[forecast](../lab/portable_gpu/dream_take_forecast.py) before running the
remaining blocks. For each requested delay and binary outcome, one
success raises a uniform prior's mean to 2/3 and one failure lowers it
to 1/3. Both orders of the second seed score those frozen probabilities.
The other order of the first seed is excluded from fitting and scoring
the forecast. The [review](../lab/portable_gpu/dream_take_review.py) still
requires all four blocks, exact prompt and answer checks, independent
clocks, chronological token delivery and the correct native counters.
A recorded wait and an actual paired native prefill are distinct events.

The [ranking experiment](../lab/portable_gpu/dream_rank_replay.py) can
also run by itself without a journal. Four archived training cards supply
all fits and nested leave-one-device-out decisions. Each candidate
receives exactly the observations already purchased by the original
search. No selection can add another probe. Failed internal checks
retain the incumbent. The report still scores the rejected ranker on
the same frozen paths. With a journal the fitted model and digest of the
decisions precede the score in separate dependent records. The CPU
intervention and the ranking experiment share storage and keep separate
outcomes. Neither can authorize a GPU trial.

### Testing parallel contexts and forecast selection

The [55/26 study](LAB.md#2026-12-26--two-ready-requests-on-separate-contexts)
is a local follow-up to the specific rejected second-take receipts. The
[study supervisor](../lab/portable_gpu/dream_lanes_study.py) regrades that
parent and the G1 diagnostic before claiming the one allowed sweep in its
journal. Keep the same private store. The second-take evidence can be
restored using the V69 evidence directory and a trusted manifest digest.
The prior digest is also fixed in [the plan](../lab/portable_gpu/dream_lanes.py).
Use a CPU-only build with the same native libraries, model and tokenizer
as the preceding study. Set the two device variables in the shell.

```bash
export CUDA_VISIBLE_DEVICES=-1 IRONMULE_GGML_GPU_LAYERS=0
python -m lab.portable_gpu.dream_take_study --model "$model" --store "$store" \
  --receipts "$proof/prior" --sha256 "$trusted_take_digest"
python -m lab.portable_gpu.dream_lanes_study --model "$model" --store "$store" \
  --receipts "$proof/raw" --sha256 "$trusted_lanes_digest"
python -m lab.portable_gpu.dream_lanes_clock --model "$model" --store "$store"
```

With a completed local store omit both transfer options. No model generation
is needed for regrading. Only an explicit `--run` on a fresh lane study can
launch the three bounded CPU subprocesses. Never use a fresh journal to
retry a spent sweep. Incomplete claims fail closed. Archive hashes verify
integrity given a trusted pin. They cannot certify an external execution
or a physical clock. The local run recorded two forecasts before launching
their respective target blocks.

The [review](../lab/portable_gpu/dream_lanes_review.py) checks identities,
two independent control measurements, exact answers, host call intervals,
step barriers, serial order and overlapping calls. The
[selection rule](../lab/portable_gpu/dream_lanes_meta.py) starts at 50%
per event. It also fits a smoothed success rate per treatment across the
two dispatch directions and one conditioned on which prompt is submitted
first. A change must reduce Brier error separately for both validation
seeds. The resulting probabilities order additional probes by their
weakest predicted event, then by the sum of predictions. At evaluation
time every method gets the same opening, the same controls and the same
two additional probes by count. Coordinate search compares the first
neighbor with the opening before choosing the second axis. The
[clock audit](../lab/portable_gpu/dream_lanes_clock.py) also charges
recorded durations in order without skipping probes. It records dependent
lessons in the same journal. The search cannot authorize a lease, change
the Watcher or install a candidate.

To reproduce the later bound, run
`python -m lab.portable_gpu.dream_lanes_diagnosis --model "$model" --store "$store"`.
It rechecks the verified call traces and the preceding lessons, then
appends a single dependent diagnosis. It cannot change a forecast,
ignore a failed comparison or request a new sweep.

### Replaying the native CPU study

The [native study](LAB.md#2026-12-26--generated-cpu-matrix-kernels-for-55-and-26-tokens)
requires the preceding two-context diagnosis. Start with the same private
store and CPU environment. For a fresh replay, first restore both earlier
CPU receipt directories as described above. The V70 evidence archive uses
`prior` for the first-take study and `lanes` for the second study.

```bash
python -m lab.portable_gpu.dream_native_study --model "$model" --store "$store" \
  --receipts lab/portable_gpu/results/epyc-native-20261226.json \
  --sha256 0d82931fd8965d80546d008ba5012626eb6b5830db4c4f6036faaba76ad14144
python -m lab.portable_gpu.dream_native_study --model "$model" --store "$store"
```

The [supervisor](../lab/portable_gpu/dream_native_study.py) stores a claim
before any work. The CPU profile, screen, expansion forecast, validation,
application forecast, two-control review and lesson depend on their
predecessors. The [additional audit](../lab/portable_gpu/dream_native_audit.py)
records changes for A, B and X separately. Replay verifies the same
dependency chain. An incomplete claim blocks another sweep. Receipts
require a separately trusted digest. Replaying a receipt cannot establish
the time it was originally written.

Only explicit `--run` on a new local study invokes the
[isolated subprocesses](../lab/portable_gpu/dream_native_driver.py).
This is a research path specific to the pinned Linux x86-64 AVX-512
GGML build and objects, a trusted local source tree in the 0.3.38 bindings,
GCC and a matching native environment. It derives a candidate from the
[measured shape](../lab/portable_gpu/dream_native_tiles.py), checks the
[unmodified numerical oracle](../lab/portable_gpu/dream_native_panel.py),
and permits [one bounded extension](../lab/portable_gpu/dream_native_adapt.py)
on the identified asymmetric result. The driver fails closed if the
profile or trigger differs. It cannot install libraries into the service.
The recorded experiment ran through explicitly staged local processes.
Its receipts were subsequently imported for independent regrading.
Automated supervisor sequencing was tested with recorded stage outputs.

The evidence package includes check70.py. It can verify the commitments
and decisions without a model. Its optional `--model` uses the real
tokenizer. With `--native` pointing to the matching upstream llama.cpp
tree it regenerates the source transformations. With `--build` it
recomputes the numerical panel against the pinned original library.
The profiler embeds its original source path. A byte-identical rebuild
requires that same empty build directory and toolchain. Generated native
binaries and model weights are excluded from the packages.

### Replaying selective dispatch

Use the preceding native study store and the same pinned CPU tokenizer.
The [new supervisor](../lab/portable_gpu/dream_selective_study.py) first
verifies the attribution from that study. Reconstruct the frozen CPU
decision and its [post-study diagnosis](../lab/portable_gpu/dream_selective_meta.py)
with the following commands.

```bash
python -m lab.portable_gpu.dream_selective_study --model "$model" --store "$store" \
  --receipt lab/portable_gpu/results/epyc-selective-20261226.json \
  --sha256 caf34fe256339f724be124baa77665cd79559d3bc5f1e712f86699b0a97aeeff
python -m lab.portable_gpu.dream_selective_study --model "$model" --store "$store"
python -m lab.portable_gpu.dream_selective_meta --model "$model" --store "$store"
```

The [plan](../lab/portable_gpu/dream_selective.py) and
[worker](../lab/portable_gpu/dream_selective_worker.py) were pinned at
the claim. Two separately launched worker processes collected the original
records. The review and search implementations are bound at the result.
The faster-control sensitivity and exact random-path analysis are
post-study checks. A receipt import cannot establish when it was collected.
A restart regrades the IDs and verifies the dependency graph. A spent
claim permits recovery from recorded evidence and blocks a second run.
Only an explicit `--run-library` in a fresh eligible CPU lab store starts
the workers. These stages cannot trigger a rental or serving change.

The V71 evidence archive contains `check71.py`. With the pinned model and
native environment, it reconstructs all 43 entries, tries to corrupt a
temporary copy of the receipt, verifies that this blocks new learning
and restores an authenticated backup. See the [experiment and budget
comparison](LAB.md#2026-12-26--selective-cpu-dispatch-on-new-task-pairs).

### Replaying the control diagnosis

Use the preceding selective CPU store, original GGUF and pinned native
environment. The following commands replay recorded clocks. The HTTP
analysis works without a model or network access.

```bash
python -m lab.portable_gpu.dream_noise_http
python -m lab.portable_gpu.dream_noise_study --model "$model" --store "$store" --restore-receipts
python -m lab.portable_gpu.dream_noise_study --model "$model" --store "$store"
```

The [plan](../lab/portable_gpu/dream_noise.py) and
[worker](../lab/portable_gpu/dream_noise_worker.py) were pinned before
collection. The [collector](../lab/portable_gpu/dream_noise_collect.py)
requires an explicit collection option and spends the claim before
running the isolated process. Restoring a recorded trial does not
grant a new attempt. The [CPU review](../lab/portable_gpu/dream_noise_review.py)
reconstructs the time contrasts and regrades the answers.

The [HTTP projection](../lab/portable_gpu/results/rtx-a6000-noise-20261226.json)
contains timings and token counts from verified cumulative archives.
The [manifest](../lab/portable_gpu/results/rtx-a6000-noise-sources-20261226.json)
selects exactly one final archive per study. On the private study host
only, `dream_noise_http.verify_private(root)` can repeat the raw
generation checks. The public projection cannot independently regrade
the original 35B text. The archive replay, wave decomposition and
choice of diagnostic targets are retrospective.

The [study](../lab/portable_gpu/dream_noise_study.py) keeps the CPU result
dependent on its own forecast and the HTTP result dependent on the
verified parent history. Its final entry links both. Neither can install
a plan. The V72 evidence archive includes `check72.py` for offline
reproduction with the source tree on PYTHONPATH. Its optional `--model`
restores 47 journal entries, corrupts each new receipt in a temporary
copy and verifies recovery. [Findings and limits](LAB.md#2026-12-26--which-mixed-wave-needs-repair)

### Replaying the first wave study

The [V73 journal](../lab/portable_gpu/dream_wave_study.py) links
the previous diagnosis to one local claim. Even an interrupted claim
is spent. The [CPU record](../lab/portable_gpu/results/epyc-wave-20261226.json)
stores emitted token ids, timing and native row digests. The
[grouping record](../lab/portable_gpu/results/rtx-a6000-wave-20261226.json)
links G1 telemetry to V72 by trial and period. On the private host,
`dream_wave_archive.projection(root)` reproduces these counters from
the sealed archives. Only the original archives can verify the raw HTTP text.

With the matching source on PYTHONPATH run `python check73.py` from
the extracted evidence directory. Add `--model <local-0.8B-gguf>`
with the same pinned CPU model and GGUF tokenizer dependencies for
full answer replay. This rebuilds 55 entries in temporary storage and
tests recovery from two independent corruptions. No live inference
or paid resources are required. The observer remains a lab tool.
The service, Watcher and rollback path receive no updates from it.
[Study results](LAB.md#2026-12-26--which-clocks-must-change)

### Replaying the HTTP diagnostic

The [V74 replay](../lab/portable_gpu/dream_ready_study.py) joins the
[quality preflight](../lab/portable_gpu/results/epyc-ready-preflight-20261226.json)
to the [HTTP observations](../lab/portable_gpu/results/epyc-ready-http-20261226.json).
It links opaque request digests, native token ids and job clocks to the
recorded workload. The calibration and dispatch claims are each consumed
before execution, including on an interrupted attempt.

Run `python check74.py` from the extracted evidence directory with the
matching source on PYTHONPATH. Add `--model <local-0.8B-gguf>` with
the matching tokenizer dependencies for the complete verification.
It checks the rendered inputs and answers, reconstructs the native
calls, rebuilds 60 entries in temporary storage and tests two damaged
artifacts separately. Replay starts no server or model inference.
The [measurements](LAB.md#2026-12-26--where-nine-followers-wait) are
CPU diagnostics and cannot authorize a production change.

### Replaying the cross-cohort study

The [replay](../lab/portable_gpu/dream_cross_study.py) verifies the
[aborted attempt](../lab/portable_gpu/results/epyc-cross-abort-20261226.json),
the [frozen forecast](../lab/portable_gpu/results/epyc-cross-forecast-20261226.json)
and [HTTP receipts](../lab/portable_gpu/results/epyc-cross-http-20261226.json).
The [topology check](../lab/portable_gpu/dream_cross_proof.py) reconstructs
both cohorts through EOS. The [cost analysis](../lab/portable_gpu/dream_cross_cost.py)
checks the critical leader and the interval in which the first follower joins.

From the extracted V75 evidence directory with the matching source on
PYTHONPATH, run `python check75.py`. Add `--model <local-0.8B-gguf>`
with the matching tokenizer dependencies for the complete check. It rebuilds
the earlier receipts, checks 384 streamed responses, damages and restores
the failure, forecast and raw observations separately, then records the
follow-up diagnosis as entry 67. No HTTP server, inference, GPU or remote
account is required for replay. Local timestamps only establish local order.
[Study and boundaries](LAB.md#2026-12-26--sharing-the-fourth-prompt-call).

### Replaying the fixed-slot study

Extract the V76 evidence and source archives separately. Put the
extracted IronMule source directory on PYTHONPATH. From the evidence
directory run `python check76.py` to verify the recorded forecasts,
controls, held-out scores, timing bound and archived A6000 shapes.
With the matching local Qwen3.5-0.8B Q4_K_M GGUF and tokenizer
dependencies, run `python check76.py --model <local-0.8B-gguf>`.
This also regrades the responses, reconstructs the chain in temporary
storage and recovers three separately damaged artifacts. No model
inference or network access is needed for replay.

The decision is entry 73. The post-hoc calculation records its
parent and occupies entry 74. Replaying a known decision cannot count
it twice. Neither entry may change the Watcher, start a lease or
authorize a serving change. See the [fixed-slot study](LAB.md#2026-12-26--two-cold-prompts-in-fixed-slots).

### Replaying the Gated Delta Net ablation

Use the V77 evidence archive with its source tree on PYTHONPATH.
Run `python check77.py` from the extracted evidence directory for the
frozen protocols, CPU traces and full archived A6000 event check.
Add `--model <local-0.8B-gguf>` with the matching Qwen3.5-0.8B
Q4_K_M tokenizer environment to reconstruct the 81 local records,
regrade answers and test four separate corruption recoveries. Replay
does not run inference or rent compute.

The profile and ablation use distinct single-use claims and disjoint
tasks. A failed trial stays consumed. The profile decision links the
old diagnostic to the shadow trial. No measured shadow result can
authorize serving or update Watcher thresholds. See the [experiment](LAB.md#2026-12-26--gated-delta-net-and-search-cost).

### Replaying the direct CPU study

From the extracted V78 evidence folder, run `python check78.py`
with the extracted IronMule source on PYTHONPATH. This checks the
original triplets, clocks, coverage masks, serialized state digests,
forecast and archived device events. With local tokenizer dependencies,
`python check78.py --model <local-0.8B-gguf>` regrades answers and
reconstructs the memory in a temporary directory. The first 85 entries
cover the original decision and device analysis. Three independent
artifact corruptions must block reads and writes before recovery.
The two subsequent diagnostic records bring the total to 87. Replay
cannot start the experiment again or authorize serving.

See the [direct study](LAB.md#2026-12-26--direct-state-update-and-paired-prompt-cost).

### Replaying the endpoint diagnostic

Run `python check79.py` from the extracted V79 evidence directory
with the matching source on PYTHONPATH. This checks both archived
projections and recomputes 840 contrasts across 210 matched waves.
The projections contain counts and times. The original authenticated
experience stores and private transfers remain local. The offline
script cannot independently regrade the 35B text without those
original transfers. In a private archive the extractor accepts
the 21 exact digest-to-path bindings through
`lab.portable_gpu.dream_slack_data.extract`.

With the V78 tokenizer dependencies and local 0.8B model,
`python check79.py --model <local-0.8B-gguf>` reconstructs 88
entries and tests four separate artifact recoveries. Entry 88
links the previous work comparison to the matched task data,
individual timing contrasts, predictions and decision. Replaying
the analysis cannot multiply its influence. Its follow-up proposal
is diagnostic only. Both automatic ranking changes and launch
authorization stay disabled. See the [results](LAB.md#2026-12-26--first-content-and-stream-completion).

### Replaying the two-stream diagnostic

From the extracted V80 evidence directory with the matching source on
PYTHONPATH, run `python check80.py`. Use `python independent.py` for
a separate standard-library check of the stream clocks. To regrade
the serial responses and replay the memory chain, add
`--model <local-Qwen3.5-0.8B-Q4_K_M.gguf>` to the first command with
the matching tokenizer libraries available. No server, provider
connection or new inference is needed.

The V79 decision is entry 88. Two durable one-use claims precede the
serial and HTTP measurements. The reference, evidence and decision
bring the total to 93. A separate retrospective comparison brings
it to 94. Each replay checks the same inputs and cannot issue a
second diagnostic claim. The generated list of 14 observed admission
cases is a proposal for a separate experiment only. See the
[measured timelines](LAB.md#2026-12-26--two-http-streams-from-arrival-to-completion).

### Matched worker ablations and offline expert specialization

Run `python -m lab.portable_gpu.dream_match_study` from the source
root for a model-free [V81 replay](LAB.md#2026-12-26--holding-worker-admission-fixed).
The collector uses a private adapter, a single claim before dispatch
and an exclusive journal lock. Each wave is checkpointed before review.
The recorded trial is consumed even when rejected. The reviewer
reconstructs the expected native changes from V80, checks all subsequent
native calls and separately scores the two controls.

Entries 95–97 link that claim, capture and decision to the prior
admission lesson. Entry 98 also links the prior CPU search panel.
It records the two rejected schedules, the forecast errors, the
archived GPU contrast and the build identities. An offline proposal
may name an experiment. It cannot grant a lease, change model weights,
relax the Watcher or replace a qualified generation.

The isolated CUDA generator requires pinned ggml headers and sources,
a trusted CUDA toolkit and SM86. Its output is a device-only probe.
Keep the original launch contract, even rows and full K blocks. Before
any promotion, independently verify device results, runtime execution,
the local G1 baseline, both control orders, every load and recovery.

### Paired expert diagnostics

V82 binds the worker and device build evidence to entry 98. From
the source root run `python -m lab.portable_gpu.dream_expert_study`
to recheck the host frames and `python -m lab.portable_gpu.dream_expert_memory`
to reconstruct the [diagnostic](LAB.md#2026-12-26--paired-expert-predictions-and-address-checks)
from the archive projections. These commands do not execute device
programs. Use the evidence checker for a replay from the original profile.

The journal records the main claim, host evidence and decision at
99–101. A separate claim and its result at 102–103 cover possible
aliasing of the cloned high expert addresses. Neither claim can be
consumed twice. Device text equality, the host oracle and a timing
prediction have separate meanings. Each is insufficient for deployment.
The Watcher and the lineage of locally qualified generations are unchanged.

### Replaying the paired projection checks

V83 links the [two-projection experiment](LAB.md#2026-12-26--when-a-better-estimate-buys-the-same-four-probes)
to the previous alias check. Entry 104 contains the plan, expected
output digests, compiler diagnostics and source identities before
the first worker. Entry 105 stores the four traces, including rank
counters, and both retrospective comparisons. Entry 106 keeps the
failed search comparison, the missed position and the next required
observations. The plan is consumed even if a worker fails. Restoring
the evidence runs no workers.

From the source root, use `python -m lab.portable_gpu.dream_bridge_memory
EVIDENCE PROFILE` on one line. EVIDENCE is the unpacked V83 evidence
directory. PROFILE is its `v82/v81/v80/v79/v78/v77/profile.zip`.
The checker recomputes expected values and every forecast and search
curve. The independent script in the evidence directory checks rank
selection and the exact random expectation from the recorded events.
The selection veto leaves the Watcher and serving lineage untouched.

### Four-block routing and recovery

V84 stores the [CPU routing evidence](LAB.md#2026-12-26--which-experts-actually-overlap-in-a-two-token-decode)
at entries 107–109, the separate address claim and veto at 110–111,
and the untimed layout check at 112–113. Entries 114–115 cover the
companion experiment. Each test consumes its own claim before
dispatch. Replay rebuilds the journal without reissuing workers.
The original veto stays in the chain when a later intervention fixes
numeric agreement.

Use `python -m lab.portable_gpu.dream_route_lesson EVIDENCE PROFILE`
from the source root. PROFILE is the unpacked file at
`v83/v82/v81/v80/v79/v78/v77/profile.zip` in EVIDENCE. This verifies
the reduced records and recomputes the signed comparisons, stage
hash decisions and companion diagnosis. It needs no model download.
The private activation arrays and model weights are excluded.
The lab function `dream_route_data.excerpt` takes an existing pinned
full file and a new private destination to reproduce the four-block
fixture locally. Never use that fixture as a serving model or count
its forced outputs toward qualification.

### Auditing companion sensitivity before a candidate can use it

The [V85 CPU study](LAB.md#2026-12-26--which-prefill-operation-changes-the-first-request)
retains the V84 lesson as its parent. Entry 116 claims the study. Entry
117 retains the unchanged reference, the rejected instrumented attempt
and a separate reproduction of the library mismatch. Entry 118 limits
the corrected loader to one isolated observation process. The original
attempt remains consumed. Entries 119 and 120 separate the measured
evidence from the learned rule and the decision about the next test.

Run `python -m lab.portable_gpu.dream_prefill_memory EVIDENCE` on the
unpacked V85 bundle. Replay checks the V84 prompt and decode controls,
every repeated pair, the CPU dispatch counts and the location of each
changed rank. It scores the predictions and searches again without
loading model weights. From inside EVIDENCE run
`python -I -S -B independent.py` for the separate position check.

The instrumented CPU reader is a private diagnostic build. Its two
thread counts must agree before one signed table is saved. Positive
counts mean that the library used its tiled implementation. A zero
means that the token group did not use the expert. Negative counts
denote fallback calls. The recorded top-eight table stores a byte per
expert, in token and rank order. Each comparison byte uses bit zero
for rank zero and bit seven for rank seven. A set bit means at least
one component of that rank differed. Companion invariance alone does
not qualify an arithmetic change for deployment.

Entry 121 records the separate retrospective check of the selection
objective against both references. It preserves the rejected settings,
the two changed next-token choices and the request for fresh inputs.
It can propose one follow-up. It cannot issue another run or activate
a serving mode.

### Expert grouping by request

[V86](LAB.md#2026-12-26--can-counting-experts-by-request-recover-serial-arithmetic)
reads the rejected V85 experiments before choosing a rule. The
first stage requires the previously fitted boundary, both V85
observations and their verified link to the companion guard. Entry
122 reserves a single experiment. Entry 123 contains both libraries'
measurements and the comparisons. Entry 124 keeps forecast failures
and the proposed next check. These records never issue a paid job,
switch a server mode or grant permission to rerun a consumed plan.

From the source root, run
`python -m lab.portable_gpu.dream_sequence_memory EVIDENCE` on
the unpacked bundle. The command recomputes the older ranking and
checks the new evidence without starting any models. Inside the
evidence folder, `python -I -S -B independent.py` reconstructs
every per-expert choice, trace and reference comparison separately.
Then `python -I -S -B crosscheck.py` compares the two implementations
and checks the search scores.

Logical stream order is fixed in the evidence even when hardware
slots swap. Each prompt call stores one byte per active expert rank,
a digest per stage and two 256-bit sets. Bit zero denotes expert zero.
The first set names experts dispatched to the tiled CPU routine for
that stream. The second names physically separated expert groups.
Each split appears in both stream receipts and counts once. A model
or ABI mismatch, a changed control or an unstable repetition blocks
the measurement. A difference from a reference remains evidence
against adopting the candidate, including when both streams would
select the same next token.

Entry 125 narrows the six failed exact comparisons to an interval
after the last observed matching boundaries. It records which
request and which prompt call differed. An intermediate logit
difference remains a veto even when a later call agrees. A fresh
study must distinguish the attention path, the final hidden state
and the vocabulary projection before attributing a cause.

### Learning from a failed prediction about output rows

[V87](LAB.md#2026-12-26--does-the-number-of-output-rows-matter)
links one CPU claim (126), observations and a separate historical
coverage check (127), the two prediction decisions (128) and a
post-hoc diagnostic plan (129). The last record permits no worker,
payment or deployment. The width intervention reproduced the observed
differences. Dream rejected the prediction of which prompts would
be affected. Keep that loss when prioritizing future tests.

Run `python -m lab.portable_gpu.dream_output_memory EVIDENCE` on
the unpacked bundle from the source root. It reconstructs the
decision from the previous observations and the new receipts. It
does not run inference. In the evidence directory,
`python -I -S -B independent.py` audits the order, controls, masks,
scores and probe budgets using the standard library. The bundled
`check87.py` also verifies the pinned A6000 archive. Supplying the
local tokenizer model to that script enables full journal recovery
and corruption tests. No private database or weights are bundled.

A null output is an omitted request. It cannot count as a matching
output. Physical slots can swap, logical stream identities stay
fixed, and the extra penultimate row never replaces the final row.
Store the risk per distinct input. Repeated partners, slot swaps and
repeat runs cannot increase the number of training labels.

### Testing a two-factor prediction on fresh prompts

[V88](LAB.md#2026-12-26--can-two-independent-changes-restore-the-serial-path)
records the plan once (130), the raw observations and scores (131)
and the blocked decision with its next diagnostic target (132).
Dream uses the V87 evidence, including its failed predictions.
A single-output probe supplies a proxy for a different calculation
with both outputs present. The comparison tests that assumption
on new prompts. Prediction success and full-prompt equivalence are
separate decisions. A failed full comparison blocks transfer.

Reconstruct the update following its `INSTALL.md`. From the source
root, `python -m lab.portable_gpu.dream_router_memory ../evidence`
recomputes the choice and verdict with the V87 evidence under
`../evidence/v87`. From the evidence directory, run the independent
calculation and compare the two audit results.

```sh
python -I -S -B independent.py
python -I -S -B verify_factorial.py
PYTHONPATH=../IronMule python -B check88.py
```

With the matching local CPU installation, append
`--model <local-0.8B-GGUF>` to the last command to exercise
journal recovery and duplicate-claim protection. This reconstruction
uses the recorded observations. It never leases hardware.

### How to verify V336 through V339

Check the V339 SHA256SUMS file. Unpack V124-Stand and the cumulative
V339 update together. From `evidence` use the project environment and
run `PYTHONPATH=../IronMule python -B verify.py`. Append the paths to
V77-Nachweise and V88-Update to verify the two earlier archives too.
The [replay](../lab/portable_gpu/dream_census337_archive.py) reads
sealed data. It requires both build receipts, all 20 worker receipts,
the exact predecessor object, the preregistered sequence, the upstream
output hashes and a successful preflight before any timing. It
reconstructs the [rank and bounds](../lab/portable_gpu/dream_census338.py).
The timing arms only toggle trace collection. This study cannot
authorize a kernel, a generation change or a paid launch.

### How to verify V330 through V335

Check the V335 checksum list and apply the update to a clean V124
extraction. From `evidence` run `PYTHONPATH=../IronMule python -B verify.py`.
Optional positional arguments are the V77 evidence archive and the V88
update. The replay verifies both builds, the 24 process receipts, the
technical interruption, the preserved first cycle, all 720 runs, the
strict control comparisons and the sensitivity calculations. It reads
inert data. Repeating native work needs the pinned model and build inputs.

The original control descriptor, the correction and the hashes of all
first-cycle files remain together. The checker derives the absolute
part number from the cycle and the ordered local part numbers. A repeated
launch, a missing part or a reused artifact fails verification.

For private history recovery, [the offline reader](../lab/portable_gpu/dream_ancestors333.py)
requires two independently retained receipts and journal identities,
the original key and an empty destination containing only that key.
It follows authenticated links from the current seal. A broken link
fails closed. Corruption confined to newer payload frames need not
prevent historical replay. It checks every selected frame, the entire
SQLite image and journal integrity before publishing a private copy.
The live pointer and deployment remain untouched. Replaying a study
confers no qualification on the current or any other device.

### How to verify V323 through V329

Check the V329 SHA256SUMS file. Apply the cumulative update over a
fresh V124-Stand extraction. From `evidence` use the project environment
and run `PYTHONPATH=../IronMule python -B verify.py`. The two optional
arguments are the V77 evidence archive and the V88 update. This reads
only the public evidence and does not execute generated code. It checks
the study inputs, controls, process receipts, address counts, output
digests, numerical comparisons and the rejected prediction. Repeating
the actual matrix work requires the private model excerpt and captured
inputs. Restoring a journal requires its separate private key and
external checkpoint. Neither is distributed.

The [CPU study](LAB.md#2026-12-28--packet-reuse-and-restart) appends
two advisory records and keeps the previous 349-record prefix. It creates
no generation. G1 must qualify again locally before a G2 comparison.

### How to verify V315 through V322

Check V322 SHA256SUMS. Extract V124-Stand followed by the cumulative
V322 update into a clean directory. Inside evidence run

    PYTHONPATH=../IronMule python -B verify.py

The offline check reads the binary entry metadata without loading any
CUDA module. It validates the redacted V318 failure, pairs each rate
sample with the preceding ones, verifies the two interpreter controls
and rejects 42 altered observations. No private journal key, raw
driver traceback, credential, hosted resource identifier or model
weight is required. The optional V77 and V88 archives can confirm the
earlier profile and the 48 captured CPU examples. The accounting
snapshot is provisional. No reference was timed, so neither the
five-arm search nor the held-out comparison has a GPU score.
See [V322](LAB.md#2026-12-27--cuda-startup-and-journal-recovery).

### How to verify V307 through V314

Check V314 SHA256SUMS. Extract V124-Stand and the cumulative V314 update
into one clean directory. Inside evidence run

    PYTHONPATH=../IronMule python -B verify.py

This recovers 38 process records, 37,632 timed calls and 92 held
predictions, and injects 103 faults. The optional V77 and V88 archives,
private four-block GGUF and V276 activation file support a separate
reconstruction of both quantized inputs and independent arithmetic
samples. The [native CPU projection](LAB.md#2026-12-27--native-q8-expert-projections)
remains a laboratory observation. The dependency links preserve both
V306 learning failures and every earlier local generation.

### How to verify V298 through V306

Verify the V306 SHA256SUMS list. Extract V124-Stand and the cumulative
V306 update into one clean directory. Inside evidence run

    PYTHONPATH=../IronMule python -B verify.py

This checks 16 worker records, both orders of the eight interventions,
all timed output digests and 81 deliberate faults. It refits both CPU
models and verifies predictions, decisions and the linked graph of 768
comparisons. Optional arguments are the V77 and V88 archives followed
by the private model excerpt. With the excerpt the reference calculations
and layout are regenerated. The measurements, CPU forecasts and controls
are [local lab evidence](LAB.md#2026-12-27--output-rows-in-parallel).
Serving choices and all predecessor generations are unchanged.

### How to verify V292 through V297

Verify the V297 SHA256SUMS list. Extract V124-Stand and the
cumulative V297 update in the same clean directory. From evidence run

    PYTHONPATH=../IronMule python -B verify.py

The replay regenerates the source, checks 31 process receipts and
the SM86 code sections against the disassembly, and replays all 133
structural fault injections. It never loads an executable. The
V77 and V88 archives can be supplied as arguments one and two. The
optional private four-block GGUF and V276 input file allow a separate
recomputation of the full host reference. Private checkpoints retain
V291 and the full V297 journal. The [new header loads](LAB.md#2026-12-27--reading-q4-scales-together)
did not change any serving choice.

### How to verify V283 through V291

Verify the V291 checksum list. Extract the V124 source and cumulative
V291 update in that order into a clean directory. From evidence run

    PYTHONPATH=../IronMule python -B verify.py

The replay checks the planning documents, artifact identities, host
witness, geometry of all 16 loads, simulated fault results, the
prepaid reconciliation and the absence of any device label. It
rejects each truncated evidence item. The optional first two
arguments are the V77 and V88 archives. The optional third uses the
exact four-block private GGUF to recompute the 64,512 pairs. A fourth
can supply private V276 inputs. A fifth can supply the private
directory of ELF images for offline ABI inspection. No code from an
image is loaded.

The V282 and V291 snapshots independently restore the experience
chain. The database, keys, inputs, compiled binaries, live operator
and provider identifiers stay private. The [stopped experiment](LAB.md#2026-12-27--a-stopped-device-study)
left no performance measurement to promote or reverse.

### How to verify V273 through V282

Check the V282 SHA256SUMS list. Extract the V124 source and then
the cumulative V282 update into the same empty destination. From
the evidence directory, with the CPU research dependencies, run

    PYTHONPATH=../IronMule python -B verify.py

The verifier rederives the five source changes, checks both machine
and intermediate instructions, replays the supervisor receipts and
tests truncated inputs. It never loads an executable or runs the
listed commands. The V77 and V88 archives can be passed as the first
two arguments to check device inventory and CPU outputs. A third
argument can point to the exact four-block GGUF and a fourth to the
private V276 tensor file to recompute the numeric references. The
portable bundle excludes both files, raw device objects, binaries,
account identifiers, keys and the private database. Two independent
recovery paths use the signed V272 and V282 snapshots.

[Machine evidence and the host simulation](LAB.md#2026-12-27--packed-weights-in-the-matrix-loop)
are advisory. A device change still requires local requalification.
The service champion, controls and thresholds were untouched.

### How to verify V263 through V272

Verify the V272 SHA256SUMS list, then unpack the V124 source and
the cumulative V272 update into a fresh directory. From evidence,
use the repository's Python dependencies and run

    PYTHONPATH=../IronMule python -B verify.py

This checks 41 sealed inputs, including the two designs, all raw
times, CPU identities, owner counts, output digests and compiler
reports. It recomputes every comparison and checks the 46 recorded
failure cases. The run265 and run269 text files record the original
private drivers. The verifier never executes them. Optionally add
the original V77 and V88 archives to check GPU inventory and CPU
rank provenance. A third argument can point to the exact private
four-block GGUF excerpt. Its SHA-256 must be

    9034de286327d78fdb1c2e9c94d623443549b7ca12e967f361900c903ddfa11c

This also regenerates all output hashes from the original weights.
Model bytes, input tensors, executables, keys and the signed private
database remain local. The V262 and V272 snapshots independently
recover 337 records. [Local CPU effects](LAB.md#2026-12-27--which-work-disappears-on-the-cpu)
supply no serving permission.

### How to verify V258 through V262

Check the V262 SHA256SUMS file before combining the V124 source and
the cumulative V262 update in a fresh directory. In the evidence
directory, run the verifier with the project's Python dependencies.

    PYTHONPATH=../IronMule python -B verify.py

The replay regenerates the policy and the C++ and CUDA header expressions,
checks the recorded PTX, reconstructs the independent oracle and checks
31 sealed inputs, 12 process reports and the record of 21 negative
controls. Pass the original V77 and V88 archives in that order to
recheck the separate GPU inventory and CPU selections. The verifier
uses the stored cost snapshot and makes no live account calls.

Comparing the full machine code requires the two original SM86 images.
Private recovery checks the V262 snapshot and the previous V257 snapshot
separately. The 335 records include two more advisory records for
[expert pairing](LAB.md#2026-12-27--sharing-an-expert-across-two-tiles).
No new service generation follows from the CPU check.

### How to verify V254 through V257

Check the V257 SHA256SUMS file. Unpack V124 and the cumulative V257
update in a clean folder and run the following from the new evidence
directory with the project dependencies installed.

    PYTHONPATH=../IronMule python -B verify.py

The replay checks the hashes of 42 inputs, all 21 namespace reports,
the original link order, the two substitutions, the symbol list and
the host loader response. It checks the stored record of 29 fault
injections. Optionally pass the V77 and V88 archives in that order
to recheck the separate archived measurements. The private byte
comparison needs the original 150 object files and the final DSO.
The portable replay loads no native code from the package.

The two new journal records link to V253. Verify the journal from
the V253 snapshot and independently from the V257 snapshot. No
hardware approval or new performance proposal follows from this
[offline test](LAB.md#2026-12-27--loading-the-complete-observer).

### How to verify V250 through V253

Verify the V253 manifest and unpack V124 plus the cumulative V253
update in a clean folder. From the evidence directory with project
dependencies installed, run

    PYTHONPATH=../IronMule python -B verify.py

This rebuilds the [observer source](LAB.md#2026-12-27--one-route-through-both-projections)
and checks the offline CUDA artifacts, worker receipts and recorded
simulation. Append the V77 and V88 archives to verify the inventory
and routing sources. To reconstruct all private controls and replay
the simulated session, also append the local V84 four-block GGUF
excerpt and mixed-route84 directory. The private key, raw buffers and
model excerpt stay outside the package. Replay does not execute any
generated code.

### How to verify V246 through V249

Check the V249 SHA256SUMS, then extract the V124 source and overlay
the cumulative V249 update. Run from the evidence directory with the
project dependencies installed.

    PYTHONPATH=../IronMule python -B verify.py

This checks the [stage receipts](LAB.md#2026-12-27--following-an-expert-route),
cross-arm invariants and all 30 evidence mutations. Append the V77
and V88 archives in that order to check original device inventory and
CPU route assignment. For private arithmetic replay append two more
arguments, the V84 four-block GGUF excerpt and the mixed-route84
directory. This reconstructs the inputs, recomputes Python reference
hashes and counters, and compares them with the archived evidence.
Weights, activation buffers and signing keys remain local. No native
worker, model server or GPU is started on replay.

### How to verify V242 through V245

Check the V245 SHA256SUMS. Overlay the update on V124 in an empty
directory and run in the evidence directory with project dependencies

    PYTHONPATH=../IronMule python -B verify.py

Add the V77 and V88 archives in that order to check the original GPU
geometry and CPU expert assignments. Replay rebuilds the two generated
sources, checks the compiler evidence, the full writer records and
the three independent [boundary examples](LAB.md#2026-12-27--observing-both-swiglu-inputs).
No generated executable runs on replay. The signing key stays local.

### How to verify V238 through V241

Verify the V241 SHA256SUMS and overlay the cumulative update on V124.
From the resulting evidence directory with project dependencies run

    PYTHONPATH=../IronMule python -B verify.py

Supplying the V77 and V88 archives in that order also checks the
separate GPU launch and CPU expert records. Replay regenerates the
programs and packed inputs, checks the build receipts, validates the
permutation and both arithmetic paths, and recalculates the advisory
summary. It does not run generated binaries. The private key remains
local. See [paired projections](LAB.md#2026-12-27--paired-packed-projections).

### How to verify V234 through V237

Check the V237 SHA256SUMS, overlay the cumulative update on V124 and
run from the new evidence directory with the project dependencies

    PYTHONPATH=../IronMule python -B verify.py

Add the V77 and V88 archive paths in that order to verify device launch
geometry and CPU ranks. Replay checks the generated source, virtual
register reuse in PTX, SM86 assembler receipt, all compact mappings,
direct integer results and the memory summary. It runs no native probe.
Private signatures require the local key. See the [limits of the test](LAB.md#2026-12-27--sharing-a-weight-fragment).

### How to verify V230 through V233

Check the V233 SHA256SUMS and overlay the cumulative update on V124.
In the V233 evidence folder run the verifier with project dependencies

    PYTHONPATH=../IronMule python -B verify.py

Add the V77 and V88 archive paths in that order to recheck original
launches and the previous CPU routing provenance. The reader regenerates
the isolated source, checks both PTX modes and the SM86 assembly receipt,
recomputes expected host bytes and verifies the recorded output. It does
not execute generated programs. The private key remains local. The
[diagnostic result](LAB.md#2026-12-27--ds4-zero-groups) authorizes
no performance retry, transfer or activation.

### How to verify V226 through V229

Check the V229 SHA256SUMS and overlay the cumulative update on V124.
In its evidence directory, with NumPy and the project dependencies installed, run

    PYTHONPATH=../IronMule python -B verify.py

This checks the frozen source, assembly identity, worker receipts and
input schedule, original packing, logical arithmetic, destination order
and summary. Add the separate V77 and V88 archive paths in that order
to bind the original inventory and expert ranks. Private journal
signatures require the original local key. The portable verifier never
loads the generated native program. See the [experiment](LAB.md#2026-12-27--quantization-and-output-placement).
The journal carries a diagnostic pause and grants no serving rights.

### How to verify V222 through V225

Overlay V225 on a checksum-verified V124 archive. From evidence run

    PYTHONPATH=../IronMule python -B verify.py

The replay regenerates the source, the packed schedule from the
binary hash and the scalar expectations from the logical inputs.
It checks both references, every trial word and the post-hoc term
analysis. It does not need to run generated native code. Add the
two original archives in V77, V88 order to verify earlier provenance.
Neither supplied the numerical test values. The previous V221
archive retains the original cancellation evidence. Recovery of
the signed journal requires the local key and previous snapshots.
The Watcher and the pause on performance trials remain unchanged.

### How to verify V221

Overlay V221 on a verified V124 archive. From evidence run

    PYTHONPATH=../IronMule python -B verify.py

The replay checks the complete output against two independently
rounded scalar paths. The original V77 and V88 archives can be
passed in that order to check earlier provenance separately.
No original activations or weights were used by this probe.
The two diagnostic records retain the counterexample and block
any inference of bit identity from integer-only checks. They
provide no authority to deploy, spend or reopen the search.

### How to verify V217 through V220

Apply V220 to the verified V124 archive. From the evidence directory run

    PYTHONPATH=../IronMule python -B verify.py /path/IronMule-V77-Nachweise.zip /path/IronMule-V88-Update.zip

This checks 23 bound inputs, the unchanged V216 comparisons and
the V172 held operation. It reconstructs the clock bounds, controls,
frozen coefficients and 176 predictions from archived CPU data.
Omit both optional archives for an internal replay only.
Private journal recovery additionally requires the older snapshots
and local key. The diagnostic rejection adds no performance labels.
The generation chain and independent Watcher are unchanged.

### How to verify V213 through V216

Overlay the V216 update on a checksum-verified V124 archive.
Run this from the extracted evidence directory with local archives.

    PYTHONPATH=../IronMule python -B verify.py /path/IronMule-V77-Nachweise.zip /path/IronMule-V88-Update.zip

The reader validates compiler and process receipts, excludes 00,
reconstructs the scalar integer oracle and all scored comparisons,
refits the timing predictor from 01 and checks 10 and 11. V88
binds the CPU choices. The independent V77 inventory check grants
no device timing to them. No compilation or model call is needed.

The two new journal records retain the failed and successful
transports, original design, amended split and unfiltered series.
The older snapshots are required for private recovery. Public
hashes do not supply a private signing key. Neither intervention
passed the held case rule. Dream remains paused for performance
selection with no new training labels, qualification or promotion.

### How to verify V209 through V212

Overlay the V212 update on the verified V124 archive. From the
evidence directory, run the following command using local archives.

    PYTHONPATH=../IronMule python -B verify.py /path/IronMule-V77-Nachweise.zip /path/IronMule-V88-Update.zip

This verifies the pinned records, reproduces the V88 assignment
receipts and passes the six simulated V210 exports through V211 and
V207. It needs no device. For the optional offline rebuild use a
dedicated single-threaded Linux process with the three V154 wheels,
the pinned GCC 14 toolchain, bubblewrap and an empty private tmpfs
directory for staging. The function
`lab.portable_gpu.dream_origin210.reproduce(evidence, archive, wheels)`
takes paths to the evidence directory, V77 ZIP and wheel directory.
Compare the two pairs of image and stdout digests to
`rebuild210.json`. The two executable programs run only inside the
sandbox. A failed stage invalidates that attempt.

The local V212 journal binds the two new entries to V208. V212
records a limit of the measurement method. No new training labels,
generation, promotion, experiment allowance or inference record
was created. A public checksum replay cannot verify the private
journal signature without its local key.

### How to verify V205 through V208

Apply the cumulative V208 update over V124. The offline replay command
is `PYTHONPATH=IronMule python -B evidence/verify.py IronMule-V77-Nachweise.zip IronMule-V88-Update.zip`.
The two archives allow independent replay of the GPU intervals, CPU
selections and simulated sessions. With neither argument, the verifier
checks the 20 bound inputs, clocks, stored compile receipts, PTX
fragments, scalar bytes and previous lesson. The portable check
neither loads a backend nor authenticates the private journal key.
The journal preserves V204 as a predecessor. The new diagnosis is
advisory with zero proposals. The G1/G2 gates are unchanged.

### How to verify V201 through V204

Apply the cumulative V204 update over the V124 source tree. Run
`PYTHONPATH=IronMule python -B evidence/verify.py IronMule-V77-Nachweise.zip IronMule-V88-Update.zip`
from the extraction directory with project dependencies. The two
archives are external inputs. Without them the verifier checks the
19 pinned inputs and derived results only. Both archives additionally
verify device geometry and re-extract ordered CPU selections and
endpoints. The private journal links V200 and the original V88 and
V110 records. The public replay cannot authenticate a private key.
V204 emits a diagnostic pause with no new labels, proposals or
generation. A fresh device still requires its own qualification.

### How to verify V197 through V200

Check IronMule-V200-SHA256SUMS. Unpack IronMule-V124-Stand.zip into a
clean directory and overlay IronMule-V200-Update.zip. From evidence,
use the project environment and run

    PYTHONPATH=../IronMule python -B verify.py /path/to/IronMule-V77-Nachweise.zip

The replay regenerates the designs and verifies the recorded native
bytes and simulated control schedule. It does not execute a downloaded
binary. Private signatures require the local journal key. The diagnostic
pause and the independent watcher are unchanged. See [crossed routing
controls](LAB.md#2026-12-27--crossed-routing-controls).

### How to verify V193 through V196

Check IronMule-V196-SHA256SUMS. Extract IronMule-V124-Stand.zip into
a clean directory and overlay IronMule-V196-Update.zip. From evidence,
use the project's Python environment and run

    PYTHONPATH=../IronMule python -B verify.py /path/to/IronMule-V77-Nachweise.zip

This verifies the historical V77 projection, recomputes the isolated
graph contrasts and exercises the simulated joins and corruptions.
The original private journal key remains local. The new lesson keeps
the diagnostic pause and refuses inference from fixture order alone.
See [routing and timing](LAB.md#2026-12-27--routing-and-timing).

### How to verify V189 through V192

Check IronMule-V192-SHA256SUMS, extract IronMule-V124-Stand.zip in a
clean directory and overlay IronMule-V192-Update.zip. From there run
`PYTHONPATH=IronMule python -B evidence/verify.py /path/to/IronMule-V77-Nachweise.zip`.
It replays the [matched comparisons and decision proof](LAB.md#2026-12-27--early-expert-cost)
including the independent tile bounds and all 146 diagnostic vectors.
The private signed memory still requires the local key.

### How to verify V185 through V188

Check IronMule-V188-SHA256SUMS, extract IronMule-V124-Stand.zip into an
empty directory and overlay IronMule-V188-Update.zip. From there run
`PYTHONPATH=IronMule python -B evidence/verify.py /path/to/IronMule-V77-Nachweise.zip`.
It reconstructs the projected owners and fault predictions, checks every
retained frame and replays the prior archive geometry. The original
signed store and native runs need their private local inputs. See
[the limits of the simulation](LAB.md#2026-12-27--expert-writeback).

### How to verify V181 through V184

Verify IronMule-V184-SHA256SUMS. Extract IronMule-V124-Stand.zip into
a clean directory and overlay IronMule-V184-Update.zip there. From that
directory run `PYTHONPATH=IronMule python -B evidence/verify.py /path/to/IronMule-V77-Nachweise.zip`.
It rebuilds the expected packet bytes from retained CPU ranks, checks
the writer digest, replays all archived geometries and repeats the
single-marker simulation. Native execution and the original signed store
require their local inputs. See [the experiment](LAB.md#2026-12-27--paired-expert-maps).

### How to verify V177 through V180

Check IronMule-V180-SHA256SUMS, extract IronMule-V124-Stand.zip into
a clean directory and overlay IronMule-V180-Update.zip there. From that
directory run `PYTHONPATH=IronMule python -B evidence/verify.py /path/to/IronMule-V77-Nachweise.zip`.
It replays every recorded row and fault against the independent equations
and reconstructs the archived GPU timing partition. It does not execute
native code. The local journal also checks private signatures.
See [the row experiment](LAB.md#2026-12-27--following-expert-rows).

### How to verify V173 through V176

Verify IronMule-V176-SHA256SUMS, extract IronMule-V124-Stand.zip into
a clean directory and overlay IronMule-V176-Update.zip there. From that
directory run `PYTHONPATH=IronMule python -B evidence/verify.py /path/to/IronMule-V77-Nachweise.zip`.
It replays the archived timing partition and exact feasible ranges and
checks the preserved simulation receipts. Private signature verification
requires the local key. See the [diagnostic](LAB.md#2026-12-27--shared-expert-tiles).
The two controls in this observer simulation carry no G2 qualification.

### How to verify V169 through V172

Verify IronMule-V172-SHA256SUMS, extract IronMule from V124-Stand and
overlay the cumulative V172 update. Run from evidence with NumPy and
the project dependencies installed.

    PYTHONPATH=../IronMule python -B verify.py

This recomputes the logical outputs, receipt checks, interval forecasts
and historical grouping bound. The optional V77 archive argument
verifies the separate historical archive by digest. Checking the native
loop anchors again requires the pinned original GGML repack.cpp with
dream_stream171_scope.inspect. Rebuilding requires the pinned headers,
GGML shared libraries and CPU instruction set. The private journal is
required for verifying the signatures of entries 288 and 289. The
[study](LAB.md#2026-12-27--expert-reuse-distance) describes what was
measured and what the transfer check excluded.

### How to verify V165 through V168

Check IronMule-V168-SHA256SUMS, extract IronMule from V124-Stand and
overlay the cumulative V168 update. From evidence run

    PYTHONPATH=../IronMule python -B verify.py

This replays the previous charge bounds, the placement receipts and
the withheld comparisons. It also checks the rejected preflight and
17 malformed receipts. The optional V77 archive argument checks the
historical archive digest. Native reproduction uses the pinned V161
objects and headers, GCC 14 and private isolated Linux build inputs.
The two C++ drivers are derived by dream_place166.source with the
lifecycle flag disabled for stock references and enabled for the
checked and measured images. The excluded program has no executable
menu. Private journal entries 286 and 287 retain the parent and all
vetoes. See the [experiment](LAB.md#2026-12-27--worker-placement).

### How to verify V161 through V164

Check IronMule-V164-SHA256SUMS, extract IronMule from V124-Stand and
overlay the cumulative V164 update. In evidence run

    PYTHONPATH=../IronMule python -B verify.py

This recomputes the receipt checks and two-control analysis without
loading a native program. An optional V77 archive argument checks
its identity only. Native execution used the private pinned GGML
tree, GCC 14, Linux user namespaces and the matching CPU. Entries
284 and 285 require the private local journal for signature checks.

For source verification use dream_expert111_build.generate with the
original repack.cpp bytes and parsed packet111.json. Its digest must
match dream_ggml161.SOURCE. The instrument and ablation functions
derive the two test units. Their digests, the input headers, the
driver and every object are pinned in dream_ggml161_build. The
failed panel has no executable menu in the admission list. The [study](LAB.md#2026-12-27--inside-the-ggml-worker-pair)
separates structural checks from native observations.

### How to verify V157 through V160

Verify IronMule-V160-SHA256SUMS, extract IronMule from V124-Stand and
overlay the cumulative V160 update. In evidence run

    PYTHONPATH=../IronMule python -B verify.py

Optionally add the path to IronMule-V77-Nachweise.zip to recompute the
76 prefill envelopes and the two launch signatures. Default verification
recomputes the route bounds, witnesses, archived worker partitions and
calibration checks. Native receipts are checked against the expected
output. Signature verification of entries 282 and 283 uses the private
local journal.

For isolated native reproduction, dream_mapper159.exercise takes the
exact mmid.cu bytes identified in lane160.json followed by witness158.bin
and routes158.json as bytes. Its calibrate function runs a separate
model-free Linux worker control. Clocks vary. Use a dedicated fresh
coordinator with the required Linux sandbox and GCC 14. Do not mix
these checks with performance trials. See the [limits](LAB.md#2026-12-27--worker-time-and-tile-work).

### How to verify V153 through V156

Verify IronMule-V156-SHA256SUMS, extract IronMule from V124-Stand and
overlay the cumulative V156 update. In the evidence directory run

    PYTHONPATH=../IronMule python -B verify.py

Add the path of IronMule-V77-Nachweise.zip to recompute the older
summary comparisons and all 76 sensitivity accounts. This portable
step only reads the simulation and native receipts. It needs no GPU.
Entry 280 binds the V152 predecessor to these observations. Entry
281 records which inferences remain unsafe. Their signatures require
the private local journal.

For native replay, use the three exact Linux wheels listed in
rebuild154.json in a private folder. No installation is needed.
In the dedicated Linux sandbox coordinator, dream_sdk154.exercise
takes that folder as a Path, stages selected digest-checked files in
private memory, and returns stdout bytes and the binary digest.
Compare those bytes to ledger154.txt. No wheel is included here.
The probe must run separately from any profiler. The synthetic
exercise is dream_sim155.run with the V77 inner profile archive,
reference.json and decode138.json as bytes in an isolated CPU worker.
The result is simulation155.json after canonical encoding with a
trailing newline. No worker has permission to start serving.
The [scope](LAB.md#2026-12-27--profiler-loss-and-launch-identity)
explains which failure modes these checks can detect.

### How to verify V149 through V152

Check IronMule-V152-SHA256SUMS. Extract the IronMule folder from
IronMule-V124-Stand.zip and overlay IronMule-V152-Update.zip. The
update is cumulative from V124. From the evidence folder run

    PYTHONPATH=../IronMule python -B verify.py

Add the path to IronMule-V77-Nachweise.zip to recompute the 23,332
launch triples. Portable verification compares every reduction path,
element count, previous marker and error report. With the pinned
upstream files, dream_fixup149.descriptors checks the GGUF prefix
and dream_consumer150.exercise accepts only the stock mmq.cuh bytes.
The latter requires the isolated Linux compiler setup and a dedicated
controller process. The wrapper uses no model weights or GPU. Compare
its stdout bytes against routes150.txt.

Entries 278 and 279 link the V148 veto, GPU archive, synthetic routes,
assumptions and error report. The private journal retains all predecessors.
The portable bundle cannot verify private signatures. See the
[scope of the check](LAB.md#2026-12-27--dense-stream-k-reductions).

### How to verify V145 through V148

Verify IronMule-V148-SHA256SUMS. Extract the IronMule folder from V124
and overlay the cumulative V148 update. In the evidence directory run
the following with project dependencies.

    PYTHONPATH=../IronMule python -B verify.py

Adding the path to IronMule-V77-Nachweise.zip recomputes the original
decode account and the new interval partitions. The portable check
requires no device, compiler or journal credentials. It validates stored
metadata, both counterexperiments and all supplied digests. Native
reproduction with the pinned sources, CPU build and original objects
requires the private Linux sandbox. Use native145.exercise for the
first witness and native146.study for the two relinks and pressure
probe. The [study](LAB.md#2026-12-27--hybrid-cache-restoration) documents
which conclusions apply only to weightless CPU metadata.

Records 276 and 277 link the V144 schedule to the causal intervention,
failed forecast on gather geometry and the archived GPU observation.
No trial, learned performance label, deployment, G2, or hardware
transfer is authorized by these records.

### How to verify V141 through V144

Check IronMule-V144-SHA256SUMS. Extract the IronMule folder from the
V124 base, then overlay the complete V144 update. From the evidence
folder run the following command using the project dependencies.

    PYTHONPATH=../IronMule python -B verify.py

This checks the signed payload digests, the 17 schedules, the ordered
allocator evidence, the links to V140 and rejection of altered inputs.
The private signing key and local journal stay outside the package.
Pass the path to IronMule-V77-Nachweise.zip as an optional argument on
a compatible Linux machine with the project sandbox and virtual environment.
This also recomputes the archive analysis and runs the isolated synthetic
checks. There is no unisolated fallback. The original native check uses
native142.exercise with the pinned upstream tree, stock library directory,
dream_alloc142.cpp and dream_host142.schedule of scheduler142.json.

For a separately authorized private diagnostic, dream_capture143.Capture
wraps the V139 capture. Its paired method adds a token-free sidecar to
the supervisor input. The supervisor must retain and hash all bytes with
the V143 receipt before any filtering. Keep each run private. V144 records
274 and 275 link this [host check](LAB.md#2026-12-27--sequence-identity-through-the-last-token)
to its predecessors. The recorded pause continues. No deployment,
cross-device transfer or model execution follows from this check.

### How to verify V137 through V140

Verify V140-SHA256SUMS. Unpack the IronMule directory from V124-Stand
and overlay the cumulative V140-Update in a fresh directory. The source
patches are alternatives. From evidence with the project dependencies run

    PYTHONPATH=../IronMule python -B verify.py /path/to/IronMule-V77-Nachweise.zip

The portable verifier checks the 65,535 pairs of native results, signed
payload digests and tamper cases. The optional archive enables independent
reconstruction of both seeds, interval sums and the synthetic ablation.
For the original native probe, native137.exercise requires the exact
upstream source, CPU build and isolated sandbox. provenance137.verify
expects the original private deployment and upstream archives. These
archives and the journal key stay private.

For future separately approved diagnostics, dream_decode139.Capture
wraps V134. Pass the fixed decode138.json bytes and an independent
supervisor returning the V139 receipt. Keep the existing V131 and V134
checks. A kernel order mismatch invalidates the comparison. A match
cannot establish lossless capture. The signed V140 records distinguish
the isolated allocator intervention, the [archive observations](LAB.md#2026-12-27--decode-groups-and-empty-slots)
and the simulated missing launches. No new action is authorized.

### How to verify V133 through V136

Check the V136 checksums and extract the IronMule directory from
V124-Stand. Overlay V136-Update in a fresh directory. It contains all
changes since V124. The two patches are alternatives for their respective
source trees. In evidence, run the following with the project dependencies.

    PYTHONPATH=../IronMule python -B verify.py /path/to/IronMule-V77-Nachweise.zip

Without the optional archive this checks signed payload digests, pinned
loader receipts and tamper rejection. With it the verifier also reconstructs
the prompt inventory, the missing-launch ablation and the full synthetic
replay. Reproducing the original loader test needs the exact private
libraries and sandbox. The local journal and signing key stay private.

For future separately approved diagnostics, use the V134 Capture adapter
with V131 paired. A trusted supervisor must independently seal the raw
export, compact record and packet bytes for each scheduled pass. Compare
only the original measurements with all existing checks. Refuse a missing
seal or mismatched order, and keep the external loss-counter requirement.
A rejected capture conveys no evidence about kernel speed. Entries 270
and 271 retain the [diagnostic findings](LAB.md#2026-12-27--missing-launches-in-the-55-token-pair)
and the existing pause.

### How to verify V129 through V132

Verify the V132 checksums and extract the IronMule directory from
V124-Stand. Overlay V132-Update in a fresh directory. It includes all
source changes since V124. Use the new evidence directory and run

    PYTHONPATH=../IronMule python -B verify.py

This checks the frozen build and load reports, the Python packing
oracle and all synthetic overhead comparisons. It does not execute
the library. The separate offline.py script can rebuild it from the
exact original GGML tree, matching staged CUDA 12.8 kit and pinned
dependency libraries on an isolated Linux host. The V132 receipts
contain their digests. The driver stub is for the offline linker only.

The [journal reader](../lab/portable_gpu/dream_backend132_memory.py)
binds the V128 decision, host writer, build plan, compression checks,
ABI evidence and observer simulation. Entries 268 and 269 are local
diagnostic records. Recovery from the parent and current checkpoints
preserved the pause. All 19 altered attachments were rejected. The
journal key and compiled image stay private. The [lab report](LAB.md#2026-12-27--checking-the-observer-itself)
explains the remaining device requirements.

### How to verify V125 through V128

Verify V124-Stand and the V128 checksums. Extract the IronMule directory
from the V124 base and overlay V128-Update in a separate directory.
Use the V128 evidence directory. Keep V77-Nachweise as an intact
archive for the optional original trace check.

    PYTHONPATH=../IronMule python -B verify.py /path/to/IronMule-V77-Nachweise.zip

Without the argument the verifier checks the frozen structure report,
the build receipts, Python reference bytes and full synthetic replay.
It can compare payload hashes offline. Verifying the local signature
chain requires the private store. The new receipts link entries 266
and 267 to the V124 decision. They preserve the existing pause. The
[observer study](LAB.md#2026-12-27--matching-expert-choices-to-matrix-calls)
grants no device qualification. G0, prior champions and rollback targets
remain unchanged. A future device needs a fresh local qualification.

### How to verify V121 through V124

Verify the V112-Stand, V124-Update and V77-Nachweise checksums. Extract
the base and then overlay the cumulative update. Keep V77-Nachweise
as an intact ZIP next to the updated evidence directory. From that
directory run the following command using the project dependencies.

    PYTHONPATH=../IronMule python -B verify.py

The replay rechecks the redacted float32 timing stream, target exclusion,
timing errors, shape constraints, V77 marker partitions and broadcast
fixtures. The original panel ZIPs, GPU fingerprints and journal keys
stay private. The [memory reader](../lab/portable_gpu/dream_domain124_memory.py)
binds the V120 decision, V110 evidence, training split, prediction,
validation and unresolved alternatives. Both snapshots restored 265
signed records. Private checks rejected eleven damaged objects,
incomplete deltas, changed identity, repeated claims and stale advice.
The negative result permits only a new diagnostic with fresh evidence.
The G1 and G2 requirements remain unchanged.

### How to verify V117 through V120

Verify the local V112-Stand, V120 update and V77-Nachweise checksums.
Overlay the update on the IronMule directory from V112-Stand. Keep the
new evidence folder separate and put IronMule-V77-Nachweise.zip next
to that folder. Inside evidence run PYTHONPATH=../IronMule python -B
verify.py with assertions enabled and project dependencies installed.
An explicit path to the V77 archive may be given as the first argument.
The verifier pins the ZIP before reading the nested profile. It checks all
150 CPU windows, 2,888 GPU gaps, 76 forecast exclusions and both new
payloads. It executes neither model kernels nor private recovery.

The private store links the paused V116 decision to both immutable input
digests and the per-call diagnoses. Independent reconstruction from the
V116 base and the V120 snapshot verified 263 entries. Damaged artifacts,
stale advice and mismatched archive identities were rejected. These
identity changes were simulated. No live hardware transfer was tested.

### How to verify V115 and V116

Verify the checksums of the local V112-Stand archive and V116 update.
Overlay the update on the IronMule folder from that archive. Use the
new evidence folder by itself. With project dependencies installed,
run PYTHONPATH=../IronMule python -B verify.py from evidence. The
verifier checks the two orders, recomputes 36 triples, 108 time sums,
all control substitutions, six held-out pairs and two replay budgets.
It alters 690 execution receipts in memory and requires both readers
to reject them. No candidate is executed during replay.

Private snapshots at registration, trial completion and offline diagnosis
are bound to the exact V114 base. Recovery checked 261 entries including
five new payloads and rejected altered artifacts and stale advice. The
two device probes use simulated metadata. Private keys and local journals
remain outside the package. The latest advice allows zero new candidates.
The unresolved diagnostic concerns the intervals between expert calls.

### How to verify V113 and V114

Apply the local V114 update to the IronMule directory from V112-Stand.
Keep its evidence directory separate from previous studies. From the
new evidence directory run PYTHONPATH=../IronMule python -B verify.py
with the project dependencies installed and assertions enabled. Check
the archive checksums first. The replay verifies 26 pinned inputs,
regenerates the panel, recomputes 45 graph traces and 20 timing triples
and rejects altered clocks and execution labels. Six payload digests
connect the observations to the previous lesson. The private journal
and credentials stay outside the package. Replay verifies consistency.
It cannot authenticate the private journal or repeat the physical runs.

At record 253 the private journal exceeded the old 40 MiB checkpoint
limit. The new incremental format uses 4 MiB blocks with 4 KiB pages,
a bounded decoder, an exact parent digest, a target digest and a total
limit of 64 MiB. Verify the journal separately after recovery. Keep the
V112 base for these deltas. Both the registration and final snapshots
recovered all 256 entries after replay of any missing receipts. Fault
checks include truncation, changed objects, stale advice, duplicates
and mismatched device metadata. The latter is a simulation. The advisory
choice moves to one fresh interaction study. No serving rights transfer.

### How to verify V110 through V112

The [expert study](LAB.md#2026-12-27--sharing-expert-weights) remains in
the CPU lab. Overlay IronMule-V112-Update.zip onto the IronMule directory
from IronMule-V101-Stand.zip at the same extraction root. From that root run

    PYTHONPATH=IronMule python -B evidence/verify.py

The offline verifier checks source bindings, both independent clock readers,
the intervention, the forecast, the failures and eleven payload digests.
The evidence includes per-node margins and both CUDA header deltas. The
separate rebuild_cuda.py requires the pinned external toolkit and native
tree, a private scratch directory, a CPU-only sandbox and a fresh output
location. The public verifier does not compile or execute generated code.

Records 240–250 reference the earlier local journal. A private restoration
check covered the registered and final states, truncation, changed objects,
duplicate claims, stale advice and a foreign hardware identity. The export
has no signing key or journal. It cannot confer local qualification.
Original and predecessor generations, deployment and rollback are unchanged.

### How to verify V107 through V109

These are CPU experiments from the [output study](LAB.md#2026-12-27--output-projection-by-width).
They cannot promote a generation. Rebuild the local source by extracting
the IronMule directory from V101 and overlaying the cumulative V109
update. Keep the new evidence directory separate from earlier evidence.
With the project dependencies installed, run in that directory

    PYTHONPATH=../IronMule python -B verify.py
    PYTHONPATH=../IronMule python -B verify109.py

The first command also accepts --v77 with the V77 evidence ZIP for
a recount of the archived GPU trace. Both readers recompute outcomes
from the frozen data, including all losses. They do not execute candidate
code, access a GPU or authenticate the private journal. Signatures and
rollback were checked on separate private copies. Store entries 231–239
link the three claims, raw evidence and decisions. No claim may be reused.
An identity change, a missing parent or a stale receipt blocks reuse.
Only the latest diagnosis can request a new observation. It has no
deployment, tuning-policy or rental privileges.

### How to verify V105 and V106

Unpack the V101 source archive and overlay the IronMule folder of
the V106 update. Keep each evidence directory separate. From the V106
evidence folder run `PYTHONPATH=../IronMule python -B verify.py` with
project dependencies installed. Replay requires no model, GPU or provider
credentials. The checker recomputes both CPU decisions and the follow-up
profile. The public evidence excludes the private journal key, weights,
credentials and compiler outputs. The independent replay verifies data
consistency and the recorded hashes. Local journal authentication requires
the original private store.

Entries 219–224 bind the V105 profiles, synthesis, rejection and ablation.
Entries 225–227 preserve the packed integration and veto. A copy verified
at 227 extends to 230 for the whole-wave profile. Both the registration
and final snapshot were restored in isolation. [The next probe](../lab/portable_gpu/dream_wave106_memory.py)
requires the same trace and identity, permits one isolated proposal
on fresh inputs and carries no deployment authority. It is local research
state. No serving generation advanced.

### How to verify V104

Overlay the IronMule folder in the V104 update on the V101 source.
Keep earlier evidence folders separate. From the V104 evidence folder
run python -B verify.py with PYTHONPATH set to the resulting source
root and project dependencies installed. No GPU, model, credential or
network access is required. The offline check recomputes 14 group clocks,
four forecast errors and the veto. It mutates every call in turn.

The [recovery path](../lab/portable_gpu/dream_order104_memory.py) binds
the surviving plan and measurements to the verified V103 tip. Entry 216
is explicitly a reconstruction after a runtime restart. It carries no
original signature time. Entries 217 and 218 preserve the evidence and
rejected decision. The follow-up requires the current local tip and
matching study and device identity. It grants no serving rights.

### How to verify V103

Overlay the IronMule folder in the cumulative V103 update on the V101
source. Keep the evidence folders separate. From the V103 evidence
folder run python -B verify.py with PYTHONPATH set to the resulting
source root. Project dependencies are required. The verification reads
the reduced archive offline. It recomputes policy choices, wave-level
control failures and comparisons in a second implementation. The
original receipt check uses the separate local transfers.

The [journal](../lab/portable_gpu/dream_switch103_memory.py) binds the
V102 rejection and V92 data to the training split, rankings and action
order, then to the veto and its proposed negative control. Repeated
claims and stale or changed evidence cannot transfer a permit.

### How to verify V102

Start with the exact V101 source and overlay the V102 update.
Keep the earlier evidence separate. Set PYTHONPATH to the resulting
IronMule directory and run python -B verify.py from the V102 evidence
folder. The offline check recomputes the forecasts, route geometry,
one-step UCB1 decisions, random expectation, paired losses and omission
tests. It checks the sealed build receipts. It needs project dependencies
and does not require the model, journal key, GPU, account or compiler.

The [memory entry](../lab/portable_gpu/dream_regret102_memory.py)
binds both original training records, the V101 veto, the frozen
prediction claim, the evidence and the next question. The journal
rejects stale tips, foreign backend identities, repeated collection
and damaged records. Replay cannot authorize adoption or spending.

### How to verify V101

Use the V101 source tree and run the offline verification script
from its evidence folder with the source directory on PYTHONPATH. The offline audit reads the archived CUPTI
trace, the original and observed CPU records for both panels, the
precommitted forecasts, build receipts, dispatch records and the
decision audit. The check needs project dependencies. It does not
invoke the CUDA compiler, a driver, a model or a provider.

The local study has three entries for the claim, evidence and
retirement. It depends on the V100 veto and verifies the V90 training
observations against their original journal entries. A different
backend fingerprint, different trial or changed tip invalidates the
advice. No replay can authorize a run.

### How to verify V100

From the extracted V100 evidence folder run
`PYTHONPATH=../IronMule python -B verify.py` with the project dependencies
installed. No GGUF, network or private key is needed. The replay
compares the stock paths, numerical checks, 64 timing records,
precommitted predictions and both scoring implementations. It tests
28 evidence changes. The native source delta in backend.patch targets
the pinned upstream repack.cpp. Never install this laboratory build
as a serving backend.

The private study adds eight records to V99, including independent
claims for stock, numerical checks and timing. A diagnostic requires
the correct CPU identity, trial and final journal position. Replay
grants no launch or adoption permission. The parent records remain
in their own archive.

### How to verify V99

Set `PYTHONPATH` to the extracted `IronMule` directory and run
`python -B verify.py` from the V99 `evidence` folder with project
dependencies installed. This replays 20 serial baselines, 80 CPU
waves and both calculations without access to the model or provider.
The files include the clocks, physical row digests, frozen forecasts,
matched baseline scores and separate retrospective bounds. The
private journal and its key remain local. The V98 archive separately
retains the earlier records.

The private study is a single-use child of the V98 lesson. The
journal stores enrollment, claim, frozen prediction, evidence and
retirement. A new device, different evidence or a changed journal
position invalidates the guidance. Replay cannot authorize another
trial, change thresholds or install a serving path.

### How to verify V98

The complete local archive keeps V97 evidence under `evidence/v97` and
the V98 series directly in `evidence`. With project dependencies installed,
set `PYTHONPATH` to the extracted `IronMule` directory and run
`python -B verify.py` from `evidence`. It replays the worker records,
recomputes the frozen fit, checks every native treatment and compares
the result with a separate standard-library implementation. It also
challenges the verifier with modified measurements. No service, GPU,
model file, account or local signing key is needed to audit the receipts.
The archive does not grant authority to submit a second run.

The private study journal binds the signed V97 retirement to one serial
enrollment, a numerical check, one worker experiment and its train-only
commitment. Its last lesson is advisory and tied to the same hardware,
model, evidence and journal position. The local tests cover restarting
from the predecessor, changed hardware, repeated claims and damage to
five stored artifacts. The V98 worker path has no production switch.

### Replaying the V97 worker study

[The worker experiment](LAB.md#2026-12-26--what-can-a-faster-reader-change)
has separate receipts for serial qualification, the interruption and one
continuation, fitted predictions, observations and the final veto. The
private journal records 185 entries. Only the matching device and original
trial may reuse this lesson. The suggestion identifies a measurement
boundary and cannot start another run or activate the tested reader.

After assembling the V97 update, run
`PYTHONPATH=../IronMule python -B verify.py` from its evidence directory.
The two independent checks recompute held selector scores and per-request
worker outcomes. They require no model, accelerator or credentials.
Reconstructing the private journal separately requires the original
locally owned history. Do not retry the consumed measurement claim.

### Replaying the V96 learning check

[The study](LAB.md#2026-12-26--which-candidate-deserves-another-measurement)
uses the pinned parent and HTTP histories. From the project root run

```bash
python -B -c 'from lab.portable_gpu.dream_credit_race import run; print(run()[1])'
```

With the reconstructed evidence directory as the working directory,
run `PYTHONPATH=../IronMule python -B verify.py` to also check the
independent arithmetic and the mixed timing projections. Rebuilding
the private journal requires its original locally owned parent. The
download excludes keys, account access and private HTTP captures.
A second claim for either experiment is refused. Replaying a result
does not authorize a retry. The earlier recorder is retained as data
and the replay receipt binds the current verifier.

Fresh Live-Y screens include `paired-drift-v1` in the runtime and
recompute the warning decisions on replay. A confirmed last-wave
counter is required to localize delays to the earlier group. The
timing attachment is outside the Watcher verdict and is checked
again against the trial on journal recovery.

### Checking when an intervention starts

[V95](LAB.md#2026-12-26--did-the-intervention-precede-the-gain)
links the serial claim and enrollment (165–166), bounded trial (167),
precommitted fit (168), evidence and retired ranking (169–170) and
retrospective timing check (171). The last check preserves prior scores.
No diagnostic grants permission to repeat a measurement, rank production
code, spend money or serve a candidate.

### Keeping the missed forecast in memory

[V94](LAB.md#2026-12-26--can-one-clock-predict-the-end-of-a-mixed-wave)
links serial enrollment (156–157), HTTP claim (158), the committed weight
(159), independent checks and retired rule (160–161), worker replay claim
and evidence (162–163) and the refusal to subtract observer cost (164).
The journal rejects a duplicate launch. A clean reconstruction must match
all nine commitments. The lab records never grant serving permissions.

### Keeping endpoint models separate from observed speedups

[V93](LAB.md#2026-12-26--which-mixed-intervals-must-move-together)
records the fixed diagnostic (151), independent review (152), rejected
selection policy (153), worker falsification (154) and conditional transfer
on different tasks (155). The CPU checkpoint uses a measured intermediate
result. It cannot rank unseen code before execution. Preserve the previous
six dispatch checks and every existing Watcher veto.

### Separating acquisition errors from ranking errors

[V92](LAB.md#2026-12-26--which-decisions-did-dream-get-wrong)
links a single-use forecast (145), direct probe replay (146), rejected
ranking (147) and next diagnostic branch (148) to V91. Two post-hoc
records cover bounds with untouched clocks frozen (149) and a duplicate
search filter (150). They cannot train on the held cards, change the
Watcher, start a lease or authorize G2. Keep G1 and all six dispatch checks.

### Distinguishing forecast quality from decision quality

[V91](LAB.md#2026-12-26--which-path-did-each-block-take)
preserves the single-use fault plan (141), independent evaluation
(142), conflict between calibration and detection (143) and
post-hoc sensitivity (144). The historical source hashes are
checked before reconciling the two import separators added by
the formatter. The four diagnostic images remain ineligible for
timings. The recovered policy still requires all six checks.
Corrupting the simulator, build, results or independent receipt
stopped verification, decision and append until restoration.

The V91 update includes the V90 additions. Use both original
V87 archives and the V89 update as described in INSTALL.md.
From the reconstructed evidence folder run the following checks.

```sh
python -I -S -B independent.py .
PYTHONPATH=../IronMule python -B verify.py
```

The two raw CPU traces support a replay of the held-out faults
without loading model weights or accessing a device.

### Remembering when a search prior fails

[V90](LAB.md#2026-12-26--which-projection-tiles-can-use-eight-columns)
links the single-use plan (137) to both V89's decision and V88's
measurements. The evidence (138) includes the sealed forecast,
compiled kernel digests, CPU measurements and independent evaluation.
The lesson (139) retires the prior. The sensitivity check (140)
keeps the result separate from the post-hoc ordering analysis.
A fresh private journal reproduced all four payloads. Damaging
the routes, integrated build record or independent evaluation
blocked verification, decisions and writes until recovery. The
original and previously qualified settings remain unchanged.

From the V90 evidence directory, run the following offline checks.

```sh
python -I -S -B independent.py
PYTHONPATH=../IronMule python -B verify.py
```

The V90 update takes the two V87 archives and the V89 update as
inputs. Its installer verifies every reconstructed file. No model,
private journal key or GPU binary is included in the V90 changes.

### Localizing a segmentation failure without accepting a changed reference

[V89](LAB.md#2026-12-26--where-does-splitting-a-prompt-change-the-result)
adds a plan claimed once (133), per-token evidence (134), the
predeclared group evaluation (135) and an individual risk check
with the archived A6000 shapes (136). A grouped prediction can
pass while a particular input fails. Both outcomes remain in the
journal. The last entry prohibits using the prediction for a
serving decision. Neither record authorizes another worker.

The V89 update applies directly to the two V87 archives and includes
the complete V88 evidence. After assembly as described in INSTALL.md,
run these commands from the evidence directory.

```sh
python -I -S -B independent.py
python -I -S -B verify_segment.py
python -I -S -B score.py
PYTHONPATH=../IronMule python -B check89.py
```

Append `--model <local-0.8B-GGUF>` to the last command to exercise
journal recovery in the matching private CPU environment.
The first command validates the compressed row digests, including
the order in which the observer first saw them. The third rebuilds
the training labels from swapped V88 observations and validates
predictions against reverse repeats. From the source directory,
`python -m lab.portable_gpu.dream_segment_memory ../evidence`
recomputes the primary report without launching a model.

### How to verify V340 through V349

Check the V349 SHA256SUMS file before unpacking. Apply the cumulative
V349 update over a clean V124-Stand. In the evidence directory use
the project environment with the restored IronMule tree on PYTHONPATH.
Run `python -B verify.py` with optional paths to the V77 evidence archive
and V88 update archive, in that order. The [reader](../lab/portable_gpu/dream_dense349_memory.py)
checks the quarantined schedule, corrected clocks, advisory learner,
cold engine trial and unseen test, including rejections and the saved
prediction error. Verification runs no model or compiler. The sealed
local checkpoint and its predecessor are recovered separately without
exporting their key or private raw material.

V349 retains the grouped implementation and all earlier generations.
The experiment used four CPU blocks with a complete output projection.
No serving default, G1 baseline, CUDA authority or deployment threshold
changed. The [research log](LAB.md#2026-12-28--from-dense-integer-arithmetic-to-first-tokens)
distinguishes physical operator costs from offline search decisions.

### How to verify V350 through V359

Check the V359 SHA256SUMS file before unpacking. Apply the V359
update to a clean V124-Stand. In the evidence directory run
`python -B verify.py` with the reconstructed project on PYTHONPATH.
The two optional arguments are the V77 evidence archive and the
V88 update, in that order. The [reader](../lab/portable_gpu/dream_joint359_memory.py)
checks the retained initialization failure, replay of the repaired
operator, the complete engine study, deadlines, individual search
purchases and stored model state. This verification needs no GPU
or provider account.

The authenticated research journal holds 359 entries. It recovered
the latest state and the 357-entry parent independently and refused
changes to the evidence. Neither journal entry authorizes model
deployment. The private key remains outside all packages.

### How to verify V360 through V366

Verify IronMule-V366-SHA256SUMS before extracting the V366 update
over a fresh V124-Stand. In the evidence directory run `python -B verify.py` with the reconstructed project on PYTHONPATH. Optionally
supply the V77 evidence archive and the V88 update as the first and
second arguments. This [local reader](../lab/portable_gpu/dream_slab366_memory.py)
checks the archived clocks, recomputes both nominations and checks
every validation response and training prefix. It makes no provider
or model calls.

Study V366 closes with 361 local entries. The repeated submission
added none. Both that state and its 359-entry predecessor were
recovered separately from the protected checkpoint. The private key
stays local. The study label is independent of the entry count and
the deployed generation.

### How to verify the V376 CPU study

Verify the V376 SHA256SUMS file before applying the V376 update to a
fresh V124-Stand. In the evidence directory use `python -B verify.py`
with the reconstructed source on PYTHONPATH. You can also pass the
V77 evidence archive and the V88 update as the first two arguments.
The [reader](../lab/portable_gpu/dream_vocab376_memory.py) checks all
receipts and both phases independently of any compiler or provider.

For an offline comparison of the two lookahead modes with four simpler
searches use the installed CLI or the local module. The exact standalone
input is IronMule-V376-CPU.json, also shipped as evidence/cpu373.json.
Pin the expected digest separately. It checks bytes. It cannot certify
a different data set as an authentic measurement.

```sh
study=IronMule-V376-CPU.json
pin=4d2e2c036aedd5240c2fdb5f1e1923f34695e7270db8e1538dd309a4dde2bd5d
python -B -m ironmule_cli dream --replay-cpu "$study" --sha256 "$pin" --dry-run
python -B -m ironmule_cli dream --control-risk "$study" --sha256 "$pin"
```

Both commands are read-only. For a durable local replay supply a private
`--state-dir`, omit `--dry-run` and add `--through 6`. Resume at
the same root with `--previous` set to the returned journal tip and
omit `--through` to finish. The count is absolute. Repeating the
same call adds no duplicate record. A stale tip or changed evidence
blocks the update. The observer never votes. The CLI never loads a
model, compiles code, updates a serving policy or promotes a generation
in these two modes.

The independent research checkpoint now contains 363 local entries.
Recovery reconstructed it and its predecessor with 361 entries. A
portable CPU study alone cannot supply release permission.

### How to replay the V386 learning curve

The read-only command accepts a paired CPU study with eight programs,
four context features and complete, disjoint training and validation
groups. It fits the same ridge model on zero, two complementary
portions and all of the training observations. It verifies every
commitment and reports per-program forecast loss separately from
search regret. This command never stores a model, starts a measurement
or activates a serving change. From the project root use the supplied
data file and the matching SHA-256, with a path to the study if needed.

```sh
study=IronMule-V386-CPU.json
pin=9c7ed9dee78d1de40f8998112ce9db3df80d2cdda3404b0db07423cf570dc545
python -B -m ironmule_cli dream --learning-curve "$study" --sha256 "$pin"
python -B -m ironmule_cli dream --replay-cpu "$study" --sha256 "$pin" --dry-run
```

The general replay accepts the per-layer pairs but does not inspect
the original compiler or worker. The separate evidence verifier
reconciles all calls, controls, forecasts and the decision before
the learning record is appended. Changed hardware, policy, evidence,
a stale training commitment or an incomplete history cannot grant
a qualification. The G0 and G1 artifacts are unchanged.

### Replaying the row assignment study

V396 records trial outcomes and advice in the research journal.
G0, G1 and the service selection are unchanged. Use the complete
V396 CPU data and the independently supplied digest for a read-only
replay of the 256 responses from the project root.

```sh
study=IronMule-V396-CPU.json
pin=feef4e4dd2e2c0a89bad3d8600df5ff86bb9cf83c14da3d0590b49f18caf30aa
python -B -m ironmule_cli dream --ablations "$study" --sha256 "$pin"
python -B -m ironmule_cli dream --learning-curve "$study" --sha256 "$pin"
python -B -m ironmule_cli dream --replay-cpu "$study" --sha256 "$pin" --dry-run
```

The ablation command checks all eight program identities before
assigning names to three factors. It holds other factors constant,
preserves both orders and uses both controls for an interval of
possible effects. The interval measures sensitivity to the controls.
No statistical coverage is assumed. The training-only selector chose
zero change for all seven effects. All effects remain unresolved.

The learning curve compares equal search caps of three attempts and
three times the task's reference time. With 128 training labels, the
policy found local hits on 16/16 tasks, compared with 14/16 cold
and 16/16 on just the second training half. Mean strict regret
was 0.01841 with all labels, 0.01546 with the second half and
0.00889 with the existing lookahead planner. Full training
reduced prediction error compared with cold start. Its extra
cost did not buy a consistent search advantage. Keep the pause.

The portable JSON supports independent analysis. The separate
study verifier also checks workers, complete row masks and source.
V396 authenticates the previous V386 release in isolation to replay
its exact checks after three import-spacing repairs in the tests.
The isolated verifier receives no private journal or signing key.
Neither verifier can activate the study.

## Previewing staggered arrivals

The V402 bundle contains a read-only CPU profile. From the matching
source directory, with the profile alongside the source, run

```sh
profile=IronMule-V402-Profil.json
pin=c8f8018cbd22d94d0607dbfcf1729c2480fb839947644209dfd039f4b70f591f
python -B -m ironmule_cli dream --arrival-forecast "$profile" --sha256 "$pin" \
  --wave 31,55,26,30,55,31,27+30,31,55,26,35,30,55,31,55 --lag-ms 30
```

Supply lengths only. For one group use e.g. `--wave 55,26` without a lag.
The output includes slot order, predicted call durations, readiness,
time until first and second token per client and arithmetic sensitivity
at fixed order. The profile describes a prepared cold two-token workload
on one CPU implementation. It cannot authorize training, service changes,
hardware transfer or a rental.

Training used 45 earlier calls, with entire sorted workloads held out
inside selection. Before the new timed waves the rule picked affine costs
separately for prefill and decode. Across all 20 cases the mean absolute
relative errors were 4.722% for first and 3.795% for second delivery.
The nine additional cases gave 6.671% and 5.443%. Clients were averaged
within waves, then positions within cases, then cases equally.
The rule tied the fixed affine method. A simple cost per row gave lower
first-delivery error on delayed cases (3.548% vs 4.761%). There is no
verified learning advantage on timing. Predicting which source of work
dominates reached 99.792% on the 20 cases. That classification compares the
predicted split with the observed calls and confers no authority.

With the matching source on PYTHONPATH run `python -B verify.py` from
the extracted evidence directory. Optionally add the V77 evidence ZIP
and V88 update ZIP in that order. The verifier checks 118 inputs, derives
the lesson again and rejects every individually truncated input without
access to the private research journal. Both this journal version and
its predecessor are tested by recovery. [Measurements](LAB.md#separating-waiting-from-work)
remain separate from serving generations.

## Locating a changed token

V409 adds an offline diagnostic. From the matching source tree,
using the reduced contrast exported with the V409 evidence, run

```sh
python -B -m ironmule_cli dream --partition-check IronMule-V409-Kontrast.json \
  --sha256 aef2abf91bdb767d1501d4fe0aa58d0a8d8606ce2a10c8541402bef111c09f75
```

The planner constructs a crossover at the changed client, preserving
slots and arrival boundaries. The checker reconstructs all 28 target
conditions, inspects the supplied choices and separates a grouping
effect from a decode effect or an unresolved result. Only the first
case yields paired probes here. The digest binds the file. The
reduced contrast by itself cannot authenticate the raw measurements,
label training data, trigger a rental or update a running engine.

With the matching source on PYTHONPATH, run `python -B verify.py`
inside the extracted V409 evidence. This verifies 157 linked inputs,
reconstructs the [two CPU studies](LAB.md#one-request-two-answers)
and rejects individual truncation of each input. Optional arguments
are the V77 evidence ZIP and the V88 update ZIP in that order. The
advisory journal retains the preceding and the current checkpoint.
The serving generation stays unchanged.

## Offline matrix learning

Dream's V423 lesson links the [two compiler experiments](LAB.md#moving-q4-coefficients)
to the previous numerical finding. Its profile and both policies are
frozen before their respective builds. The first estimates conditional
effects and interactions at every point of the full three-factor design.
The second compares a synthesized writer map and a register constraint
separately and together, penalizing missed predictions in the recorded
units. The synthesis grammar covers lane and row bit permutations.
The surrounding CUDA algorithm and placement choices are maintained
by hand. There is no unconstrained code execution or paid model call.

The finite challenge after compilation tests the observed address
instructions on CPU. It contributes no device measurements. A schema
failure, altered monitor, lost control or missing operation ends the
replay. Rejected layouts and scope limits remain linked to the positive
checks. The journal stores the evidence and advice in one transaction
and can restore the previous checkpoint independently. Serving still
starts from the locally qualified predecessor.

To audit the V423 archive, use the matching source on PYTHONPATH and
run `python -B verify.py` inside the extracted evidence directory.
The verifier checks 160 inputs and rejects truncation of each one.
Optional arguments are the V77 evidence ZIP and the V88 update ZIP.
Replaying the exported checks uses no compiler, driver, GPU or model.
The underlying weights, activations, private objects and journal key
remain local. A new measurement needs its own independent qualification.

## An isolated CPU win did not advance the local champion

The [V424–431 study](LAB.md#reusing-equal-input-rows) retained the
original and every serving predecessor. V355 is a research comparison.
It has no generation number. V431 added a local evidence record and an
advisory lesson after the V423 tip. Exact duplicate submission left
the database unchanged. Separate restores of the new tip and its
parent reproduced 231 and 160 inputs respectively. An advisory
lesson cannot issue a serving decision. G2 still requires a fresh
local G1 and full two-order verification on the same hardware.

## A compiler experiment cannot advance the champion

V439 follows the local V431 lesson. The portable verifier binds the
original compiler arguments, generated header digests, output oracle,
disassembler receipts and machine evidence. It replays the accepted and
rejected forecasts, the eight historical address records and the
conditional next design. With the matching checkout on PYTHONPATH run
the update's evidence/verify.py using Python with bytecode disabled.
The two optional inputs are the V77 and V88 archives. Verification
does not load a compiler, generated program, credential or CUDA driver.

The transaction adds an evidence record and a linked advisory lesson.
A retry must leave the digest unchanged. Recovery checks both the
377-entry snapshot and its 375-entry predecessor. No serving keys,
Watcher changes, generation gains or runtime training labels are
derived from the [structural scores](LAB.md#exchanging-rounded-coefficients).
A new GPU would need a separate device proof and fresh local G1. The
original and the entire previous chain remain available.

## Recording a failed compiler prediction

The V449 update adds two linked, non-serving entries. It retains the two
failed scale-read counts and their operand traces even though all finite
preactivation values matched. The writer derives the lesson from 207
pinned inputs, binds both previous records and commits the pair together.
Replay reconstructs the original public workspace prefix in five failure
tracebacks before checking the earlier digests. The private model-derived
operands stay local. The portable check covers stream hashes, constraints
and receipts. It cannot regenerate those operands.

Recovery checks the 379-entry snapshot and the 377-entry predecessor
from their individual anchors. A retry of the same lesson must leave the
database byte-identical. The experiment awards zero runtime labels and
no generation or device access. See the [staging table](LAB.md#overlapping-the-next-expert-tile)
for the observed counts.

## Replaying a native profile

Use the V453 profile from the paired worker study. The following
command validates the file, checks both control orders and recomputes
the discovery decision and held-out cost projections.

```sh
python -B -m ironmule_cli dream --native-profile IronMule-V453-Profil.json \
  --sha256 d130db26d335164c67e665c633edc3ec187099c0cb3f20b3019403f709836fc1
```

The profile represents verified clocks after the upstream checks.
A supplied digest alone cannot prove numerical correctness or host
identity. The independent evidence verifier checks the full traces,
worker identities, chronology, fixed holdout, program hashes and observed
logit comparisons. A separate calculation based on graph
completion time cross-checks all 144 projected or measured delivery
statistics. It also recomputes the original choice after dropping a
whole discovery case or one full cycle at a time. This sensitivity
check cannot change the selection. The [study](LAB.md#following-both-cpu-workers)
retains 21 native trace rejections, 180 process receipt rejections,
1,536 malformed profile attempts and 150 arithmetic integrity checks. Two fresh CLI processes returned
identical bytes without creating serving state.

V453 links the profile and result to the V449 research checkpoint.
The evidence and interpretation share a transaction and retain the
previous checkpoint. The journal requires the same source and local
provenance at recall. Even a result of `investigate_in_isolation`
has zero production training labels, no authority to allocate resources
and no ability to change the served model.

## Compact CPU study and replay

V458 follows the V453 timeline. The native optimizer can generate and
measure programs inside its isolated laboratory. Inference continues to
use the original implementation. The journal stores 128 discovery
observations, 128 disjoint validation outcomes and 768 directed links
between single-change experiments. Each link points to a real measured
response. A response may be rejected while part of its program proves useful.

Use the supplied portable per-layer study from the V458 evidence set.
These commands compute their results locally and do not write serving state.

```bash
study=IronMule-V458-Versuche.json
digest=ebf47ea895c123b770d8b04e1886e4c333af13458c25e260f7f14c13daa42ce7
for mode in ablations control-risk learning-curve replay-cpu
do
    python -B -m ironmule_cli dream --dry-run "--$mode" "$study" --sha256 "$digest"
done
```

All four readers verify the digest. The ablation reader verifies the
ordered program identifiers first. Earlier studies retain their original
analysis. An unsupported or reordered set fails closed. The selected
factor forecaster is chosen using entire training widths and must
survive deletion of any one such group, both orders and each shape.
Risk predictions are advisory. A control disagreement never authorizes
a promotion. Read [the exact observations](LAB.md#compact-q8-weight-access)
before interpreting the replay. Only a separate, complete comparison on
the target hardware can grant a new generation.

## Tracking a compiler intervention through a rejection

V467 links the CPU study V458 to the last matched kernel study V449.
The program IDs in this study are compiler experiments. They do not
advance the serving generation. The original, local champion, Watcher
and rollback policy do not change. Hardware migration still requires
fresh qualification against both controls on that machine.

The CPU decision model trains only inside the replay. It predicts the
two instruction counts and the probability that a program clears the
structural tests. The compiler interventions are observations on one
fixed workload. Two layouts are not independent devices or workloads.
The same input and pre-activation answer digest follows each of the
64 partitions through the CPU, PTX and SASS checks. The final nonlinear
operation and stores have structural checks only. The diagnostic
process cannot act as the strict process. All four failed schedules
remain ineligible, even if a numerical check later passes.

The evidence package includes a read-only replay. Put the matching
source snapshot on PYTHONPATH. From the evidence directory, run
`python -B verify.py`. It verifies the complete parent identity,
programs, observations, forecast losses and restart commitments. It
does not run binaries from the archive. Private model vectors, memory
keys and executable objects are excluded. The code and the data for
each decision travel together through a single journal transaction.

## Resuming a partially recorded experiment

The V477 evidence follows V467. Read the original receipts before starting
any more work. V474 preserved 62 completed processes, one launch with no
receipt and 20 unfinished checks including that launch. The recovery
verified all 251 retained files and the new inputs against the earlier
commitment. Recreating CPU inputs required four GGUF blocks from 183
verified ranges. The resulting panels and reference bytes matched the
original digests. The two intentionally wrong numerical controls from the
old boot retain only their receipts. No completed trial ran again.

[The resume check](../ironmule/trial_resumption.py) separates monotonic
clocks across boots. It retains the orphan as unpriced time, verifies the
ordered prefix and allows continuation only on the exact next job. The
older observer initially missed an inactive output mutation. Its four
new active-site controls are separate. Two emitted 61,440 correct bytes
each before the fault. The check verifies those prefixes. The SASS
reader also binds all three compiler stages and the fourth executable
command separately. The original refusal remains reproducible.

The [advisory record](../lab/portable_gpu/dream_fragments477_memory.py)
binds 303 evidence files. It retains the program, prior code, expected
and observed counts, prediction errors, reference deltas, intervention
pairs, missing costs and vetoes. A receipt can bind several names to
identical code. Those names do not add independent observations.
A fresh process can recheck the exported evidence using
`python -B verify.py` from its evidence directory with this source tree
on PYTHONPATH. Private weights and the journal key stay local. The
diagnostic policy has no service labels, authority to spend or right
to activate a generation.

### V494 advisory branch

The [grouping record](../lab/portable_gpu/dream_pairs494_memory.py) follows
V477. Its 991 inputs include the frozen plan, prior forecasts, compiled
code identities, controls, counter traces and observed failures. The
offline parent is `pj8x0`, a research build. Its descendants have no G1
or G2 standing. Replaying a study writes no serving record. Changing
hardware requires fresh qualification on the new host.

From the extracted evidence directory with the matching source on
PYTHONPATH, `python -B verify.py` checks the frozen replay and both
journal generations. `python -s -B verify494.py` additionally changes the
bound output digests and raw counters, including cases with updated
container checksums. Neither command needs a model or CUDA. Public
receipts contain answer hashes. Repeating the private numerical experiment
requires the original tensors and toolchain.

### V512 advisory branch

The [warp study](../lab/portable_gpu/dream_lanes512_memory.py) binds
the previous V494 lesson, 88 inherited artifacts and 1,564 newly pinned
inputs. The offline log separates first failures, rejected paths and
the accepted CPU evidence. No program in this study has a serving
grant or a 35B performance label. Both the unpaired and mixed readers
need isolated device qualification. Generation still requires a new
local G1, then the entire G2 comparison in both orders. A new GPU
requires a fresh qualification on that device.

### V531 advisory branch

[The transfer study](../lab/portable_gpu/dream_nibble531_memory.py)
retains 124 files from V512 and pins 1,847 more. It connects the frozen
prediction, intervention, full image, CPU answers and rejections. No
record grants a device run, a generation change or a service training
label. V512 and the original G0 remain recoverable. To claim G2,
requalify G1 locally on the target GPU first. Compare every candidate
against that G1 with both controls in both orders, all workloads and
unchanged accuracy, latency and throughput criteria.

### V552 advisory branch

Starting at the eight V522 paired leads rejected only on the gap test,
Dream preserved all 64 factorial cells and 16 rejected alternatives before
trying 48 index interventions. The new path uses the ten inverse factors
of x_pg9. The 4 in `4x_pg9` identifies an address program in this panel.
It denotes neither a generation nor a rank. The winner of the structural
screen has no device result. Both prior readers and every local champion
stay unchanged. The lesson retains the incorrect causal prediction.

The CPU verifier now derives the route register and both inactive-branch
locations for the checked binary. In the first revision the old register
was undefined. A second check assumed the previous program length. The
first failure stopped before arithmetic, the second before the paired
calculation. A fresh CPU build retained the complete challenge list and
added six negative cases. Earlier records still contribute resource costs.

### V570 offline lesson

The previous V552 checkpoint and the new one remain separately
recoverable. The decision record contains three accepted and three
refuted structural predictions. These refer to generated machine code
only. There are no additional serving labels. The service champion,
both controls, device identity checks and rollback policy are unchanged.
The next experiment must check fresh routing distributions and include
the producer's cost. The plan pauses before device admission.

### V590 offline lesson

The direct lab predecessor is V570. Its measured service predecessor is
still G1. The writer was checked against a forecast on fresh four-block
CPU data. Ten individual stress layers cost more issued instructions
with V570 than with V531. Dream omitted none of them. V583 cuts seven
sites in the paired loop and adds one setup site. The common single
path is unchanged in the accounting. The resulting isolated projection
is lower on 177 maps and equal on 69 compared with V570. All 246 cost
less than V531 and V552 in this model.

Those 246 rows include 237 different histograms. They do not measure
throughput, correctness of the full model, or a hardware limit. No
promotion, budget action, new service training label or G2 follows.
The local advisory record can be restored independently of the G1
champion and of the previous advisory checkpoint.

### V598 advisory replay

The predecessor of this lab record is V590. The comparison for
the next service generation remains a newly qualified G1 on the
target host. No serving data or release threshold changed. Both
orders and the two controls remain mandatory. A stopped job can
resume only after a fully verified prefix of complete layers.

The replay checks numerical correctness through both projections
before activation. It leaves GPU execution, subsequent layers, output
tokens and serving metrics open. The policy comparison found a
regression with extra history. It stores a rejection and its numerical
evidence. The new journal segment preserves the previous two
evidence/lesson pairs under a fresh local key and a verified link to
the prior journal. A temporary restart rehearsal restored all 1,896
files of the previous lab lesson. None of these records can promote,
train or replace a serving generation.
