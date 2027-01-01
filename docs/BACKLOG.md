# Speed backlog

What IronMule is trying to reach, the work that is open, and what was measured and rejected. Nothing here is a
result unless it says so and names an experiment.

Cleaned up on 2026-11-16 (owner: "we clear out, so it is clear again what we want to reach here"): entries that
were answered left the file, as its own rule always said. Each keeps one line under "Closed entries" so that an
identifier in the code or the documents still resolves. The full text of every removed entry is in this file's
git history before that date. Lab notes are in [LAB.md](LAB.md), the validity domain in [LIMITS.md](LIMITS.md),
the phases to a product in [ROADMAP.md](ROADMAP.md).

Warm GGUF chat-template compilation was removed from the request path. The paired
Qwen3-32B and SmolLM2 measurements are recorded in the [lab notebook](LAB.md#2026-11-18-gguf-chat-template-rendering-on-the-cpu).
The remaining end-to-end target is higher output throughput with first-token latency
and answer quality preserved at each measured load against both reference servers.

The [paired clock audit](PERFORMANCE_MODEL.md#where-the-55-token-pair-spent-time)
puts the Q4 gate and up projections first for the 55 + 55 prefill on the
recorded RTX A6000. The [full projection check](LAB.md#2026-12-30--checking-every-gate-and-up-projection)
now covers all host words under five dispatch rules. The device rehearsal
used simulated outputs. Resolve the isolated driver startup on the RTX
A6000, check every fused result against the independent scalar epilogue
and run both orders with unchanged guards. Reject any shared error or
unverified launch. Include the descriptor writer in the follow-up CUDA
profile. The tile forecast and the earlier probe ranker remain in research.
Neither beat its simpler control on the full retained population.

The [first complete A40 comparison](LAB.md#2026-12-30--a40-restart-changed-the-w4-table)
completed both weight formats but changed the W4 dispatch table at
restart. Preserve all discarded rows. A new measurement needs the
[repeatable memory profile](COMPARE.md#keeping-a-w4-comparison-stable-across-launches),
all six loads, three rotating rounds, the original TTFT definitions and
fresh grades. Reuse no timed batch. This comparison carries no authority
to adopt a 35B generation.

For Qwen3.5-35B-A3B on RTX A6000, [V18 and V19](WIDTH_HANDOFF.md) leave
G2 open. Test the new two- and four-row reduction independently and
requalify G1 locally. Measure the final two-request wave separately when
diagnosing mixed throughput. Keep both controls and all latency gates.

The [two isolated panels](LAB.md#2026-12-26--two-isolated-kernels-on-one-rtx-a6000)
passed on the same RTX A6000. Preserve the [earlier four losses](LAB.md#2026-12-23--the-paired-prefix-j8-veto-on-rtx-a6000)
and the 41 timings per arm in both orders. The 29-row remainder still has
the smallest J8 margin. Check high-percentile first-token latency as well
as medians and throughput in the mixed wave and at two and four clients.

V598 follow-up · The [packed dot product](LAB.md#2026-12-30--checking-every-gate-and-up-projection)
preserves the two FP32 channels on the synthetic activation panel. The
new implementation vectorizes across columns on the CPU. The model's
CPU backend uses a different activation layout. Check real inputs,
packing cost, empty routes, alignment and cache behavior on the target
backend before changing a server. Stop on any numerical or dispatch
failure. Test the fallback for stale search history on future data. The
eight lost inspections came from one family and are insufficient to
enable the new policy.

V590 follow-up · Check every live expert projection on the fresh CPU
inputs. Rebind the actual permutation, table, packed activation and Q4
slabs to a reference for each layer and validate scatter coverage.
The existing reader test uses 68 archived real groups and 52 synthetic
groups. The 159 new maps test the writer and price the reader by width.
A prompt-repeat cache misses all ordinary inputs in the two surveys.
The unresolved risks are register dependencies, cache misses and real
latency. Keep the service and the generation gate unchanged.

V570 follow-up · The instruction excess on the old 55-token pairs has
been removed in the trace model. Freeze the new rule before exposing it
to fresh expert assignments. Trace the table writer as well as the reader
on both spread and concentrated workloads. Look for an independent method
to reduce the extra instructions in the paired branch. Avoid choosing a
branch on the basis of its byte count alone. GPU speed and G2 remain open.

V552 follow-up · The combined reader meets the structural checks and
retains the input savings. The largest extra instruction count starts
before the reduction on the single-tile path. Investigate this setup and
work repeated in the reduction. At unchanged allocation and producer cost,
saving four sites per iteration only on singles would still regress four
of 87 maps. Require every map and both paths. Keep V531 and the V512
paired control. Investigate real cache hits and stalls separately.

V531 follow-up · Compiling the same read earlier in the source still
left it behind every asynchronous copy in all 128 paired steps.
Vary address lifetimes independently of data layout. Reject any loss
of overlap, extra load or register spill. Keep both earlier readers,
the [stronger unpaired candidate](LAB.md#using-the-high-four-bits-directly)
and the older selector as controls. Additional training gave lower
utility on this intervention.

V512 follow-up · When the required load order changed, the pretrained
selector lost four points against a cold start on both held-out branches
of an [offline screen](LAB.md#sharing-quantization-work-in-a-warp).
Compare calibration and regret using only earlier outcomes. Fix the
strategy before measuring a fresh search space. Keep the unpaired reader
as a control for the additional input savings from pairing.

V494 follow-up · The [J8 reader study](LAB.md#sharing-expert-weights-across-two-tiles)
found a repeated cost in the inner reduction. Test converting the same
activation scales once per cooperative group. Vary pairing independently,
preserve the row and column mapping, and account for extra shared memory,
barriers, bank conflicts and instruction count. Keep the existing binary
available. A local G1 and both G2 orders are still required.

V477 follow-up · Reconstruct the short-pair time budget from the archived
GPU calls. Count overlapping work once and separate the widths and weight
formats before generating another candidate. The [register study](LAB.md#when-using-fewer-registers-adds-work)
exhausted its three schedules at two bounds. This leaves the device limit open.

V467 follow-up · Test the [J16 register limit](LAB.md#issuing-and-committing-a-tile)
by shortening the live ranges of matrix fragments. Preserve the output
tree, load counts and the distinction between issuing and committing.
The J8 reader retained 7 instruction reductions. No GPU activation.

V458 follow-up · The [compact data paths](LAB.md#compact-q8-weight-access)
reduced replicated storage. The preselected program failed the primary isolation gate.
The evidence does not justify an integrated trial of this program.
Keep all held-out vetoes and separate operator timing from request timing.
Test the exact predecessor locally before evaluating a new service mode.

V453 follow-up · The [paired CPU timelines](LAB.md#following-both-cpu-workers)
now distinguish overlapping work from synchronization. Require evidence
on the selected shape and an intervention distinct from row grouping,
column pairing and chunk ownership. Keep the uninstrumented engine and
both controls. A smaller isolated cost still needs an independent
whole-path test with fresh prompts.

V449 follow-up · The [two-width staging experiment](LAB.md#overlapping-the-next-expert-tile)
found useful instruction windows and extra instructions. Keep the two
rotation vetoes. Measure the unexplained portion of the CPU prefill
timeline before spending more on compiler experiments. Any new GPU
study still needs the two local G1 controls and the full G2 trial.

V439 follow-up · Test the [Q4 staging plan](LAB.md#exchanging-rounded-coefficients) with independent address, epoch and arithmetic checks on both right operand widths. Compare reserved memory alone, buffer rotation, prefetch and last-use barriers separately. Keep the 55-pair, the 55/26 mix and the 149-pair. The shorter address expression alone gives no speed ranking.

V431 follow-up · [When an isolated win disappears](INFERENCE_PROFILE.md#separating-a-local-saving-from-an-engine-loss). Use the deadline analysis to localize expensive work in the failed CPU windows. Require a different intervention, a fresh validation panel and proof that it acts on inputs where the row detector cannot save a tile. Keep all six research controls and the independent service gates.

V423 follow-up · [Q4 layout ablation](LAB.md#moving-q4-coefficients) found two candidate maps. Preserve the existing controls and all adverse effects. Before a device trial, verify the active J=8 fraction and device isolation. Screen arithmetic, synchronization and spills separately. Keep every research-only register constraint out of the service. An A6000 result still requires a new local G1 qualification and the full two-order study.

V409 follow-up · [Crossing prefill and decode](LAB.md#one-request-two-answers) localizes the earlier discrepancy to prefill grouping on one CPU input. Keep the paired predecessor as the authority for that load. Target the expensive multiply without changing arithmetic order or silently switching the comparison. Recheck on unknown inputs, all layers, local hardware and the complete service.

V402 follow-up · [Arrival traces](LAB.md#separating-waiting-from-work) found a different second token on one identical 55-token input. Isolate prefill composition, slot, KV state and decode width by intervention and restoration. Check full logits against the unmodified engine before timing a schedule or changing admission. Preserve output identity and qualify every serving change on the target device.

V396 follow-up · [Row assignment](LAB.md#letting-workers-claim-more-rows) failed to remove the projection vetoes. Keep the negative results in Dream. Measure availability, admission and work ahead of each client with identical tokens and an unchanged-code control. Include 7+9, 10+6, 2+14 and unseen groups. Record which callbacks see each request. Require a separate on-device proof for any inference change.

V386 follow-up · Keep both input-pair promotions empty. At least two of the four vetoes require changing row ownership or reducing worker charge. Compare a bounded dynamic work distribution with static ownership on entirely new tasks, verify each output row and charge the coordination overhead. Test staggered admission separately. Keep device qualification and the independent gates intact.

V335 follow-up · The [arithmetic transfer](LAB.md#2026-12-28--from-one-matrix-to-two-replies)
failed against the grouped predecessor after the earlier
[copy intervention](LAB.md#2026-12-28--packet-reuse-and-restart).
Keep both vetoes. V339 separates dense and routed down projections,
including tiled and short experts, by actual execution. Require new
code, fresh inputs and both control orders before another transfer.

V322 follow-up · Keep startup faults separate from kernel labels.
Require a clean, independently observed device probe before any new
CUDA measurement. The code 304 at initialization leaves the operating
system failure unexplained. Preserve both filters, all resource limits
and both service controls. See the [failure record](LAB.md#2026-12-27--cuda-startup-and-journal-recovery).

V314 follow-up · Separate the effect of reading a large expert bank
from arithmetic in [the native trial](LAB.md#2026-12-27--native-q8-expert-projections).
Measure new operands, preserve the grouped control and account for
both individual latency spikes and the cost of the second proposal.
A short-pair regression still blocks a general recommendation.

V306 follow-up · Measure the [native Q8_K contract](LAB.md#2026-12-27--output-rows-in-parallel)
with separately held routes. Test the cost of packing once and keeping
the weights resident. Track numerical savings and rare vetoes separately.
The frozen V300 test set is exhausted. Keep the CPU strategy advisory.

V297 follow-up · Compare the [wide Q4 read](LAB.md#2026-12-27--reading-q4-scales-together)
with both its packed predecessor and the original. Include the
four-read control to distinguish layout arithmetic from instruction
width. Count actual J8 dispatches and memory traffic before attributing
any time to coalescing. Keep the pair exchange as a distinct trade-off.
Test whether earlier CPU timing data can guide new CPU choices. Keep
the hardware scopes and qualification decisions independent.

V291 follow-up · [The device trial](LAB.md#2026-12-27--a-stopped-device-study)
ended before the worker started. Do not retry the same booking or
score its kernels. Reconcile all debits against per-resource and
aggregate provider data first. Explore traffic of the original Q4
block layout locally. Count unique data separately from requested
memory sectors. A new experiment needs an independent reason, its
own confirmed coverage and the same hard time and safety bounds.

V282 follow-up · [V275 and V277](LAB.md#2026-12-27--packed-weights-in-the-matrix-loop)
demonstrated two ways an intermediate representation can mislead
the optimizer. The compiler already removed redundant conversions,
and one padded layout uses wider coefficient transfers. Use the
machine instructions to plan the next ablation. Validate the real
Gate and Up dispatch, masked tails and fused output before measuring
device time. Hold route order, weights, DS4 input and the original
fallback fixed. Keep all existing budget, quality and service gates.

V272 follow-up · The [local CPU contrasts](LAB.md#2026-12-27--which-work-disappears-on-the-cpu)
identified scalar scale and minimum extraction as a useful target in the
strip test. The standard CUDA implementation already processes packed
fields in parallel. Inspect the actual target instructions before
investing in a device intervention. Require independent input, output
and resource checks and reject any proposal that depends on transferring
the CPU speed ratio. Keep the existing service and budget protections.

V262 follow-up · Test the [expert pairing rule](LAB.md#2026-12-27--sharing-an-expert-across-two-tiles)
on Q4_K arithmetic. Separate the cost of deciding which tiles to pair
from the work saved by sharing weights. Include inputs with no usable
pairs. The compiled SM86 candidate increases register demand. Confirm
addresses, real output, occupancy and execution before assessing
latency. Keep the two budget ledgers separate and protect unresolved
charges.

V257 follow-up · The complete [observer image](LAB.md#2026-12-27--loading-the-complete-observer)
passed a private stub load. Before device use, bind the exact live
driver, real GGML registry, recorder and scope to the same worker.
Require independent budget coverage and shutdown. A passive diagnostic
cannot replace fresh G1 qualification or count toward G2.

V253 follow-up · Before transferring the [one-route observer](LAB.md#2026-12-27--one-route-through-both-projections),
establish independent cost coverage and check the complete diagnostic
image, actual recorder and input eligibility. Require separate controls,
disposable workers and a fresh supervisor challenge. Preserve the
performance pause and keep instrumented runs out of qualification.

V249 follow-up · Bind the [connected arithmetic check](LAB.md#2026-12-27--following-an-expert-route)
to an offline-compiled passive observer with verified route and device
operand identity. Include DS4 group sums. Reject partial data, crossed
routes and stale records. Keep capture separate from timing. No transfer
of decode evidence to prefill and no change to the performance pause.

V245 follow-up · Connect the [instrumented writer](LAB.md#2026-12-27--observing-both-swiglu-inputs)
to packed Gate and Up results, DS4 quantization and Down. Check argument
order, scale, sum and codes independently. Preserve the signed pause
and keep host arithmetic evidence separate from CUDA observations.

V241 follow-up · The [packed arithmetic diagnostic](LAB.md#2026-12-27--paired-packed-projections)
stops before GLU. Check the internal Up/Gate operands independently
before applying any inverse permutation and prove complete output
coverage over the actual row strides. Keep device math and transfer
unresolved until measured. Preserve the performance pause.

V237 follow-up · The [integer probe](LAB.md#2026-12-27--sharing-a-weight-fragment)
preserves every destination in simulation. Verify full-K accumulation,
the scale and minimum terms and the interleaved gate/up output layout
before considering any transfer. Preserve a separate proof for Q5_K.
Pair counts do not measure the effect on time or memory bandwidth.

V233 follow-up · The [DS4 checks](LAB.md#2026-12-27--ds4-zero-groups)
do not certify GPU behavior under fast math. Audit the scope for reducing
the 268.851 ms of expert matrix work across the twelve archived 55 + 55
windows. Keep dispatch geometry, logical work and observed memory traffic
separate. No candidate search or serving rights follow from arithmetic.

V229 follow-up · The [quantization check](LAB.md#2026-12-27--quantization-and-output-placement)
covers the CPU repair with real ranks and synthetic operands. Keep the
zero-block metadata check distinct from output equality. Examine CUDA
Q8_1 DS4 independently, including all-zero groups before rounding,
warp participation and scatter destinations. No timing transfer,
performance search or deployment follows from this CPU result.

V225 follow-up · The [isolated repair](LAB.md#2026-12-27--repairing-four-row-rounding)
matches both references on all constructed inputs. Before any
service claim, validate the actual quantizer and repacking layout,
expert routing and output placement independently. The older
four-row timings do not apply to the generated code. Keep the
pause on performance ranking, activation and repeated trials.

V221 follow-up · [The CPU precision witness](LAB.md#2026-12-27--a-rounding-counterexample)
rules out unconditional bit equivalence for this four-row code.
A numerical repair would have to match the single-row accumulation
order for the full 256 entries, including the minimum term, over
different channel scales. Keep any check isolated and preserve the
pause on performance selection.

V220 follow-up · [The archived controls](LAB.md#2026-12-27--timing-the-same-operation)
do not identify why CPU charges vary. Retire the imbalance forecast.
Keep the original timings. An independent intervention would need
to separate elapsed time, other work and host effects. Preserve the
pause. Check numerical coverage before considering a new computation
path on real activations.

V216 follow-up · The [held CPU cases](LAB.md#2026-12-27--four-rows-per-expert)
show charged CPU variation as well as elapsed time variation.
Investigate common timing drift using the retained adjacent warmups
and controls. Preserve the frozen scoring rule. No re-ranking,
repeat timing or model inference based on these medians.

V212 follow-up · Obtain a real single-owner launch capture with
independent process and backend identity, thread binding, flush,
dropped-record checks and the complete unmodified comparison. The
offline SDK experiment cannot recover discarded V77 correlations.
Keep the existing pause. No further repeats of the simulated series
as performance evidence.

V208 follow-up · Verify a complete graph-free backend and independent
trace collection with loss accounting before treating any producer
receipt as live. The archive separates selection time from matrix time
but lacks the selected IDs. Compare instrumented and untouched images
to bound observer effects. Keep synthetic sessions out of performance
training, preserve the V115 pause and require budget clearance.

V204 follow-up · Require ordered expert choices, device intervals and
output checks tied to the same call before assigning the early Q4 gap.
The CPU observations rule out treating the V197 inputs as representative
of those projections. Investigate controls that preserve individual
expert loads and client ownership for permutation tests. Preserve
negative results and keep constructed choices outside model execution.

V200 follow-up · Establish which controlled assignments could actually
occur in a live marker. Before interpreting timings, require independently
verified routes, event coverage and controls for drift between sequences.
The [new inputs](LAB.md#2026-12-27--crossed-routing-controls) separate two
logical counters. They cannot establish GPU time or a cache effect.

V196 follow-up · Require independent origin, event-loss accounting
and same-pass clocks before interpreting the new observer. Separate
active tiles, concentration and presentation order using conflicting
predictions. Repeating the three fixed inputs cannot distinguish them.

V192 follow-up · Record active tiles, concentration and timing together
before assigning the [early excess](LAB.md#2026-12-27--early-expert-cost)
to a route. The historical label maps and timed windows are separate.
Use the invariant prefix only in diagnostic replay. Require a genuinely
new signal before retraining this mixture or requesting new experiments.

V188 follow-up · Keep both payload and address checks for future
device diagnostics. [The synthetic writer](LAB.md#2026-12-27--expert-writeback)
can expose misrouting even with perfect coverage. Resolve the real
end-to-end timing attribution and independent launch provenance before
inferring any A6000 performance or proposing another service trial.

V184 follow-up · Verify actual writeback independently of both mapper
arrays and link it to pre-routing row identity. The [paired observer](LAB.md#2026-12-27--paired-expert-maps)
checks intended addresses only. Keep the offline image out of serving.
The original host transport failure remains unresolved.

V180 follow-up · Bind both mapper inputs to submitted rows and check
the down scatter independently. Account for the random-routing override
and cache remapping. The [tagged CPU graph](LAB.md#2026-12-27--following-expert-rows)
exposed downstream faults even when the earlier projections agreed.
Keep the paused performance trials closed.

V176 follow-up · Trace the token permutation from the host submission
through GGML microbatch splitting and the input to each expert mapper.
An unverified permutation can invalidate even a complete expert histogram.
Keep [mixed-tile attribution](LAB.md#2026-12-27--shared-expert-tiles)
conditional. Do not retry the paused trials.

V172 follow-up · The [reuse experiment](LAB.md#2026-12-27--expert-reuse-distance)
showed why a favorable synthetic direction cannot be credited twice.
Before considering GPU transfer, check the actual archived CUDA path
for expert routing, address reuse and available evidence per launch.
Keep the timing pause. No further CPU grouping reruns.

V168 follow-up · The [placement experiment](LAB.md#2026-12-27--worker-placement)
found no transferable rule from guest cache groups. Keep the timing
pause. Use an independent fixed-work arithmetic and streaming control
to distinguish variation in instruction execution from data supply
before considering further changes. Do not select favorable reruns.

V164 follow-up · The [GGML ablation](LAB.md#2026-12-27--inside-the-ggml-worker-pair)
shortened worker 1's barrier in six comparisons. Preparation lost
one of them. Separate evaluation CPU cost from time without CPU
charge on fixed inputs. Preserve the excluded panel, the V115 pause
and all unchanged qualification rules.

V160 follow-up · The [worker calibration](LAB.md#2026-12-27--worker-time-and-tile-work)
separates wall overlap from CPU consumption. Check exact GGML observer
placement, stale or crossed worker receipts, and observer overhead on
model-free controls. No model retry or ranking change. The archived
55+55 GPU routes are still unknown.

V156 follow-up · The [launch API check](LAB.md#2026-12-27--profiler-loss-and-launch-identity)
detects positional drift even when six totals agree. Common loss
and physical GPU waiting remain unresolved. Check what the original
clock enclosures can prove about leading, interior and trailing
gaps before any new timing. Preserve V115 and the strict Watcher.

V152 follow-up · The [dense reduction check](LAB.md#2026-12-27--dense-stream-k-reductions)
found no whole empty fixup under the stock geometry. Preserve the
ambiguous classes. Before any new device timings, check for missing
activity records independently of the shape census. Keep the V115 veto.

V148 follow-up · The [metadata intervention](LAB.md#2026-12-27--hybrid-cache-restoration)
restored deterministic cells after two interruption modes. Measure
matrix work independently of cache history. Keep device placement,
loss counters, inference correctness and fresh G1 qualification open.
Keep V115 paused and preserve the original library.

V145–V148 · Inspect the stock hybrid cache after each applied segment.
Compare submitted sequences with both K/V inputs, positions and recurrent
copy sources. Test prefix removal and discarded preparation independently.
Preserve the pause, Watcher and planner.

V144 follow-up · The [ID fault](LAB.md#2026-12-27--sequence-identity-through-the-last-token)
now fails in the unprofiled synthetic control. Independently check the
cache mapping actually applied after planning and bound profiler loss
at the source. Keep all controls and the existing pause.

V141–144 · Close the gap between estimated group widths and actual sequence
identities at the host boundary. Test the scheduler and allocator separately
from inference, link every call to the existing six-pass capture and retain
the prior pause. Physical cache placement and profiler losses remain open.

V140 follow-up · The [archive reconstruction](LAB.md#2026-12-27--decode-groups-and-empty-slots)
matched both seeds. Capture physical sequence IDs independently before
attributing device time to split execution. Check profiler loss at source.
Keep the existing pause. No change to serving or release criteria.

V137–V140 · Test whether gaps between surviving sequence IDs predict
the variable decode kernel traces at the same width. Audit the stock
batch allocator in isolation. Use independent request histories and
full kernel sequences. Count overlapping time once and reject ambiguous
coverage. Keep the existing pause, controls, Watcher and service unchanged.

V136 follow-up · The [common-omission test](LAB.md#2026-12-27--missing-launches-in-the-55-token-pair)
caught the missing launch pair in every synthetic arm. Check independent
profiler loss accounting and decode completeness before any interpretation
of new timings. Keep the existing pause. No speed or service claim.

V133–V136 · Verify the loaded AM1 and registry call targets without
starting a registry or model. Check all graph-free launch pairs before
projection, cross-check marker clocks and compare prompt coverage with
the complete archived V77 order. Refuse ambiguous traces. Keep the
pause, frozen predictions, independent Watcher and service unchanged.

V132 follow-up · The [offline link and loader checks](LAB.md#2026-12-27--checking-the-observer-itself)
passed. The next open question is whether the diagnostic observes
the actual graph-free device path without changing its cost or dropping
events. The simulated copy delay supplies no GPU timing evidence.
Keep the existing pause until independently authorized and funded.

V129–V132 · Check whether the V125 capture code can be linked into
one coherent graph-free CUDA library. Audit routing stride and separate
the observer's own cost in controlled diagnostic replays. Preserve the
pause and keep production, qualification and model training unchanged.

V128 follow-up · Offline compilation and simulation passed. The
[matching study](LAB.md#2026-12-27--matching-expert-choices-to-matrix-calls)
still needs verified backend linkage, a control for observer overhead
and approval for new device data. Do not reuse the 240 decode events
as prompt measurements or infer routes from matching row counts.

V125–V128 · Under the existing pause, prepare a joint diagnostic of
routing and event timing on an isolated backend. Require a complete
same-stream capture, verified token references and independently checked
maps. Reject legacy joins and partial captures. Keep service dispatch,
the Watcher and the reference sources unchanged.

V124 closed the [input coverage review](LAB.md#2026-12-27--expert-routing-and-synthetic-control-times).
Preserve the pause. A future study needs actual expert maps paired
with kernel timings, held-out shapes and counterbalanced pattern order.
The new broadcast fixtures currently verify indexing only.

V121–V123 · Offline diagnostic only. Test whether the isolated J8
fixtures cover observed CPU routing histograms and whether active tiles
explain relative control cost across prior panels. Require frozen
out-of-sample scoring, preserve the veto and stop on unsupported inputs.
No new model or GPU execution and no change of the active generation.

V117–V120 closed on archived observations. The [cost forecast](LAB.md#2026-12-27--archived-cpu-and-gpu-costs)
failed on every 110-row marker. Keep it disabled. Preserve separate
MMQ, reduction and conversion clocks. No new candidate while paused.

V117 and V118 · Two read-only diagnostics under the V115 pause.
Bound per-worker CPU accounting on the existing V113 trace and compare
the priority of dense Q8_0 and Q5_K operations on the separate V77
CUPTI archive. Check all eligible markers and both seeds, including
uncovered time and concurrent activity. Existing observations only,
no new model run, no release, zero paid hours. External ledger outstanding.

V115 and V116 closed locally. The prefix check halted this search.
The [factorial comparison](LAB.md#2026-12-27--two-optimizations-on-the-same-pair)
and held-out replay both veto promotion. The archived
V113 intervals identify dense Q8_0 and Q5_K as large contributors.
Resolve timing variability before any further intervention. Preserve the controls and individual clocks.

V115 · Pre-registered local factorial study. The grouped Q4_K and
two-row Q6_K changes have never been combined on this path. Use the
unmodified algorithms, each change separately and both together, with
two local CPU workers on six fresh cold pairs including 55, 47 and 64.
Require both local orders against dedicated controls for each change.
Check the full prefix before the first intervention and the later prefix
for the head alone. Test whether both changes reduce time to first token
and completion, with no individual regression. Estimate below 0.15 local
compute hour. Zero paid hours. No activation. External ledger outstanding.

V113 and V114 closed locally. Dense Q8_0 accounted for the largest
remaining median share. The new compact layout failed two controls
and improved relative margins in only 2/10 comparisons. Retire this
layout. The next open question is whether sharing expert weights and
the two-row output projection help together. Compare both components
and their combination on fresh pairs against unchanged arithmetic.
Keep all first-token and finish clocks. No adoption or GPU authorization.

V114 · Pre-registered CPU ablation derived from V113. Five fresh pairs
of lengths 55, 48, 61, 39 and 64. Isolate the last 2048 × 8192 Q8_0
operation in the prefill. Keep the grouped expert path fixed. Compare
V106 and a new compact activation panel to native arithmetic in both
orders with both controls. Include preparation. Expect the compact
layout to improve the relative margin in every comparison. Require
all outputs identical and all margins positive for further research.
No deployment or GPU use. Expected local compute under 0.1 hour.
The external research ledger remains outstanding.

V113 · Pre-registered local diagnosis. One CPU panel of fresh pairs at
55, 47, 59, 64 and 43 tokens, cold KV, two generated tokens per client,
four blocks. Check original outputs and bounds. Measure observer cost
on original arithmetic, then compare grouped Q4_K against both controls
in A B AA and B A AA order. Keep all first and finish clocks. Expect
the output projection to dominate after the sixth full expert operation.
Use the largest median remaining family share for the next diagnosis.
No approval possible. Less than 0.1 local compute hour expected, zero
paid hours. The external research ledger remains outstanding.

[V110–V112](LAB.md#2026-12-27--sharing-expert-weights)
isolated the expert matrix. Keep the veto on the 47 and 64 token pairs.
Use fresh operands to separate CPU service time and descheduling after
the sixth full projection. Check which intervals grow before assigning a
cause. Verify both CUDA variants on a device before any performance claim.

[V107–V109](LAB.md#2026-12-27--output-projection-by-width)
closed the isolated width comparison and the direct versus earlier
intervention. Check unchanged
pre-intervention clocks by order before attributing changes to the
treatment. Do not equate the CPU and GPU tensor identities. Preserve the original serving path, and remeasure
the relevant share at full depth before transferring any CPU finding.
The existing independent qualification and rollback requirements apply.

[V105 and V106](LAB.md#2026-12-26--inside-the-delayed-pair)
closed the request for a paired prefill profile. Retire both Q8_0
implementations. Isolate Q6_K across output widths on new operands
and check how much of the cost remains at full depth. Track Q8_0
separately for initial and late prompt latency. The four-block CPU
profile does not justify a GPU trial.

[V104](LAB.md#2026-12-26--who-waits-after-a-delayed-admission)
found a repeatable transfer of wait time from the 26-token follower to
both 55-token followers on a CPU excerpt. Keep the paired prefill first.
Profile its internal work on fresh inputs before proposing one isolated
implementation change. No further order-only trial on this evidence.

[V103](LAB.md#2026-12-26--load-switching-and-measurement-order)
found no recurring, separated one-factor crossover. Keep the current
fallback. Separate order effects from candidate effects at 10+6 with
fresh controls and release-relative request clocks before attributing
any loss to a scheduler or kernel.

[V102](LAB.md#2026-12-26--testing-the-decision-objective) checked the
two objectives. The new decisions match one fixed layer. Require a
fresh test with a real change of preferred action before attributing
any benefit to adaptation. The isolated Q5_K host oracle is ready for
a future guarded device check. Actual device execution is pending.

[V101](LAB.md#2026-12-26--direct-tiles-in-a-q5_k-projection) found
lower mean error and worse layer selection. Test a training objective
based on decision loss on fresh data before changing any prior. Keep
the Q5_K host ablation isolated until actual live device arguments,
memory bounds, outputs, graph replay and timing are verified. Preserve
the original fallback on 52+29.

[V100](LAB.md#2026-12-26--testing-the-work-inside-a-prompt) rejected
both inner widths. Do not retry the same split. Profile other operators
on the longer prompts and isolate later calls at 26 tokens before
assigning a cause. For joint 55+26 record actual row counts and both
slots, including the 52+29 split. Keep identical query budgets and
report compute charged to each policy.

[V99](LAB.md#2026-12-26--when-the-second-command-is-ready) separated
the real input receiver from the first slot claim. Both retries
paired the late jobs but delayed the leader. Do not retry the same
two rules. For 55+26 the short job already had a slot. Target the
work it must wait through and compare against prior prefill attempts
before scheduling any new study. Preserve individual clocks and both
controls.

[V98](LAB.md#2026-12-26--sharing-work-before-the-first-token) found no
reliable improvement from sharing cold prefixes in paired 55/26 CPU
prefills. The two-client 35B veto occurred without a paired call. Trace
the earliest point at which the second 149-token request could have
been admitted. Separate arrival delay from native prefill and preserve
the latency cost of any wait. Do not retry the same sharing policy.

[V97](LAB.md#2026-12-26--what-can-a-faster-reader-change) retired the
CPU logit reader experiment. Avoid duplicating a fixed reader under a
learned name. Separate prefill from the native decode interval on fresh
jobs and test a change that can actually precede the first output.
Keep device argmax and CPU results separate.

[V96](LAB.md#2026-12-26--which-candidate-deserves-another-measurement)
keeps the CPU ranking offline. Preserve first-order promotion as the
strong baseline. Measure a new intervention in the first 16 at the
actual execution boundary. Hold the final pair and copy controls
fixed. Do not rank new candidates on the same archived menus again.

[V95](LAB.md#2026-12-26--did-the-intervention-precede-the-gain)
found a training improvement that arose before the change. Require a
fresh treatment boundary and unchanged prefix controls on new inputs
before assigning credit. Keep time-to-first and terminal vetoes intact.
Do not recycle the four panels to claim a better learned search.

[V94](LAB.md#2026-12-26--can-one-clock-predict-the-end-of-a-mixed-wave)
retired the shared first-pick rule. Separate fresh prompt work from later
native decoding before choosing a new intervention. Require untreated
controls, new held inputs and the original copy and mixed Watcher gates.
Never charge observed timing differences to instrumentation by default.

[V93](LAB.md#2026-12-26--which-mixed-intervals-must-move-together)
points to the first wave as a whole. Capture both the final prompt return
and the individual visible outputs before attributing a speedup. Preserve
two-client, four-client and aggregate copy controls. No kernel nomination
or fresh G2 may follow from interval arithmetic alone.

[V92](LAB.md#2026-12-26--which-decisions-did-dream-get-wrong)
retires the corrected ranking. Screen new fixed search orders on training
prices before spending a holdout. Require distinct affordable choices
under both caps. Preserve the two-request decode and mixed HTTP clocks
separately. No single-metric explanation fits eleven of twelve vetoes.

[V91](LAB.md#2026-12-26--which-path-did-each-block-take)
compiled four diagnostic workers and rejected a learned check
selection rule. For a future funded experiment bind complete
per-block traces to the four images and separate nonces on the
same device. Require the exact 8/9 boundary in every qualifying
layer. Cross-check the raw device outputs across variants.
Time only the original uninstrumented workers after correctness
passes. A tracer receipt alone cannot establish the path taken
by a different binary or authorize a service change.

[V90](LAB.md#2026-12-26--which-projection-tiles-can-use-eight-columns)
compiled the 298-row width and load ablations. The CPU opportunity
predictor failed on repetitive inputs and matched cold UCB1 decisions.
Keep it retired. For the next funded device check require full native
expert IDs and the same output mapping on every layer. Compare
stock, fixed J16 and all four variants in isolation. Keep mixed
55 and 26 as negative controls. Check actual dispatch, finite outputs,
scatter, graph replay, tail latency and throughput before considering
a service trial. Require a newly qualified G1 and both independent
G1 controls. The 35B Watcher rules remain unchanged.

[V89](LAB.md#2026-12-26--where-does-splitting-a-prompt-change-the-result)
isolated the first numerical change in a CPU down projection. No
tested layer mask restores the unmodified 55-token path after a
cut. Keep 55 and 26 intact as in the two A6000 tails. Keep the two
149-token copy requests together where the archive did. Prioritize
the routed Q4_K projection in these actual shapes. Require exact
expert assignments, per-call dispatch, native controls and fresh
device evidence. Do not reuse the CPU threshold or the layer and
position rule to schedule requests on CUDA. Keep the rejected
plain-storage timings excluded. Require native Q4 dispatch and exact
intermediate controls in any fresh private measurement. The CUDA path
still needs its own rank, dispatch, correctness and timing evidence.
Preserve the disjoint case and both local controls.

[Dream's device-held-out replay](LAB.md#2026-12-26--dream-prediction-and-selection-on-archived-35b-runs)
improved predictions and tied grid search on selection. Preserve the frozen split.
A further claim needs unused devices, a fresh time and cost ledger and paired HTTP
evidence. Test the two-client fallback alone against unchanged dispatch while
holding mixed arrivals fixed. Check tail latency at four clients and in both mixed
orders. Report a loss even when the average improves.

[V67](LAB.md#2026-12-26--g1-veto-at-two-clients) stopped at fresh G1.
[V68](LAB.md#2026-12-26--testing-the-first-empty-worker-take) rejected
a two-millisecond retry on the small CPU fixture. For the next experiment
preserve the immediate first take. Investigate work already pending
before the worker starts the long prefill. Measure first and second
request waits separately and include genuine singletons. Keep the 55/26
case separate. A new performance study needs an independent time and
cost envelope, both controls and fresh card qualification.

The [live worker and receiver](GENERATIONS.md#live-kernel-admission-and-mixed-load-feedback)
now check the two panel receipts, the generated header, the cold 52/29
split and the separate screen digest. Exercise the full handoff on one
newly verified GPU with its own panels and external supervisor anchors.
Check the independent stop, cost and transfer limits before provisioning.
Keep both controls free of candidate exports.
Measure the first 16 mixed requests, the last two requests separately
and the entire workload against freshly qualified G1. Require both
orders and all accuracy, latency and throughput rules before promotion.

The [V44 bounded Y copy](LAB.md#2026-12-23--j8-bounded-y-copies-after-the-v42-veto)
passed the local compile and host checks. The [V45 protocol](LAB.md#2026-12-23--native-j8-experiment-and-fixed-j8-variability)
binds both workers and the eleven inputs separately. The [local review
journal](LAB.md#2026-12-23--restarting-an-isolated-j8-review) handles
capture and restart. The [supervised handoff](LAB.md#2026-12-23--supervising-the-bounded-j8-transfer)
now checks the separate archive and the external checkpoints on CPU.
The [bounded service unit](LAB.md#2026-12-23--reversible-bounded-j8-service-unit)
now links locally with both submission counters. The unchanged
prefix-v1 watcher rejects this new build identity. Keep it out of
prefix-v1. Require a fully verified, eligible service path and validate
the supervisor against independent shutdown and cost controls before
any live study. Compare
order effects and tail timings across the full grid, including the
single live column at the end of the last 29-row case. Preserve all
median gates, both controls and the independent service watcher.

The [mixed-wave replay](LAB.md#2026-12-23--learning-from-both-mixed-waves)
points to the first 16 requests in nine of eleven mixed throughput losses.
The [new execution counter](LAB.md#2026-12-23--scalar-mmvq-execution-by-mixed-wave)
now separates these requests from the final pair. Check the actual GPU
deltas for both HTTP orders including graph replay and instrumented cost.
A 16-column launch alone cannot exercise the two-to-eight-column specialization.
The [private worker preflight](LAB.md#2026-12-23--private-mixed-worker-preflight-and-native-checks)
now reproduces the J8 veto from the packaged code and rejects foreign
imports. Keep the older operator locked to its original files. Verify a
separate controller for the new manifest, including both native replays,
ten probes, the full audit, transfer times and independent shutdown.
Keep the 55/26 maximum TTFT gate. No lease until the full cost is covered.
The [external receiver](LAB.md#2026-12-23--independent-replay-of-mixed-study-transfers)
now checks the release, individual transfers and continuity of earlier
evidence offline. Bind its input hashes and device to an independently
recorded fresh session. Check the image's Python version before a paid
trial. Replay cannot establish liveness or replace the shutdown controls.
Use the [mixed probe checks](LAB.md#2026-12-23--checking-mixed-probe-images)
and the matching V53 worker pins. Include all successful probes in the
time budget even though an invalid mandatory result now stops early.
The [V54 mixed worker](LAB.md#2026-12-23--loading-the-mixed-worker)
pins the GGUF for the vocabulary and model and reads it independently
while loading. Check Linux descriptor access and local storage on the
target machine. Keep the full startup allowance and both file checks.
The [cold slot study](LAB.md#2026-12-23--cold-slot-placement-for-a-full-first-wave)
verified fewer native decode groups on CPU without a consistent speedup.
Keep it offline. The [queue replay](LAB.md#2026-12-23--dream-replay-of-rejected-cpu-queue-experiments)
isolated a lost pair at 1+15 and rejected delayed continuation.
Immediate continuation reduced summed CPU native time in 23 of 24
isolated comparisons but delayed the shorter output in every case.
Before testing another full variant, show how it avoids this delay
without dropping any rows or changing live KV ownership. The dated
CPU diagnostics cannot approve a GPU change.

For Qwen3-32B, prioritize 8- and 32-request bursts. Profile IronMule's own time
spent on admission, prompt processing and decode during a short–long–short traffic
transition. Test the candidate with the largest measured local cost against the
current configuration on new requests. The lab can then repeat the external
deployment comparison on the same workload. The L40S native AWQ reference delivered
225.1 output tok/s at 32 clients, while IronMule delivered 165.0.
[Measured workloads and first-token latency](LAB.md#2026-11-18-qwen3-32b-gguf-and-native-awq-on-one-l40s)

The L40S prefill retest captured the 96 standalone calls previously missing from
the cost model. In two paired replays the controller retained width 8 and throughput
held near 33.75 output tok/s on the short-output workload. The cost of waiting for
admission under the original HTTP burst remains open.
[L40S controller decisions and measurement scope](LAB.md#2026-11-18-qwen3-32b-prefill-observations-and-controller-decisions-on-an-l40s)

## Next hardware check for the December controller and W4 changes

The [December A100 run](LAB.md#2026-12-11-a100-ironmule-only) covered the combined W4, packed prefill,
group speculation and tokenization changes. Use its per-load rates and visible pauses for follow-up work.
It kept admission learning off and used one W4 table, leaving the independent controller and cold-cache
comparisons below open.

The [December 12 follow-up](LAB.md#2026-12-12-a100-signed-rotation-and-group-drafts)
measured new 24- and 32-row kernels, INT8 prompt processing, spare-row draft
verification and recovery after 64 clients. Keep the 2,048-token `rotate` run
as a reference for smooth output at 32 clients. The `bounded` and `short`
trials lost an arithmetic answer despite passing the startup checks. The
1,280-token `balanced` trial passed the archive questions and 180 extra
checks. Its p95 pause after the first token was 1.78 s at 32 clients.
The [swift trial](LAB.md#2026-12-12-a100-shared-ffn-inputs) cleared the
10% median target against the fastest archive at both eight and 32 clients.
Check how well the gain holds on unseen traffic and across fresh starts.
The operator chose the prefill experiments. Learning to choose between them
on fresh traffic is still open.

Start with the recorded A100 8- and 32-client gaps and profile prompt rendering, packed prefill and decode separately. Compare the old and new W4 tuning on the same GGUF, GPU and driver from cold caches, recording transfer volume, peak memory, calibration time, correctness and per-width kernel choices. Exercise widths 17 through 24 and configured CUDA graphs. Reject any incorrect dispatch or fallback presented as a speedup.

Compare W4R activation preparation with and without sums on the variants that consume only half values. Check reuse when the next operation needs sums. For AM1 v2, alternate full logits, compact results and compact results with `IRONMULE_EARLY_PREFILL=1`. Record fallback rows and output equivalence. Measure the first-to-second visible event gap, inter-token tails, TPOT and total time alongside TTFT. A faster first token alone can hide a longer stall. Check that the selected admission cuts change real work under slot limits, shared prefixes and warm KV reuse.

Run short chats, document bursts and short chats again. Use separate state directories for the reference, a strong fixed budget chosen on training traffic and the online controller. Record trial cost, actual budget applications and withdrawals. Freeze the selected rules for a fresh HTTP comparison. Reuse archived vLLM references during development. For a close or changed deployment, [compare on the same host](COMPARE.md) with 1, 8 and 32 clients, at least three alternating rounds, identical prompts, verified device placement and fixed output lengths. Report every load independently. A throughput gain with slower first tokens or lost answers misses the target. These changes still need measurement on a GPU.

## The main goal (maintainer decision, 2026-10-30)

The owner made one entry the project's main goal: a working IronMule agent. It decides on its own how the
model's requests run on the hardware, reaches a measured gain there, keeps learning by reinforcement learning
while it serves, and decides as fast as a small decision model. Every rule below still applies to it: it
keeps answer quality (since 2026-11-10 the same answer quality, not identical tokens; see below), a gain counts only
when it is measured, and it serves nothing it has not proven on the machine it runs on.

**What "gain" means (owner, 2026-11-03).** Tokens per second come first. Waiting time counts too, but less, and
the time to the first token must not get worse. AG1 and AG2 so far judge a schedule by each request's time in
the system plus its time to the first token. Ordering lowers that, but at a fixed capacity it moves no tokens per
second: the same work runs on the same engine. Tokens per second move only through what the engine can run at
once (width, true batching) and how fast its kernels are (AG3).

**The agent sets up what was found by hand (owner, 2026-11-03).** "Things we already found out, the AI should
learn and set on its own." The settings found by hand runs so far are the numeric plan (`native` about 6x on 4-bit
checkpoints of an emulating GPU), the stacked engine (H10: 48 % cheaper), the width (w8 on the dense plan, w2 on
the tuned engine), the order and the class-A knobs. The owner was asked whether the agent may also choose plans
that change answers slightly. The answer was **yes, always**: under `--agent on`, a plan that passes the agent's
own on-machine gate may serve without a further switch. The gate is the numeric plans' perplexity gate against
the reference path (bound 1.005), the plan's load probe, and a speed check. This replaces "it changes no answer"
for plan choice inside agent mode (AG4). It is never silent: the chosen plan, its gate and its reason are in
`/health` and the agent's status. The agent stays opt-in. Without `--agent on`, the caller's plan is kept as
before.

**The CPU is enough to build the agent (owner, 2026-11-10).** "The CPU is fully sufficient for this project to make
an AI that optimises itself; so we can keep training without limit." What that means under the rules above: the
agent's training (its simulator, planner, dreaming and replay) needs no accelerator, and a Kaggle CPU session or
this container spends no GPU quota, so training and proving the agent may run entirely on CPUs. A serving gain
still counts only on the machine it was measured on: a CPU result holds for that CPU and model, and says nothing
about a T4 or a Mac. CPU6 makes the CPU fast enough for that.

**Every number of devices (owner, 2026-11-10).** "Mind multi-GPU, the same as a single GPU: whether three, four or
a hundred GPUs are there, everything is to be covered." Whatever the agent can do on one device it must do on N
devices, and the product must neither refuse nor silently drop a setting because a machine has more than one.
MG1 lists where that does not hold today.

**Answer quality, not identical tokens (owner, 2026-11-10).** "We change the token-identical rule. What matters is that
the answer is correct, factually correct; it need not be identical. If the answer is still right, that is fully
enough. Change that for this project: we go for full performance optimisation with the same answer quality." What
that means from now on, for the whole project and not only for `--agent on`:
- A path, plan, kernel, batching or speculation may change tokens. Bit-identity is no longer a requirement and no
  longer a reason to reject a lever.
- It serves only after its answer quality was shown to be the same on the machine: the perplexity gate against the
  reference (bound 1.005, as NUM1 and AG4), and, once built, a correctness check on questions with checkable answers
  (QG1, below). It is never silent: `/health` names the path and its gate.
- A gain still counts only when measured as before; a quality loss beyond the gate disqualifies it, as a correctness
  failure did before.
- Tier 0 entries rejected only because tokens changed may be reopened under this rule with a quality gate (for
  example HW3's prompt-lookup speculation on CUDA and TB1's true tensor batching on the T4), under a new protocol.

**The quality bar is llama.cpp's, speed is what counts, the model stays as it is (owner, 2026-11-10, later the same
day).** "Continue with IronMule so that the hardware is used better without changing the model; only speed counts,
and for quality take the same quality as llama or somewhat better." Read as: (1) the main line is hardware
optimisation of a given model, no retraining and no changed weights; (2) the measure is speed; (3) a path's answer
quality must be at least llama.cpp's on the same model: on the perplexity gate's text its perplexity must not be
higher than that of llama.cpp's default setting on the same GGUF (ratio at most 1.000, both numbers deterministic).
This replaces the float32-on-MLX reference for the ggml engine; a GGUF llama.cpp itself serves is by definition at
llama.cpp's quality. The owner was told this reading and may correct it.

**llama.cpp's own options count as llama.cpp's quality; the three ways are taken (owner, 2026-11-11).** After GG2-H
the owner was offered three ways past parity: (1) let flash attention serve, an option of llama.cpp itself (`-fa`),
0.17 % worse in perplexity than its default on SmolLM2's GGUF, with `llama-server` given the same option for a fair
comparison; (2) a larger model on this CPU; (3) LC2 on a Kaggle T4, about 2 GPU hours. The owner's answer: "Setzt das
um" (implement it), read as all three and as the approval of LC2's GPU hours. Read for (1): a setting of the ggml
engine that is one of llama.cpp's own options (flash attention, one unified KV cache, an f32 KV cache) is at
llama.cpp's quality when its perplexity on the gate's chunks is within NUM1's bound of llama.cpp's default on the same
GGUF (the ratio's 95 % upper end at most 1.005); a comparison then gives `llama-server` the same options. GG3 and LC2
below carry it out. The owner was told this reading and may correct it.

**IronMule on the CPU, the model perfect on the GPU (owner, 2026-11-16).** First: "The LLM IronMule optimises is to
be optimised for the GPU, but also the CPU; we don't throw that away." Then, correcting the first reading: "No,
IronMule is to run on the CPU, and what is optimised is to be perfect for the GPU." Read as: (1) IronMule's decisions,
the agent and the Pilot, run on the CPU, and stay fast enough there to decide every step in milliseconds; (2) the
served LLM is what they optimise, and its main target is the GPU: the Pilot is to steer it there to the best speed the
card allows (PI3); (3) the CPU serving path, the ggml engine with the Pilot as it decides there today, stays with its
tests and numbers; (4) a gain counts only on the hardware it was measured on. The owner was told this reading and may
correct it.

## Open: the GGUF engine and the Pilot

### QG1 — A correctness check for answer quality

**Why.** The perplexity gate measures how likely the model finds a fixed text; the owner's criterion is that answers
stay factually correct. QG1 adds that check: a fixed set of questions with checkable answers (arithmetic, facts,
extraction from a given context), each answered greedily by the reference path and by the candidate; the candidate
passes when its share of correct answers is not lower than the reference's by more than the reference's own A/A
noise. It joins the perplexity gate for every path that changes tokens; its protocol is fixed before it serves a
decision.

The GGUF gate now compares 18 greedy short answers (six each for arithmetic, extraction and general knowledge),
with a repeat of the reference and a 32-token limit. QG1 v3 scores the entire final answer. It accepts an
exact value or a verified restatement, such as a complete equation with the requested operands and result,
a value assigned to the requested slot, or one of the listed affirmative factual statements. Each category
must score at least as well as the lower of
the two informative reference scores. An arm with failed generations cannot qualify. Changed GGUF settings must
pass both this check and the existing perplexity bound; the stock default remains available. QG1 covers the regular
settings and the separate shared-pool and stream checks. The T4 KG5 shape check (`1024,32,8`) uses 32 scored
requests with 960–970 prompt tokens per stream on both arms, and the flash candidate must register an actual
kernel launch during the answer check. Its small set checks for regressions in these tasks;
it does not establish general factual accuracy. The MLX numeric-plan and stacked scheduling protocols keep their
existing criteria. See `ironmule/factual_gate.py` for the prompts, grading and seeded holdouts.

### PI3 — The Pilot decides on GPUs too (owner goal 2026-11-16; accepted by the owner 2026-11-17)

**Why.** The owner's goal above: the Pilot keeps running on the CPU, and the model it steers is to run perfectly on
the GPU. Today the Pilot's thread head means nothing when the layers run on a GPU, and the
other heads (running cap, prompt budget, draft) were trained only on CPU step costs. On a T4 the engine's costs have a
different shape: small batches are dear (PAD1), a full prompt costs little next to decoding, and the draft model and
generated kernels change the price of a step (MG2, KG2).

**Mechanism.** Measure a GPU machine's step costs at startup as on the CPU (one row, each further row, prompt and
attended tokens, per GPU), give the dream world a GPU cost model built from those measurements, and add the heads a
GPU needs: the running cap and prompt budget per GPU, padding to a dear-batch boundary (PAD1), draft on or off, and
which GPU a new request joins when there are several (MG1). Train from scratch as PI1/PI2, then measure on a Kaggle
T4 x2 against the engine's defaults, `llama-server` and vLLM (MG2's harness), with the facts checked against the
reference engine.

**Kill.** If on the T4 the Pilot's decisions are not faster than the engine's defaults in tokens per second, with the
first token no later, at 1, 8 and 32 requests, the GPU heads stay off and the defaults serve there.

**Cost.** GPU training and the T4 measurement spend Kaggle GPU quota and need the owner's approval before each push.

**Result (2026-11-16, LAB.md, PI3 probe and PI3).** Approved by the owner: about 3.5 GPU hours in three steps; used
1.9 (probe 47 min, training 41 min, check 27 min). On a T4 the host threads and CPU load do not matter and the cap
must stay at its maximum; the prompt budget is the decision that pays. GPU weights (`pilot_weights_gpu.npz`, world v7,
from scratch) serve an engine on a GPU. Against the kill rule above: tokens per second equal at 1, 8 and 32 requests
(36.0 / 206.5 / 486.7 against 36.2 / 205.9 / 490.0), not faster, with the first token no later (0.048 / 0.145 / 0.43
against 0.048 / 0.169 / 0.62 s); with documents among arriving chats 80.3 against 75.4 tokens per second and the first
token 5.22 against 11.76 s. Read post hoc: the rule asked for more tokens per second, the gain is in the first token
at the same tokens per second, so the weights ship as a first-token gain and the rule's tokens-per-second part stays
open. Short chats alone: 228.5 against 238.6 tokens per second, first token 0.83 against 0.68 s, inside the T4's own
spread between rounds (207-255 for the same arm). Tried and dropped: padding 17-30 rows to 32
(PAD2, LAB.md: the probe's serving steps of 17-30 rows cost 74-88 ms against 48-61 ms for 32, but a step of 17-32 tokens
measured on its own rises evenly, 29-36 ms, and blocks of 20 / 24 / 28 requests cost 58 / 59 / 65 ms a step, so the gap
came from the steps' contexts, not their width). Also tried: compacting the KV cache and bounding the kept prefix
cache (KVD1, LAB.md): equal steps on a T4, kept off. Tokens per second (DM2, 2026-11-17, LAB.md): with the draft model,
whose stop rule no longer counts reading a new prompt against drafting, one request makes 1.23x (54.1 against 44.1
tok/s, four balanced rounds after a warm-up) and new requests one at a time 1.19x; 8 and 32 requests the same, the
facts the same. So the kill rule's tokens-per-second part holds at 1 request with a draft model attached, not at 8
and 32, where the draft model rests and the step is the kernels' alone.

**Owner decision (2026-11-17).** Asked whether to go on with a kernel project for more tokens per second at 8 and
32 requests (the generated kernels of KG1 extended to steps of 9-32 tokens; vLLM AWQ makes 419 tok/s at 8 requests on
the T4, the engine about 270), the owner chose to accept the state: the Pilot decides on the CPU in 0.11-0.19 ms, on a
GPU it brings the first token sooner (mixed arrivals 5.22 against 11.76 s) and, with a draft model attached, one
request 1.23x. More tokens per second at 8 and 32 requests on a GPU is kernel work, not a Pilot decision; it stays
open as its own entry when the owner reopens it. Open: why serving steps with uneven contexts in the shared pool
cost up to 1.5x a block's step of the same width, and the GPU a new request joins when there are several.

**Reopened by the owner the same day: KG3 (2026-11-17, LAB.md).** The cost was llama.cpp's flash-attention kernel
on the T4 reading every cell of the shared pool for every query token (no skip of masked blocks). One KV stream per
request, with three engine changes so that a step stays one pass over KV streams (a new prompt in its own call, the
same number of drafts per stream, placeholder rows for a free id between running ones) and PAD3 (every stream padded
evenly to the size measured cheaper): 1.28x the pool at 20 requests, 1.78x at 32, 1.59x for 32 short requests, 1.54x
with documents among arriving chats (first token 2.1 against 6.5 s), 1.08x for chats alone, 1.04-1.21x at 8 and
0.98x at 4; 49 of 50 facts either way. On a GPU `ironmule serve` now serves that way where its own gate passes
(`IRONMULE_GGML_STREAMS=0` keeps the pool). Through `ironmule serve` itself on the T4 (after the SEQ1 fix, LAB.md): 32
requests 518 against 422 tok/s (1.23x), 8 requests 238 against 260 (0.92x), one request the same, 49 of 50 facts;
the pool there served 8 sequences because its width measurement fails with llama.cpp's default setting on a GPU.
Still open: that measurement, the streams' 8-request step through the server, vLLM AWQ's kernels, the first token of
a block of requests (0.73 against 0.65 s at 32), and the GPU a new request joins when there are several.

**Owner decision (2026-11-17, after KG3 end to end).** Asked whether to let AG10 switch between the pool and one
stream per request by load (the pool wins at few requests when its cache is small, the streams at many), the owner
chose to leave the state as it is: streams on a GPU from 16 sequences on, the pool below. The points above stay open
until the owner reopens them.

**PB1 (2026-11-17, LAB.md).** Measured after another session suspected the GPU Pilot's prompt budget (128) of
costing 4-5x on bursts of medium prompts: refuted, the low numbers came from short answers. On the T4 with one KV
stream per request the budget cost 2-9 % on blocks of 8-32 medium prompts and gained nothing elsewhere (facts 49 of 50
in every arm), so with one KV stream per request on a GPU the engine no longer holds it (every prompt has its own call
there); the shared pool and the CPU keep it. Confirmed on the T4 after the merge: the Pilot equals the Pilot-off
engine on the blocks (32 medium prompts 102.3 against 102.4 tok/s), 49 of 50 facts.

**KG4 (2026-11-17, owner's choice of the kernel project, LAB.md).** A probe showed where a T4 step of 8-32 requests
goes (Q4_K matmuls at 97 GB/s, 8 rows dearer than 16); a Q4_K kernel on the tensor cores (`mma.sync`, generated and
tuned per GPU by `ironmule/kernel_gen.py`, KG_VERSION 3) now serves 1-32 tokens where the engine measures it faster.
End to end on the T4 against the same engine without it: 8 requests 1.12x, 32 requests 1.07x (280 against 251, 642
against 602 tok/s), 49 of 50 facts either way. A profile showed 3.7 of the isolated 5.4 ms at 32 tokens arriving in the
engine and Q6_K as the next cost; Q6_K on the tensor cores (KG_VERSION 4, its own mask, kept where it measures faster:
up to 8 tokens) brings 8 requests to 1.25x (310 against 249 tok/s), 1 request 1.37x, 32 requests 1.04x, 49 of 50 facts
either way. Open: attention (10-25 ms of a 32-request step) and Q6_K beyond 8 tokens on the same card. A new GPU
training on the KG4-era costs was checked first in the dream world (LAB.md, PI4): the shipped weights are already at
the best of the remaining decisions there, so the owner chose not to spend the quota on it.

### NEXT — What would take the GPU further (priorities measured 2026-11-17)

Measured on a Kaggle T4 with Qwen3-4B Q4_K_M after KG4 (LAB.md, KG4 and PI4); each item needs the owner's approval
before it spends GPU quota.

1. **KG5: attention for one query per KV stream.** The largest single cost left: llama.cpp's flash attention takes
   10.5 ms of a 49 ms step at 32 requests and context 300, about 25 ms at context 1,000, reading the KV cache at about
   134 GB/s of the card's 320. On Turing with f16 KV and grouped heads llama.cpp always picks its tensor-core kernel
   (`fattn.cu`: `mma_faster_for_bs1`); a decode kernel that reads each KV head once for its 4 query heads could near
   halve it. Needs a hook in `ggml-cuda/fattn.cu` (a patch beside kg1) and one rebuild of llama.cpp (about 57 minutes,
   kept as a kernel output as KG2's build is). Kill: no 10 % shorter 32-request step at context 1,000.
   The experimental implementation now builds for SM75. The [bounded KG5 experiment](../lab/kg5/README.md)
   can reuse an eligible KG2 binary via a small probe. An actual T4 result is outstanding.
2. **The library's activation quantization.** `quant_frag` costs 1.5 ms of a 32-request step against llama.cpp's 0.8
   (one warp per 32 values, 216 launches). Wider work per warp, or one quantization shared by the matmuls that read the
   same activations (Q, K, V; gate and up), with a check that the buffer is unchanged. Worth about 0.7-1.5 ms (2-3 %).
3. **Q6_K from 16 tokens on.** llama.cpp's own kernel wins there (5.25 against 6.60 ms at 16 tokens); the output
   matrix alone is 2.8-3.8 ms of it, read at about 100 GB/s. Worth up to about 2 ms at 32 requests.
4. **A tuning memory (idea from arXiv 2611.18856, "Self-Improvement Memory").** The paper keeps, beside each change,
   why it was tried, what it was predicted to fix and what it fixed, and continues better from that record than from the
   result alone (+2.4 points on average over ten paired coding runs; agent harnesses, not serving). For IronMule: the
   kernel library is tuned from nothing for every GPU and model (3-4 minutes on a T4 at the first start); a record of
   which variants won on which GPU and shape, and by how much, could start the tuning from the few likely winners.
   Shortens the first start, not the answers.
5. **The gap to vLLM.** vLLM AWQ on the same T4: 419 / 861 tok/s at 8 / 32 requests against IronMule's 310 / 627 (one
   GPU). Items 1-3 together would close part of it at 32 requests; CUDA graphs (off on Turing in llama.cpp, gr1 can
   force them for one token) are the other known difference.

Not worth the quota now: a new GPU Pilot training (PI4: the shipped weights are already at the best decisions left
on such a GPU).

### GPU kernel experience across startups

The CUDA generator binds its tuning report to the GGUF contents, visible CUDA devices, driver and generator/toolchain.
It retains numerical rejections as well as measured winners. A later startup reuses the library after checking its
digest, or skips a previously rejected search for the same binding. Resource or launch failures remain eligible
for a retry. A new file or device is measured again. Automatic generated-kernel tuning requires a worker with
one visible CUDA device, since the timing loop measures only that device. The end-to-end step comparison still
decides whether a built kernel is faster on the serving machine. Hardware performance of these cache changes has
not been measured.

### Local Pilot thread weights (opt-in, 2026-11-18)

The CPU Pilot has an optional hardware model that learns from scratch on real thread experiments and persists
gains, regressions and token mismatches. It prioritises experiments for one to four concurrent decodes at observed
CPU contention and context lengths. Local thread offsets serve after paired qualification and are withdrawn on a
failed recheck. See the Pilot section in
[AGENT.md](AGENT.md) and the Linux CPU smoke in [LAB.md](LAB.md). Open: exercise changing traffic with a
model-sized working set, record how often a candidate qualifies, and compare end-to-end throughput and first-token
latency with the shipped Pilot across alternating sessions.

### AG10 — The ggml engine's own agent: world model, dreaming, switch and revert (2026-11-13, fast mode; simulated and tested on CPU)

`ironmule/ggml_agent.py`, wired into the ggml bridge and `ironmule serve --gguf` (docs/AGENT.md, AG10). It chooses among
the configurations SEQ1 measured (width x attention setting, all within the gate) by dreaming recorded traffic through
a learned step-cost model, switches in idle time and reverts when the live steps disagree. The
[local HTTP experiment](../lab/ag10/run_pair.py) tested a short–long–short transition on SmolLM2-135M.
At 16 concurrent requests the agent switched from width 8 to 64 after request 65 and reverted after request 129.
During the returning short phase it delivered 45.85 against 84.68 tokens/s for fixed width 8 in one paired run.
See [the lab notes](LAB.md) for the scope and controls. The next question is whether an earlier live regression
check can shorten a bad trial while retaining profitable switches on fresh traffic.

**Workload-conditioned dream windows, CPU protocol, 2026-11-18.** Use SmolLM2-135M Q4_K_M on two CPU threads,
with certified stock arithmetic, widths 4 and 8, and 32 arrivals per decision. Rotate short questions, distinct long
documents and repeated-prefix follow-ups, three blocks of 32 requests per phase. The first rotation is calibration.
Score the next two full rotations on fresh copy targets, making each forecast before its requests run. Compare the
existing recent-history sampler with a sampler using matching past blocks. Both see only IronMule's token counts,
prefix reuse and arrival gaps. Measure the mean absolute log-ratio error of the forecasts for prompt tokens, computed
prompt tokens, generated tokens and arrival spacing. Retain conditioning only if it improves overall forecast error
and never changes the set of quality-qualified configurations. Record held-out first-word scores, actual switches and
world-model updates separately. A forecast result does not establish serving speed. Budget 20 local CPU minutes.

**Learning a GPU width probe from other runs.** Compare one and four sequence slots on
the same GGUF and device at 32 and 256 prompt tokens under one and four simultaneous
requests. Fit the log throughput and first-token latency ratios on repeated calibration
requests and score both on separate copy targets. Preserve every completed comparison,
including token mismatches and incorrect copies. A suggestion can choose an additional
workload to measure during local startup. Retain an extra width for the serving agent
only after on-device measurement and output comparison with its incumbent. If the
predictions fail to improve on an equal-cost baseline on fresh traffic, or the extra
startup work buys no serving improvement, revisit the transfer features before
expanding the search.

### FA1 — IronMule's flash-attention kernel for llama.cpp on AVX-512 (2026-11-13, fast mode; shipped as a patch)

`native/ggml_patches/fa1`, built by `tools/build_ggml.py`. 2.69x a decode step at 16 x 1,024 tokens against
llama.cpp's flash attention, gate ratio 1.00001; end to end 1.19x-1.75x the better stock `llama-server` setting with a
long system prompt (LAB.md, KV1 and FA1). Open: an AMX-BF16 or AVX512-FP16 variant, prefill with blocks of queries,
other families' head layouts on hardware (Gemma 3, Llama 3.2, Mistral checked on this CPU, LAB.md).

### January decisions and remaining device check

[Results and frozen evidence](HYBRID_STUDY.md) for the experiments below.
The host trials stopped on latency or accuracy. The combined expert
consumer passed the offline address checks. Three additional queue
models exposed 176 adverse cases, so keep placement experimental. Require
launch receipts on the actual 149-row path, device numerics and timings
including the producer before comparing whole services. A 298-row
joint call would skip this intervention. Preserve the existing fallback.

### Recurrent prompt lookup (2027-01-01, isolated experiment)

The hybrid engine normally disables speculation because a rejected suffix would
change its recurrent state. The pinned 0.3.38 binding exposes per-sequence
snapshots. Test a bounded rectangle of continuations from each request's own
history, verify every position with the target, then rewind only rejected input
rows. Measure the extra state, time to first token and complete request time
alongside the number of decode calls. Include mismatched predictions, mixed
lengths, late joins, cancellation and reuse of a just-released slot.

Stop on a missing snapshot, bad position, changed token or stop reason. Drop
the candidate if either control reveals a regression. Keep the product default
unchanged. A smaller decode count alone cannot qualify this experiment.

### Cold prefix fan-out (2027-01-01, isolated experiment)

V98 split one pair at a time. Its full copy failed to beat control drift
consistently. Test one source for several adjacent pairs already admitted
in the same step. Keep the original suffix rectangles, reject nonempty
slots and count pending native copies inside the next decode. Contrast
unchanged execution, separately computed prefixes and a single source.
Check the full response including stop, first token, memory and the next
occupant of each slot. Crossing a request wave, a changed greedy answer,
an unverified copy or a regression against either control rules out use.

The predeclared transfer plan is `f4e8caeed6f6ea772ec7dfb7384046b2c0f55f35d7b2ecd03df84ec22387b04d`.
Allow 0.6 CPU wall hours, cap at 55 minutes, zero rented GPU hours. Use
two new workload seeds, a fresh context per arm and 16 cold split slots on
the 0.8B fixture. For ten loads per order run A, B, AA then B, A, AA.
After each whole triplet use five fixed loads for C (cursor alone) and D
(same cuts as B but recompute the prefixes), reversing C and D on the
second seed. Do not select or repeat a favorable comparison. The input
penalties of 12 rows per launch and 3 per copy are hypotheses. Test for
lower work and latency, including the first token. Verify delivery clocks,
all token IDs and stop reasons, grading, native shapes, counters and input
regions. A synthetic match or a lower call count earns no release credit.

The cursor and this transfer study were designed after observing a missed
continuation on the first blind split. The learning analysis of that split
is post hoc. Freeze the resulting 84-axis forecast before running the new
transfer panel. Score every axis against the stronger control, alongside
the zero-change and other registered priors. A single held panel on the
same CPU cannot establish a learning or hardware-transfer advantage.

### Eliminate unreachable recurrent writes (2027-01-01, isolated experiment)

In the pinned hybrid implementation, a one-token update or a microbatch
longer than the rewind window plus one leaves zero legal partial rewinds.
Generate independent changes to the convolution and gated delta net writers.
Keep the final state and every reachable checkpoint. Stop before timing on
any changed full logit vector, incorrect post-rewind continuation, missing
dispatch witness or foreign binary. Count logical state output separately
from allocated memory, physical traffic and wall time.

Predeclare two CPU threads, four cold slots, two fresh seeds, separate
processes and a 1,800 second wall limit. A and AA use the original graph
with two rollback positions, B changes both writers. Run A B AA then B A AA
on 55+55, 55+26, four 55s and the longer copy pair. Follow each triplet
with the two single changes on the short shapes in opposite orders, then
the graph without speculation on all four. Keep all measurements. Compare
quality, IDs, stop reasons, timings and memory with both controls and the
ordinary reference. Any regression blocks adoption. No GPU or service vote.

### Place each expert's tail beside its tiles (2027-01-01, offline CUDA)

The A6000 trace identifies fused Q4_K as a substantial part of prompt work.
Investigate a different producer for its existing grid. At each expert, add
the number of preceding experts to the seam index, including on the last
write. This should bring repeated reads of the same slab of weights closer
together without another launch, counter, sort, extra slot or new reduction.

Use the older 55+55 histograms and first 117 archived 149+149 label maps for
discovery. Retain the subsequent 159 layer histograms and 117 label maps for
evaluation, with the original split. All maps predate this hypothesis. Treat
only null as an empty label. Check both table widths and every eligible row
count with boundary, randomized and concentrated assignments. Prove complete,
exclusive coverage and test the actual generated scalar writes under address
and undefined behavior sanitizers. Reject any changed destination, tile or
ineligible dispatch. Compile both sides for SM86 only in isolation.

Before any GPU consideration, require fewer logical weight misses on each
ordinary discovery set and evaluation set in a sequential least-recently-used
model with 16 and 40 weight slabs. Report reverse and row-first traversal,
concentrated controls and capacity sensitivity even if unfavorable. A slowdown
in any tested traversal requires review. This model cannot establish CTA
issue order, cache residency, actual traffic or latency. Keep the candidate
out of serving until tested on silicon against two independent controls.

The initial placement lost in the interleaved stress test. Follow up only
on the order of inactive descriptors. Synthesize bounded local swaps for
one or two seam writes with an empty final slot. Changing the relative order
of live tiles, or the boundaries within any tile, is forbidden. Freeze from
the discovery maps alone. Minimize the number of worsening interleaved
map/capacity comparisons against stock, then the total excess slab loads,
then all such loads and description size. Archive evaluation is post hoc.
Test a fresh synthetic suite at 2, 26, 55, 81, 110, 149, 211, 256, 257, 298,
367 and 512 rows, with uniform, concentrated and skewed top-eight routes
at four deterministic seeds each. No retries on a loss. A gain in this
proxy cannot authorize a launch. Retain the five capacities and four
traversals including the stress control.

### Fold two narrow expert tiles before loading weights (2027-01-01)

The previous placement still lost under some traversal assumptions. Change
the number of times a weight slab is requested. In a private SM86 build
only, use the existing sixteen-column assignment instead of eight on
eligible fused Q4_K calls with 9 through 256 input rows. At most eight
rows cannot repeat a tile. Select an eight-column computation when no
more than eight columns are live, and a sixteen-column computation
otherwise. Keep both controls with the original eight-column grid.
Include a wide-only ablation to separate the cost of padded arithmetic.
Leave all existing sixteen-column calls alone.

Predeclare logical work counts only. Compare the pinned serial 149, 55
and 26 inputs from V88 with their actual grouped counterparts, using
the first three layers and counting repeated inputs separately from
independent examples. A divided histogram is not a serial observation.
Use V478 and V571 to inspect coverage. Check V661 without fitting to it.
Require unchanged expert, activation and destination for every column,
unchanged padded arithmetic against J8 and no increase in logical weight
reads, a strict reduction on the 149-row serial group and the 55+55
group, and no new allocation of device workspace in total. Report lost
parallelism, the four traversal assumptions and cold-cache sensitivity
even on a loss. Check the original producer and new dispatch under
sanitizers and compile the actual guarded CUDA unit offline. Stop on any
incorrect result. CPU limit 45 minutes, zero device hours. Before
adoption require numerical checks on target, device and whole-model
tests in both orders. An offline count cannot advance a generation.

For a separate post hoc prediction test use the first 18 ordinary V571
calls for training. Predict the change in active blocks for all 20 V661
calls before reading their layer counts for scoring. Preserve splits,
incoming KV lengths and decode tags. Compare the existing per-layer
expert model with uniform routing, nearest same-phase width, no change,
a fixed training median and the previous dispatch. Compare one and four
inspections of the same panel, using the same operation counts and
including a random order, a fixed sweep and a cold search. Report
prediction errors and ties. No throughput label, device budget, serving
decision or new hardware can be inferred from this replay.

The folded grid with the original placement lost 69 of 7,560 cache
scenarios. Cross the grid change with the already frozen placement
rules. Keep J16 and ineligible requests unchanged. Compare the original,
placement alone, folding alone and both changes. Include plain adjacency
and the frozen empty-slot rule, with no new training. Check all 378
archived count maps and new synthetic top-eight maps for lengths
9, 11, 17, 25, 48, 74, 125, 149, 151, 197, 225, 249, 255, 256, 257,
with uniform, concentrated and skewed assignments at seeds 82037,
82051, 82073 and 82099. Reject a layout recommendation on any remaining
modeled regression, address change, unexpected code change, spill or
increase in total workspace. These are post hoc checks. A zero count
cannot establish GPU speed or authorize a service change.

### Preserve the queue of a merged expert (2027-01-01)

The ten residual losses above were all under the even/odd traversal.
Each expert already owns enough J8 slots for one idle slot between
successive J16 tiles. Reuse that space, fuse each pair of occupied
descriptors and assign zero work to its donor. Keep exactly the stock
grid, scatter indices and global scratch sizes. Test the original
four traversal models and five capacities, the 378 historical count
maps and 180 stress maps, plus 120 unseen synthetic maps at lengths
10, 13, 30, 59, 91, 123, 157, 176, 214, 254 and seeds 96821, 96851,
96857, 96893. Compare address sets, arithmetic widths, empty slots,
resource costs and every generated index under sanitizers. Require
an identical consumer binary and no losses on the four models. Probe
3, 4 and 8 different queues separately as a challenge to the two-queue
assumption. Keep unfavorable results. Offline budget 15 CPU minutes,
zero device hours. Stop before any live use. The placement cannot
guarantee physical block order or useful cache residency.

For the unchanged consumer, check all 256 simulated threads, both
activation copies, all 16 K positions, all live widths and empty
tiles. Include the last legal column with no readable input padding.
Compare two scalar integer dot products at fixed synthetic scales for
the selected up and gate rows. Require rejection of a wrong stride,
an inverted width split and a missing mask. Inspect the emitted
instructions for both widths. These checks do not execute device
arithmetic, shared barriers or SwiGLU. Keep the candidate isolated.

### Preserve the original index of every survivor (2027-01-01)

The alternating layout still lost 176 cold LRU cases after changing
the number of queues. Test a new rule derived from two constraints.
An expert that loses a reference retains exactly one per weight slab.
No other reference moves. Keep both seam and tail addresses of the
upstream writer. For a fixed traversal of those addresses the reference
stream can only lose entries. An unchanged expert's reuse distance
cannot increase. A collapsed expert has one compulsory miss, which it
already had on a cold cache. Changing the traversal between arms,
preexisting residency and competition for other resources remain open.

Generate and sanitize the new producer using the unchanged consumer.
Require an identical consumer image. Test all 678 previous maps, plus
120 new synthetic maps at 12, 21, 43, 61, 93, 138, 158, 194, 215 and
248 rows with three distributions and seeds 97151, 97157, 97159 and
97169. Check all seven traversals, five capacities and one shuffled
block order per map. Compare the work given up relative to full folding.
Require strictly fewer logical reads on both primary groups and no
increase in modeled misses in any fixed order. Deliberately change the
order between arms in a separate counterexample. Stop on any wrong
address, missing word, new spill, missing fallback or unverifiable
dispatch. Bound offline work to 20 minutes with zero rented GPU time.
Do not treat a model result as an instruction to deploy.

Check reachability separately. Compile the actual host-side width
selector, SM86 configuration table and subset dispatch guard in a
CPU harness. Use synthetic tensor and device metadata. Check all
1–512 input lengths, selected shape and device faults, grid size,
stride arithmetic and failures after selection. Reject an unexpected
dispatch or a silent return on a corrupt launch argument. No device,
model or HTTP execution is implied. Budget 12 CPU minutes.

The [isolated checks](HYBRID_STUDY.md#keeping-the-original-slots) passed
for this narrow rule. All 31,920 cold, fixed-order comparisons tied or
improved. Changing the traversal produced a counterexample. The host
selector accepted 9 through 256 rows in the fixture, and all six late
faults aborted. Keep the candidate outside serving. Require confirmation
of real dispatch, exact arithmetic and scatter, and a reduction in time
including the producer before proposing a full service comparison.

### Would fewer tiles have been enough on the split 149 pairs?

Post hoc check using the known vetoes. Recompute the first-content and
completion gaps against the two controls independently for every copy
pair in both orders. Treat the whole interval up to the later first
token as available exactly once, with free propagation to both finishes.
Use tile proportionality as a sensitivity assumption. Compare the pooled
count ratio and all four individual three-layer excerpts for both writers.
Keep joint 298-row calls outside the new dispatch. If the required share
exceeds one, look for a second mechanism or a different scaling law.
No new timing or hardware qualification. Limit to five CPU minutes.

The [replay](HYBRID_STUDY.md#would-this-be-enough-for-the-two-client-veto)
left a completion excess in both split waves under either pooled ratio.
One of four individual full-fold scenarios crossed zero on the latest
wave. Retain the uncertainty. Prioritize a matched trace of readiness
and post-first-token work before scaling up a prefill-only experiment.

### MG2 — The ggml engine on GPUs, one or many (2026-11-13; first numbers 2026-11-14)

GPU offload, split modes and one engine per GPU (`--gpus all --gguf`). `lab/mg2/kaggle_gpu.py` measures it on a Kaggle
T4 x2 against `llama-server` (one GPU, split, one server per GPU) and vLLM on Qwen3-4B, Gemma 3 4B, Mistral 7B
and Llama 3.1 8B. v4 (docs/LAB.md, 2026-11-14 MG2 v4), Qwen3-4B at 32 requests: one per GPU IronMule 1037-1059 tok/s
against 797 for llama-server (ahead on Mistral 7B and Llama 3.1 8B too); on one GPU IronMule 748, llama-server 520,
vLLM with AWQ 4-bit 893. At 8 requests on one GPU IronMule 150, llama-server 153, vLLM AWQ 431: vLLM is ahead on one
GPU, and CUDA's small-batch kernels make 5-8 rows dear (PAD1, measured in v5). Gemma 3's answers failed through the
harness (no BOS, fixed in v5); one-request numbers were inflated by SP4 on repeated prompts (off in v5). v5/v6 (2026-11-15): the shared pool with PAD1 on one GPU 1.32-1.41x the best `llama-server` arm at 8 requests on all four models, the same facts, 47-50 of 50 answers token for token unchanged; the server opens the pool on GPUs now. vLLM AWQ stays ahead on one GPU at 8 and 32 requests; one request is level with `llama-server` without a draft model and 1.15-1.32x with DM1 (1.09x `llama-server -md`; SG1 v3); CUDA graphs on a T4 (GR1) brought nothing (SG1 v2). Generated kernels (KG2, 2026-11-15): one request on a T4 1.27x the engine without them and 1.22x `llama-server` (57.0 against 46.6 tok/s), the same facts; on by default on GPUs where nvcc is present.

Open on this line beyond these entries ([ROADMAP.md](ROADMAP.md)): sampling, a CI job that runs the GGUF engine
against a real model, a fair `llama-server` arm under foreign load, and requests that a long run holds until it goes
idle. Done since the audit of 2026-11-15 (LAB.md): ST1, the engine loop's two searches no longer grow with the
context; KG2, generated GPU kernels for 4-bit weights, one request on a T4 1.27x.

## Open: the agent and the server on the MLX path

One paragraph each; mechanism, test and kill in full are in the history.

- **AG7 — the serving mode follows the card's observed state, request by request** (proposed 2026-11-08 from
  AG6-Q; not started). A rule on the card's observed state came within 6.3 % of the best fixed mode's tokens per
  second in AG6-Q, where the dreaming agent missed the spike. About 3 Kaggle session hours; fails go to Tier 0.
- **MG1 — every setting the agent has on one device, on any number of devices** (owner request 2026-11-10; open).
  Several settings are refused or dropped on more than one GPU; each needs its own test at more than two devices.
- **PL1 — which runtime under the agent, per platform** (owner question 2026-11-10; open). On a CPU llama.cpp was
  5.1x IronMule's best MLX path under load; since then the ggml engine serves GGUFs on CPUs and GPUs (MG2, above).
  Whether MLX stays the runtime anywhere but Apple Silicon is not decided.
- **STAB3 — a worker lost under a spike ends in bounded recovery or a prompt 503** (owner request 2026-11-08). The
  local part shipped; the hardware gate on a T4 is pending.
- **HW1 — serve from every GPU the machine has.** Built (`--gpus`); a two-worker pool served 6,048 requests without
  a failure. Throughput against one worker was not measured under the entry's kill (under 1.5x at four clients).
- **HW2 — split one unquantized model across both T4s** (tensor-parallel decode over NCCL; a numeric plan). Not run.
  Kill: NCCL unavailable from the wheels, under 1.2x on a 4B model, or the gate fails.
- **U2 — float16 matmuls with the checkpoint's own activations, for Gemma 3 on a T4.** Not run. Kill: not faster
  than stock, or its gate fails.
- **OV1 — build the next decode step before reading the token** (`mx.async_eval`). Kill: no resolved gain on top
  of compile + readback 4.
- **L2 — a LoRA-tuned small language model as the planner's prior.** Evidence against: Gemma 3 1B and 4B as
  planners failed the output contract every time.
- **MEM2 — CUDA memory of a long-running tuned server grows to the card's limit** (2026-10-15). Diagnosed: MLX's
  buffer cache of freed buffers grows to 11 GiB on a 15 GiB T4. Stays open.
- **HOL1 — a queued request times out behind a group that holds the worker until its own deadline** (2026-10-15).
- **HTTP1 — past the accept limit most refused clients see a reset, not the 429** (2026-10-15).
- **RSI2 — shorten the paired confirmation where the evidence is already clear** (2026-10-05).
- **CUDA1 — a deep knob combination crashes MLX's CUDA graph** (2026-10-05). Kill: not reproducible twice.
- **CPU5 — a visible answer sooner on a CPU** (2026-10-05): thinking off, or a small non-thinking model.

## Open: release and usability (from the reviews of 2026-08-27 and 2026-08-29)

- **`R2`** — request arrival, prefill and decode as one measurable lifecycle (separate phase timestamps).
- **`R3`** — a public benchmark that is balanced and end to end, with a stock `mlx_lm` arm in a fresh process.
- **`R8`** — correctness and packaging as automated release gates; nothing yet asserts that a first run works.
- **`C1`** — safe cache, chat and sampling expansion; sampling stays a separate seeded mode.
- **`Q1`** — a wider evidence matrix and sustained-load gates (1 h, 6 h, 24 h, bursts).
- **`D1`** — reproducible community bundles and the release supply chain (SBOM, signed artifacts).
- **`Q3`**, **`Q4`**, **`Q3a`** — evidence-bound choice of the optimizer's method, a hierarchical learner over
  execution and scheduling, and the path interaction of `fused_argmax` with the final Q2 incumbent.

## Open hypotheses on the MLX and Metal path

Written from 2026-08 to 2026-09 on an M1 Max; none is measured unless Tier 0 says so. One line each.

Tier 1, cheap and grounded:
- **`CHAT1`** — is the engine faster than mlx-lm's own generation in the chat? One observation (82.6 tok/s for
  `--engine stock` on Gemma 3 4B), no measurement.
- **`B57`** — qualify a kernel per shape, through the profile.
- **`B58`** — does the paired route survive a stream of arrivals?
- **`B59`** — is a native Metal path faster than `mx.fast.metal_kernel`?
- **`B64`** — now that `wired_fraction` can be confirmed, does it pay?
- **`B73`** — a second Mac, which four entries need.
- **`B41`** — pad the reduction dimension so the fast quantised kernel runs.
- **`B38`** — the exact Gemma 12B core-profile activation and canary.
- **`B1`** — is width 4 still the ceiling at 27B?
- **`B2`** — group the `lm_head`, and only the `lm_head`.
- **`B3`** — unroll k decode steps into one compiled graph.
- **`B4`** — wire the weights against page pressure.
- **`B5`** — fill the group on purpose (a bounded wait).
- **`B6`** — how the `M=4` cost ratio moves with model size.
- **`B26`** — Qwen3.8 27B, to separate model size from model family.
- **`B30`** — widen Qwen grouped batch-1 groups to five and six.

Tier 2, structural:
- **`B8`** — a decode loop that does not go through Python per operation.
- **`B9`** — record the decode step once, replay it every step.
- **`B11`** — pipeline layers across the group instead of whole steps.
- **`B12`** — jump over the `M=8` valley (width 16 was the best point of `E3`'s sweep; `E14b` found a token
  divergence, so correctness comes first).

Tier 3, algorithmic, with a quality cost to bound:
- **`B13`** — speculative decoding with a draft model (on the ggml engine this is DM1, LAB.md).
- **`B14`** — a draft head trained on the target's own hidden state (EAGLE, Medusa).
- **`B16`** — lower or mixed precision (changes the model; outside the owner's boundary of 2026-11-03).
- **`B17`** — quantise the KV cache; measure its share of a step's traffic first.
- **`B18`** — skip layers that do not change the answer.
- **`B19`** — use Gemma's 5:1 local-to-global layer pattern for the KV cache.

Tier 4, wild:
- **`B20`** — `lm_head` on the Neural Engine.
- **`B21`** — small projections on the CPU while the GPU does the big ones.
- **`B22`** — two processes on one GPU, as a control for what grouping really gains.
- **`B23`** — a weight layout built for `M=1`.

## Closed entries

Answered and removed on 2026-11-16. A failure is also in Tier 0 below; what shipped is described in
[LIMITS.md](LIMITS.md), [AGENT.md](AGENT.md) and [HTTP.md](HTTP.md). Where the outcome is not on the line, the
history has it.

| Entry | What it was | Outcome |
| :-- | :-- | :-- |
| AG1 | The IronMule agent: one online learner that decides, learns and proves its gain (`ironmule_product/agent.py`, `--agent on`) | Built. Simulation gates S and S2 passed on run 7 (2026-10-30). Through V4 it never beat the best fixed schedule |
| AG2 | The agent learns how long an answer will be, and orders by it | Simulation S-LP and its gate passed (2026-11-03); the hardware run V-G12 was replaced before its data |
| AG3 | The agent knows the machine's architecture | Not kept; report-only |
| AG4 | The agent chooses the plan and the engine itself (owner decision 2026-11-03) | Built (`plan_choice.py`, `path_router.py`). AG4-R run 1 on a T4: the stacked engine 2.10x, the router 1.44x the single path |
| AG5 | The agent learns the stacked engine's width | Rule and wiring built; the hardware test AG5-G did not run (KB2-G did not pass) |
| AG6, AG6-Q | The agent learns its serving policy by dreaming; quiet, a spike, quiet again | AG6-Q failed (2026-11-08): the agent missed a 48-request spike |
| AG8 | The agent qualifies for tokens per second, the first token no worse | Simulation: the planner found no width that makes more tokens per second at that price |
| AG9 | The online agent inside the stacked engine | Step S: no headroom |
| CPU6 | A fast BLAS under MLX and the stacked engine on a CPU | CPU6-M, A2, A2-K and Q passed; CPU6-A failed |
| SP1-0, SP2, SP3 | Speculation from the context on the CPU plan, with a learned window | Exact; killed at 1.23x; SP2-H 1.40x against a bound of 1.3; SP3-H failed. `--speculate context` stays opt-in |
| LC1 | IronMule's MLX CPU path against llama.cpp | llama.cpp 5.1x under load and 13.6x for one request |
| GG, GG2, GG3 | ggml as a CPU engine, 20 % above llama.cpp | Goal not reached under their protocols (0.81x to parity under load). The later lab work (ROW1, FA1, SP1; LAB.md) is what the README's numbers come from |
| CS1 | Contextual sparsity | Internal check: not on this model |
| STAB2, STAB4, REV1 | The agent never stops the server; slots, admission and recovery on the product's path; an external review's eight findings | Shipped |
| TP1 | Kaggle TPUs as a further device | Closed in Tier 0: the TPU's ceiling stayed under the bar the entry fixed (20.8 against 57.7 at one row, 180.8 against 290.9 at eight) |
| PROD1 | The product wrapper (approved 2026-09-05) | `ironmule_product` is its result |
| U1 | Unquantized bfloat16 checkpoints on CUDA without native bfloat16 | The float16 plan and its gate; see LIMITS.md |
| RL2, RL3 | One controller over the whole machine; length-aware placement and order on two GPUs | RL2-H2 invalid; RL3-H run 2 valid: no headroom, no learner built |
| X1 | A short request's answer depended on its group on the T4s | The KV capacity moved tokens on CUDA; fixed, each request decodes at its own capacity |
| RL4, RL4-S | A model-based RL agent that places and orders each request | The simulator gate failed; on spike traffic the frozen policy beat the best fixed arm |
| LD1, LD1-V | The learned dispatch in the product, opt-in | Product path built; on mixed traffic no evidence was written for RL6's policy, LD1 keeps its spike-bound evidence |
| RL6 | Group width and shortest-job-first on CUDA | Valid; `ServingPolicy.order` (`sjf`) shipped as the default candidate (18.4 %, 95 % 14.9-22.2 %) |
| HW3, HW4 | What a decode and a prefill step cost on the T4, and which knob sets keep every token | Valid; compile + readback 4 is class A at 0.918 of the decode time |
| TB1 | True tensor batching on CUDA | Not exact, and a small lever |
| HQ1 | Levers read from HyperQwen, Strata and vLLM | A list for later entries; the owner's boundary: the model is never changed or made smaller |
| KB1, KB2, KB3 | Batch-invariant row kernels on pre-Ampere CUDA; Gemma 3 at 4 bit stacked | KB1 exact in every variant. KB2-G did not pass (Tier 0); KB2-L passed, a candidate opt-in plan |
| GATE2 | Every quality-gate chunk starts with the tokenizer's BOS (owner decision 2026-11-07) | In force |
| KP1 | The class-A knob profile as the tuned engine's default | The knobs do not ship |
| H9, H10, H11 | The dense plan on the same traffic; with slot reuse; with 8,192-token slots | Dense plan recommended as opt-in (24.0 % cheaper), also with slot reuse; the 8,192-token slots do not ship |
| RL7, RL8 | A learner over scheduling and knobs together; width and order again | No knob learner; `shortest/w2/g0/sjf` stays best for the tuned engine |
| FA2 | A fixed-shape decode attention that reads only up to the offset | Measured in HW4 |
| MOLE1 | An MCP comparison for a package that is not in this repository | Dropped |

## Tier 0 — measured and rejected. Re-open only under the rule below.

- **2027-01-01, recurrent lookup, sharing and snapshot elision**.
  The second CPU panel lost first-token latency in 14 of 20 comparisons.
  Both 55 + 55 trials of the smaller graph lost to a snapshot control.
  Require a mechanism that reduces measured work before the first
  response without adding unavailable rewind states. [Receipts](HYBRID_STUDY.md)
- **2027-01-01, automatic selection by logical expert counts**.
  The learned forecast tied nearest width on both search budgets.
  Require independent device outcomes and an advantage at the same
  cost before using it as a decision rule. [Replay](HYBRID_STUDY.md#fewer-expert-tiles)

- **V121–V124, 2026-12-27, isolated expert cost model**.
  Both 110-row errors exceeded the raw tile rule on the held-out
  A6000 panels. Reconsider only with matched inputs, comparable clocks
  and independent panel evidence. Do not retrain on these ten panels.

- **V118–V120, 2026-12-27, CPU priority and early GPU forecast**.
  The CPU ranking did not predict any of the twelve 110-row MMQ
  comparisons. The learned forecast also missed all twelve suffixes.
  Require independent traces and a predeclared test before reconsideration.

- **V115–V116, 2026-12-27, combined expert and head path and length-only ranking**.
  The combined path failed five of twelve strict comparisons and the
  prefix alarm fired. The ranker lost to uniform search on both budgets.
  Reopen only on new evidence about the unexplained intervals and a
  prospectively defined independent validation set. No GPU transfer.
- **V114, 2026-12-27, compact dense panel**.
  Two local losses and only two of ten predicted relative wins. Require
  a distinct mechanism and new operands before further experiments.

- **V81, 2026-12-26, prefill order with fixed admission**.
  Both worker interventions [failed](LAB.md#2026-12-26--holding-worker-admission-fixed).
  Reopen only for a mechanism that can help both requests. For the separate
  Q4_K expert candidate, check device correctness and separate expert overlap
  from activation reuse before any service study. The CPU search replay
  provides no basis for changing the search policy.

- **V80, 2026-12-26, worker admission and prompt order**.
  In the [CPU traces](LAB.md#2026-12-26--two-http-streams-from-arrival-to-completion)
  a short request already admitted by the engine waited through
  the long prefill. Fix the two initial submissions or first poll
  admission using the observed 14 cases before varying native work.
  Reject comparisons on any unexpected dispatch, token or state change.
  Keep client timing and CPU worker costs distinct.

- **V79, 2026-12-26, paired completion losses**.
  Both answers missed the completion limit even when only one missed
  first content. Isolate event collection overhead before tracing
  enqueue, worker take, both prompt phases and stream completion.
  Cross both prompt orders and seeds. Require exact answers and
  unchanged dispatch. [Evidence](LAB.md#2026-12-26--first-content-and-stream-completion).

- **V78, 2026-12-26, direct CPU verification**.
  The [32-row loop](LAB.md#2026-12-26--direct-state-update-and-paired-prompt-cost)
  preserved serialized state and failed the timing gate. Retire this
  forecast and panel. Rotate all three positions in future independent
  triplets. For the 35B question, isolate the first output delay on
  matched G1 requests. Keep time to first output distinct from total
  work for two prompts. No serving change or transfer to the GPU.

- **V77, 2026-12-26, Gated Delta Net**.
  Only [32-row state updates](LAB.md#2026-12-26--gated-delta-net-and-search-cost)
  used less thread time in every isolated comparison. Test a stand-alone
  cold implementation with two stock controls on fresh requests. Check
  state and answer identity before considering any engine gain. The
  adaptive forecast and search failed their transfer tests. Keep the
  service and ranking unchanged. Investigate GPU prompt work separately.

- **V76, 2026-12-26, fixed slots and cold prefill**.
  The first output was later in every [paired call](LAB.md#2026-12-26--two-cold-prompts-in-fixed-slots).
  Profile the GATED_DELTA_NET operation separately from synchronization
  with fresh inputs. Require an untouched control and first-output,
  completion and total time checks. Keep the ranking frozen. The existing
  trace cannot identify a matching bottleneck on the A6000.

- **V75, 2026-12-26, crossing an arrival boundary**.
  [The shared call](LAB.md#2026-12-26--sharing-the-fourth-prompt-call)
  held back the waiting leader. Forecasts transferred worse than a
  zero-change assumption. Keep the existing ranking. Investigate work
  inside cold prompt evaluation with the same two FIFO identities and
  controlled order. Keep the first request's own deadline in view.
  Do not repeat this schedule on the held-out panel or extrapolate to 35B.

- **V74, 2026-12-26, HTTP timing and arrival**.
  [The new trace](LAB.md#2026-12-26--where-nine-followers-wait) maps
  each HTTP response to the actual model calls. The failed short-copy
  instrument is retired. Test whether taking a follower at a prefill
  boundary helps only if it can share work or change the execution order.
  Moving a timestamp alone cannot change time to first content. Retain the
  original copy suite and keep this CPU panel out of future selection.

- **V73, 2026-12-26, first-wave diagnosis**.
  [Matched control and CPU studies](LAB.md#2026-12-26--which-clocks-must-change)
  reject queue depth as a reliable cross-card trigger. Keep the two
  controls and both orders. Link each request's readiness to the shared
  calls on the actual HTTP path before assigning blame to a kernel.
  Future comparisons need copy loads as well as both mixed waves.
  The two CPU profiles have been spent. Use fresh prompts and devices.

- **V72, 2026-12-26, control variation and the first mixed wave**.
  [The control trial and archive replay](LAB.md#2026-12-26--which-mixed-wave-needs-repair)
  ruled out repairing the last 55/26 pair alone for every examined
  attempt with all other timings held fixed. Trace the five 55-token
  requests in the first 16 alongside the rest of the wave. Separate
  arrival, prefill, first pick, decode and final delivery. Preserve
  copy controls at every concurrency. No admission change, no retry of
  the CPU sweep and no short-cut around fresh G1 qualification.

- **V71, 2026-12-26, short-only CPU dispatch**.
  [The new crossed study](LAB.md#2026-12-26--selective-cpu-dispatch-on-new-task-pairs)
  rejected all three routes. Twelve regressions on the earlier request
  preceded the first changed operation. Measure control variability and
  process scheduling before assigning those losses to the kernel.
  Keep both timing controls, every failure and the original forecast.
  No repeat on these tasks and no ranking or service change.

- **V70, 2026-12-26, CPU matrix tiling**.
  The [24-row kernel](LAB.md#2026-12-26--generated-cpu-matrix-kernels-for-55-and-26-tokens)
  transferred to the 26-token first call only. Keep the two-shape policy
  rejected. A future short-only ablation needs fresh held-out prompts,
  a separately graded reference, unchanged long calls and two controls.
  Keep all failed references in the history. No CUDA or serving approval.

- **V69, 2026-12-26, two ready requests on CPU**.
  [Four split-context treatments](LAB.md#2026-12-26--two-ready-requests-on-separate-contexts)
  failed all 32 cells each. Even immediate dispatch with the same measured
  first-call cost would lose the lead request. Test reducing the work
  inside the first call with the original thread budget. Require distinct
  short tasks, counterbalanced directions and a new evaluation set.
  Keep the 26-token signal local to the diagnosis. No ranking or serving change.

- **V68, 2026-12-26, CPU mechanism and retrospective ranking**.
  The [bounded second take](LAB.md#2026-12-26--testing-the-first-empty-worker-take)
  lost first-member latency in every recovered pair. Do not retry a fixed wait
  with the same evidence. The [ranking challenger](LAB.md#2026-12-26--rejecting-an-unreliable-ranking-change)
  failed both training gates. Preserve the comparison cards for evaluation.
  Neither result changes the service. No external ledger update was made.

- **V67, 2026-12-26, local G1 on RTX A6000**. Study `79855e946756`.
  [Two-client p95 regressions](LAB.md#2026-12-26--g1-veto-at-two-clients)
  blocked the live kernel screen. The follow-up diagnosis is post hoc.
  It cannot change the gate. The external research ledger entry remains outstanding.

- **The ggml engine at 1.2x `llama-server` with llama.cpp's options and on larger models (2026-11-11).** Experiments
  GG3-F and GG3-Q (this container, commit `d330998`; see GG3 above): against `llama-server` with the same options,
  SmolLM2-135M 0.87x under load (95 % 0.81x to 0.96x) and 0.98x alone, Qwen3-0.6B 1.16x (1.12x to 1.19x) and 1.52x
  (against a setting that slows `llama-server` alone), Qwen3-1.7B 1.11x (1.05x to 1.16x) and 1.04x (0.99x to 1.10x);
  against `llama-server`'s defaults Qwen3-0.6B reached 1.33x under load (1.31x to 1.35x) but 1.04x alone. No model
  reaches 1.2 in both halves against either reference. Re-open with kernels of our own below llama.cpp's, speculation
  that finds more on real traffic, or another machine, under a new protocol.

- **The ggml engine at 1.2x `llama-server`, second attempt (2026-11-11).** Experiment GG2-H (this container, commit
  `115090b`; see GG2 above): with the path around the kernels fixed, 1.00x under load (95 % 0.94x to 1.07x) and 1.14x
  one request at a time (1.09x to 1.20x), first tokens 10-20 ms later; the 1.2 goal is not reached. Both sides run
  llama.cpp's kernels at its default setting, which is the ceiling for scheduling. Re-open with a lever llama.cpp does
  not have at the same quality (kernels of our own, or a quality criterion that admits flash attention with
  `llama-server` given the same option), another model or machine, under a new protocol.

- **The ggml engine at 1.2x `llama-server` on this CPU and model (2026-11-10).** Experiment GG1-H (this container,
  commit `2793352`; see GG above): through the product, 0.81x under load (95 % 0.74x to 0.89x) and 1.05x one request
  at a time (0.94x to 1.20x), first tokens later; the gate allowed only llama.cpp's default setting. Re-open with a
  product path that streams a request's first token before the rest of its block is prefilled, a lever beyond
  llama.cpp's kernels, a quality criterion that admits flash attention (the owner's to set, QG1), or another model or
  machine, under a new protocol.

- **SP3's speculation policy (version 2) as the agent's default (2026-11-10).** Experiment SP3-H (this container,
  commit `5517512`; see SP3 above): every answer equal, but one request at a time 1.14x (95 % 1.05x to 1.25x) against
  1.3, and one load block at 0.936x against 0.98. Post hoc: the policy stopped speculating once a line fitted from 2-3
  noisy steps priced added rows at 22-30 ms each, and it never explored again. Re-open with a policy that keeps
  probing (a minimum number of speculative steps per row count before the line may veto them), under a new protocol
  on prompts not used here.

- **Speculation from the context with a learned window as the agent's default on the CPU plan (2026-11-10).**
  Experiment SP2-H (this container, commit `ee6f9d8`; see SP2 above): with SmolLM2-135M-Instruct-8bit, OpenBLAS and
  the CPU stacked engine, every answer was equal and load was unharmed (1.04x), but one request at a time it made
  1.40x the tokens per second (95 % 1.21x to 1.63x) against a bound of 1.3. `--speculate context` stays opt-in;
  `auto` leaves it off. Re-open with a changed mechanism (for example no drafts from 1-token matches, step prices
  from more samples), another model or CPU, under a new protocol on prompts not used here.

- **Speculation from the context at a fixed window on the CPU plan (2026-11-10).** Experiment SP1-0 (this container,
  commit `59f26ff`; see SP1-0 above): with SmolLM2-135M-Instruct-8bit on OpenBLAS, prompt-lookup drafts verified as
  rows of one slot were exact on all 48 Dolly prompts at `k` = 2, 4 and 7, and made 1.315x, 1.381x and 1.475x the
  sequential tokens per second, but the best lower bound was 1.23x against SP1's 1.3. Re-open with a changed mechanism
  (a window chosen per request, which (c) measured at 1.076x over the best fixed `k`, or drafts from another source),
  another model or workload, under a new protocol on prompts not used here.

- **An online-learned join order inside the stacked engine (2026-11-10).** Experiment AG9 step S (simulation at
  `a655ac7`, priced by the agent's CPU6-A2 measurement; see AG9 above): over `fifo`, no order had headroom in any of
  RL2-H2's three states by the rule fixed before the data. Longest first made up to 1.067x the tokens per second in
  `spike` with first tokens 1.46x later; shortest first brought first tokens at most 0.89x. Re-open with an engine
  whose step cost depends on the order (a different width per state, a prefill that does not stall decode), a
  different objective chosen by the owner, or hardware data contradicting the engine model, under a new protocol.

- **CPU6 step 3 as fixed: the agent's own CPU setup at 3x (2026-11-10).** Experiment CPU6-A (this container, commit
  `b71b1ce`; see CPU6 above): with SmolLM2-135M-Instruct-8bit the agent chose `dequantize` on OpenBLAS by itself and
  refused the CPU stacked engine on AG4's first-token check (1.16x later on a 10-token prompt, 14 ms). Through the
  product that served 2.85x AG4's earlier CPU choice (95 % 2.78x to 2.92x), below the bound of 3.0. Re-open with a
  changed mechanism (a stacked plan whose single-request first token is no later) or a first-token rule fixed for
  machines without `route`, under a new protocol on fresh data. **Reopened as CPU6-A2 (owner decision 2026-11-10: the mechanism, not the rule) and
  passed** at `7271b7a`: the plan's prefill head at one row, 15 first-token samples per path on a CPU; the agent chose
  the stacked engine on OpenBLAS by itself and served 12.7x (95 % 12.2x to 13.1x). This entry stays as its history.

- **AG6 dreaming as the agent's only reaction to a load change (2026-11-08).** Experiment AG6-Q (kernel
  `tobayko/ironmule-rl2-headroom-ag6q` v1, commit `cc76d3f`; see AG6-Q above): on one T4 with Qwen 3 1.7B bf16 at
  `9cd6692`, quiet traffic, a 48-request spike and quiet traffic again, 3 repetitions. The agent served the spike at
  0.582x the forced stacked engine's tokens per second, with first tokens 1.61x later. In the quiet phase after it,
  its first tokens were 1.88x the single path's, because it held the stacked engine for 64 requests. The simple
  busy rule came within 6.3 % of the best fixed mode's tokens per second and 11.7 % of its mean first token in
  every phase. A dream every 16 requests over the last 64
  does not follow such a change. Re-open with a mechanism that reacts per request (AG7), or with new evidence on
  the dreams' cadence and window.

- **KB2 Gemma 3 4-bit stacked decode plan (2026-11-07).** KB2-0 run 2 (kernel `tobayko/ironmule-cuda-probe-kb2`
  v2, commit `9d388e9`; see KB2 above): on one T4 with `gemma-3-12b-it-4bit` at `86cc6a8`, stacked rows were bit-exact
  and six of them made 2.006x today's tokens per second (95 % bound 0.4991 against 0.5), but the quality gate's main
  path read 0.984 with 95 % up to 1.177, not below 1.005 (three of 16 chunks diverge by up to 1 nat a token, in both
  directions). KB2's rule stops it at (c). Re-open with a fixed implementation found by a diagnostic of those chunks,
  re-gated under a protocol fixed before its data, or with a new model or card. **Reopened 2026-11-07 as KB2-G**
  (see KB2): KB2-D's new evidence that the gate's lead-free chunks are unstable for every path, and GATE2.
  **KB2-G (commit `4a01f49`): back in Tier 0.** Gate 2's main path passed (0.9988, 95 % up to 1.0008), but its long
  path, 4 chunks past the window, read 1.0003 with 95 % up to 1.0080. Re-open only with a new mechanism or new
  evidence, for example serving scoped to the window under its own protocol. **Reopened again as KB2-L (owner
  decision, 2026-11-07) and passed:** the long path on 16 windows read 0.9973, 95 % up to 1.0012. KB2 is no longer
  rejected; this entry stays as its history.

- **TP1 Kaggle TPU as a decode device (2026-11-07).** Probe TP0 (kernel `tobayko/ironmule-tpu-probe` v1, commit
  `08c96d4`; see TP1 above): on one TPU v5e chip, the bf16 matrix products of one `Qwen3-1.7B` decode step,
  each jitted and timed alone, allowed at most 20.8 tokens/s at 1 row and 180.8 at 8 rows, below the T4's 57.7 and
  290.9. TP1's rule closes it. Re-open with a probe that times a whole decode step compiled as one program (each
  product cost a flat 0.2-0.3 ms, a per-call floor), or with a new model or TPU generation.

- **RL2 learner for GPU placement and group schedule (2026-10-28).** Experiment `RL2-H-run1-20261028` (kernel
  `tobayko/ironmule-rl2-headroom` v1, commit `258ccbe`; see RL2-H above): on two T4s with Qwen 3 1.7B bfloat16 at
  0.2-0.95 of capacity, the oracle over 20 fixed arms beat the best single arm by -0.05 % held out (95 % bootstrap
  to +0.13 %) against 3.5 % A/A noise, and the reference was within 0.4 % of the best arm at every level. RL2's kill
  holds for these two decisions on this fingerprint: no learner for them. Re-open with a new model, checkpoint,
  card, traffic shape or decision (the MEM2 bound and threads were not measured).

- **RL3 length-aware placement and order (2026-10-29).** Experiment `RL3-H-run2-20261029` (kernel
  `tobayko/ironmule-rl2-headroom-h3` v2, commit `6eaa4b4`; see RL3 above; run 1 was invalid, X1): on two T4s with
  Qwen 3 1.7B bfloat16 under quiet, bursty and spike traffic with long prompts and 32- or 256-token answers, no
  decision had held-out headroom above the 18.7 % A/A noise. The joint decision scored -0.7 %, placement -1.2 % and
  order +0.6 %. Shortest-job-first was within 0.02 % of the reference, and segregating long from short requests
  cost 15-24 % in bursts. RL3's kill holds: no learner for placement or order by output limit, and the reference
  stays. Re-open with a new model, card, traffic shape, cost weighting or decision. A noise estimate that one A/A
  pair does not dominate also counts: here the second-largest pair was 6.6 %.

- **RL4 model-based RL agent for per-request placement and order (2026-10-29).** Experiment `RL4-SIM-20261029`
  (see RL4 above): a REINFORCE policy trained in a pool simulator fitted to RL3-H run 2 passed the fidelity gate.
  In the simulator it beat the best fixed arm by only 2.8 %, against an 18.7 % A/A noise, so the simulator gate
  failed and no learned arm went to hardware. Re-open with a testbed whose noise is several times smaller than a
  few per cent, or a decision whose simulated gain is several times larger.
  *Re-opened for `spike` by RL4-S (above):* on 30 new spike traces the frozen policy beat the best fixed arm on the
  T4s by 9.0 % (95 % 6.9-11.1 %) against 2.9 % noise. Mixed traffic is still unvalidated.

- **RL6 width-learning policy against fixed widths (2026-10-29).** Experiment `RL6-run1-20261029` (see RL6 above):
  the v2 policy that also picks each group's width gained 0.8 % (95 % -1.9 to 3.4 %) over the best fixed arm,
  `shortest/w1/g0/sjf`, against 3.0 % noise. No width learner. The fixed narrow shortest-first schedule it found
  is the candidate default (RL6).

- **A knob learner over the engine's execution knobs on the T4 (RL7, 2026-10-29).** Experiment `HW4-run1-20261029`
  (see RL7 above): seven knob sets are class A but none changes order with the group width, so knobs and
  scheduling separate and the best fixed profile plus the best schedule is the policy. Re-open when a knob's cost
  per further session changes shape against another's.

- **`head_skip_prefill` as an exact knob on CUDA (2026-10-29).** Experiment `HW4-run1-20261029`: the output head at
  one row gives other bits than the head over the whole prompt, so the prefill's logits change. Re-open with a head
  kernel that is invariant to the row count.

- **`prefill_into_fixed` on CUDA (2026-10-29).** Experiment `HW4-run1-20261029`: tokens kept, prefill 7.8 % slower.
  `E1`'s kill ("the phase it would optimise costs 1.47 ms of 537 ms") holds on the T4.

- **Prompt-lookup speculation as an exact knob on CUDA (2026-10-29).** Experiment `HW3-run1-20261029` (see HW3
  above): on a T4 every combination with `speculate_k` 3 changed tokens (first at steps 23-58 of 64), acceptance
  0.42-0.47, 0.99-1.14x. The verify forward's k + 1 rows take MLX's slower, non-invariant multi-row path. Re-open
  with a verify path whose logits are bit-identical to the sequential step (KB1).

- **True tensor batching through MLX's bf16 matmul on the T4 (2026-10-29).** Experiment `HW3-run1-20261029` (see
  TB1 above): stacked rows changed tokens and never matched bit for bit, and eight rows made a token only 1.34x
  cheaper, because MLX's bf16 product at 2-32 rows runs at 41-45 GB/s against 252 at one row. Re-open with a
  small-M kernel (KB1) or another card.

- **`fuse_projections` and `fused_argmax` on CUDA decode (2026-10-29).** Experiment `HW3-run1-20261029`: fusion
  1.010 (slower) on decode and +0.5-1.4 % on prefill; fused argmax 1.002. Neither helps on a T4 with Qwen3 1.7B
  bf16.

- **RL6's width policy as the product's learned dispatch on mixed traffic (2026-10-29).** Experiment
  `LD1-V-run1-20261029` (see LD1-V above): through the product's own pool and scheduler it beat the reference by
  21.2 % (95 % 18.3-24.3 %), but in `bursts` it cost 6.9 % more than `shortest/w1/g0/sjf` (95 % bound -12.9 %
  against 8.1 % noise), so the no-harm rule failed. No evidence for it; LD1 ships only RL4-S's spike-bound policy.
  Re-open with a policy trained against a per-state harm constraint, or traffic whose bursts it was trained on.

- **KP1 run 1: compile + readback 4 as the tuned engine's default, through the product (2026-10-29).** Experiment
  `KP1-run1-20261029` (see KP1 above): answers identical and class A at 27 capacities, but +0.2 % weighted (95 %
  -1.9 to +1.6 %) and `spike` -1.3 % (bound -5.4 % against 4.7 % noise). The worker held each token for the next,
  so the first token waited a whole chain; fixed, and re-opened as H9.

- **KP's knobs after the first-token fix (2026-10-30).** Experiment `H9-run1-20261029` (see H9): +1.7 % weighted
  (95 % 0.39-3.15 %) against a 0.81 % A/A floor, no harm in any state, `quiet` +6.1 %. Too small to resolve in 12
  traces. Re-open with more traces, or once the default's own cost changes again.

- **H11 dense slots of 8,192 tokens (2026-11-01).** Experiment `H11a-run1-20261101` (kernel
  `tobayko/ironmule-cuda-probe-h11` v1, commit `3cb1e8f`; see H11). Tested on one T4 with Qwen 3 1.7B bf16.
  Answers were bit-identical and memory fit. At 6,000-token prefixes, though, the plan's perplexity ratio was
  1.0070 (95 % to 1.0078), above the 1.005 bound. The larger slot also cost 8.1 % per step. The dense plan keeps
  2,048-token slots. Re-open with a changed mechanism for long-context accuracy, such as float32 accumulation in
  the long-key combine, and with FA2's grid cut to live chunks.

- **MOLE1 local adaptive route and indexed preparation.** Experiments
  `MOLE1-LOCAL-1-20260912-attempt1` and `MOLE1-LOCAL-2-20260912-attempt1`:
  no adaptive benefit over C; LOCAL-2 preparation missed its 5% benefit gate.
  Full results: `ironmole_mcp/docs/RESULTS.md`. Agent-level comparisons remain open.

- **R15, narrowing the competing-process gate's substring match.** Opened and closed
  2026-09-26 on inspection, no experiment: its own kill holds, because the Q3c and Q3d
  records bind `research/q3b_residual_swap_canary.py` in `runtime_code_sha256`. The gate
  stays fail-closed; q3f's real cleanup test skips with the reason (ledger R14).

### Rejected is not forbidden (project rule, 2026-09-10)

Tier 0, `NO-GO` and every closed kill entry are **historical evidence, not a permanent
ban**. They record what a specific mechanism cost on a specific fingerprint, and that is
exactly how far they reach.

Any of them may be re-opened when one of three things is new:

* **new hardware evidence** — a different chip, memory size, MLX/mlx-lm build or model
  revision than the one the entry was measured on;
* **a changed mechanism** — the reason the entry died no longer applies, stated
  explicitly against the old entry's own kill criterion;
* **a new implementation** — a different code path, kernel or execution route, not a
  re-run of the same one.

Re-opening costs one thing: the new entry must name the old entry, quote the old kill
criterion, and say which of the three conditions above is met. Repeating an experiment
with no such statement is still forbidden, because that is what wastes GPU time. Refusing
a method *only* because an older attempt failed is equally forbidden, because that is what
freezes a runtime.

- **`B15` exact-but-pruned `lm_head` (2026-09-09).** Measured offline on
  `gemma-3-4b-it-4bit` over 72 real greedy decode steps: with a correct
  Cauchy-Schwarz cluster bound, `95.5%` of the 262,208 rows survive at `k=16384`
  and `98.5%` at `k=4096`, against a kill threshold of `25%`. The token was exact
  on 72 of 72 steps, so the bound is right and the geometry is the problem. The
  bound needs a cluster radius of `0.106`; k-means reaches `0.387`. It is not a
  clustering failure: sampling 256 rows, only `1.25` rows on average lie within
  the required radius of any row, and the mean nearest-neighbour distance is
  `0.235`. Achieving the radius would need roughly one cluster per row, and the
  centroids alone would then cost more than the rows they replace. Row norms are
  nearly uniform (`0.006` to `1.085`, median `1.000`), so the pure norm bound
  prunes `0.02%`. Experiment `B15_4B_offline_bound_20260909_attempt1`; do not
  re-run with a different clustering.

- **`B48` sharing the aligned projections too (2026-09-09).** Kernel GO for `K=4096` and
  `K=15360`, bit-identical, but the product gain against `PairedThroughputMode()` was
  `0.9903` and `0.9920` against a `5%` goal. `share_aligned` stays `False`. Full entry in
  `research/LEDGER.md`.

- **`B49` one weight sweep for four requests (2026-09-09).** Bit-identical, but four shared
  over two shared pairs is `1.1084`, CI `1.1014 – 1.1205`, slower in 20 of 20 blocks. Wider
  sharing is not the lever at `K=3840`. Full entry in `research/LEDGER.md`.

- **`B56` a per-request objective (2026-09-10).** Implemented, default unchanged, `NO_GO`
  in `B56` and `B56b` (`research/LEDGER.md`).

- **`B68` MLX command buffer limits (2026-09-10).** `MLX_MAX_OPS_PER_BUFFER` and
  `MLX_MAX_MB_PER_BUFFER` swept in 48 fresh processes on 4B and 12B: no interval below
  `1.0`, three outright losses, `DEFAULT_WINS` on both models, MLX `50/50` stays.
  Experiment `B68_command_buffer_sweep_20260910`. Proposed again on 2026-09-23 as a first
  step; not re-run, because nothing about the mechanism or the hardware changed.

- **`B10` fewer kernels per step (2026-09-09).** Bounded by `B24S`: norms, adds, rope,
  attention and copies together are `0.2` to `0.7%` of decode GPU time, so fusing all of
  them away returns under `0.7%`. Experiment `B24_metal_trace_series_20260909_attempt1`.

- **Fusing `lm_head` with argmax (proposed 2026-09-23; derived, not measured).** The
  saving is the logits write and re-read, about `0.5` to `1 MB` per token against
  `2.561 GB` of weights read per 4B token (`B24R`), and argmax sits inside the `0.40%`
  non-matmul share of 4B GPU time (`B24S`). That bound is below every equivalence margin in
  use. The `fused_argmax` knob already moves argmax into the compiled body; `E11` rejected
  it and `Q3a` asks whether that changes on the final incumbent. Re-open only with a
  profile that shows the head's epilogue as a cost.

- **Judging a module by searching its source text (`B82`).** Four studies wrote checks that
  matched the module's own prose rather than its code. Structural claims are checked on the
  syntax tree. See `research/LEDGER.md` B82.

- **`B76` a contextual state model for the `(4, 8)` stack ratio (2026-09-11).** Ridge over
  `load_1min`, `memory_free_percent` and `swap_used_gb`: prediction error `0.0087` against a
  constant model's `0.0058`, larger than the whole between-session spread. Those features
  carry no signal; a new feature set needs a mechanism first.

- **`B77` plain mean against a Bayesian posterior (2026-09-11).** Identical action sequence
  and regret over fourteen sessions; the data cannot tell them apart until the spread moves.

- **PROD8 12B 1077-token integration screen (2026-09-07).** First real stock-reference request hit the frozen 6 s host deadline (6.002551 s observed); owned worker reaped, no product/HTTP run. Experiment `PROD8_12B_long_context_20260907_attempt1`; no shorter-context or relaxed-limit retry. Phase-aware follow-up hypothesis: root `BACKLOG.md` PROD9.

- **PROD2/PROD6 12B short-prompt calibration (2026-09-07).** Complete installed 90-call protocol, exact outputs/resources and three normal worker exits; no qualified net gain at any cap under the frozen noise rule. Experiment `PROD6_12B_installed_20260907_attempt1`; no adoption or same-design retry. Results: `docs/PROD6_12B_RESULTS_2026-09-07.md`.

Listed so the next person does not spend a week rediscovering them.

- **PROD2/PROD6 1B short-prompt calibration (2026-09-07).** Complete installed 90-call protocol and clean worker exits, but no qualified signal above the frozen noise floor; no adoption. Experiment `PROD6_1B_installed_20260907_attempt1`; do not repeat for a luckier result.

- **PROD2/PROD3 4B short-prompt calibration (2026-09-07).** Complete installed 90-call protocol, exact outputs and resources valid, but all three caps remain below the frozen noise qualification; no adoption. See `PROD3_4B_installed_20260907_attempt1` and `docs/PROD3_RESULTS_2026-09-07.md`; do not rerun the same design for a luckier result.

- **`Q3c` direct replication attempts (2026-08-31).** Run 1 was refused before
  a phase because load `8.294921875 > 8` (raw SHA-256
  `5270c0f38e50984cd26223aa2a9817982fc5a1861ddbe2caa3cff98393c9e8d5`); run 2
  aborted after `105` samples / `27.395 s`, swap `2,353,654,661 B` to
  `2,625,172,930 B`, delta `271,518,269 B` (`258.94 MiB > 128 MiB`), with
  cleanup unverified. No timings, identity, performance result or promotion
  exists. Raw run 2 SHA-256 is
  `d94db80402254c87c0e4a0128cf802e1eaa59d42c4459c2f208077f48c38b8df`; retain
  both records and do not rerun Q3c.

- **`Q3d` model-free recovery gate (2026-08-31).** The gate itself passed:
  `61` samples over `60.020192667 s`, maximum adjacent gap
  `1.013944625 s`, swap `2,651,722,874 B` throughout and delta `0 B`.
  Raw SHA-256 is
  `4699a49b174db31580a9701ef2075f8b1964d309b0f857dd7779fb230cfccb83`
  (`34,144` bytes); the summary SHA-256 is
  `3b43e267000ba15b9d9079d9f118e59c1cd51dbcdfecc067c20995b01a0a1c3e`
  (`970` bytes). The one permitted Q3c invocation was then refused before
  `Popen` because macOS `/bin/ps` rejected `sid` (`rc=1`, `ps: sid: keyword not
  found`). No model, inference process, timing, identity or performance data
  exists. Final state is `Q3C_FAILED` with `BASE/current incumbent` fallback;
  do not repeat Q3d or pool its gate with Q3c. Q3e is the separately frozen
  portability-repair path.

- **`Q3e` portable process probe and one Q3c invocation (2026-08-31).** The
  repair removed unsupported macOS `ps sid` and the exact Phase-R run completed
  with token/resource identity intact. Its descriptive incumbent/BASE total
  ratio was `0.857466859207542`, CI
  `[0.8551668079699586, 0.8611021999710893]` (`14.2533140792%` faster), but
  cleanup conservatively rejected four stable unrelated same-UID launchd
  services that appeared after the worker baseline. The raw result is
  `research/raw/Q3e_q3c_final_20260831.json`, SHA-256
  `1df6c81dc824911016e687883c535f1ec314f3e03b51303b04c38ae71bb6f4ea`, size
  `2,205,857` bytes; the terminal note is
  `research/raw/Q3e_terminal_result_20260831.md`. Status is `FAILED`, Phase N
  did not run, and fallback remains `BASE/current incumbent`. Do not pool or
  rerun Q3e; Q3f is the separately frozen attribution path.

- **`Q3f` terminal attribution path (2026-09-01).** The single permitted Q3f
  execution reached the exact local Gemma 4B worker only far enough to fail with
  `ABRunError: child 0 start callback failed`; no child marker, ledger, timing,
  token, Phase-N or accepted performance evidence exists. All 14 preflight
  checks passed, AC/thermal/low-power gates were green, and swap stayed at
  `2,609,643,520 B` across 25 samples with zero delta. Cleanup reaped the
  worker and rejected the run closed because guard/ledger evidence was
  unavailable and same-UID Spotify Helper PID `52017` could not be proven
  unrelated. Raw SHA-256 is
  `e82accdbd52857e6201fa2b34984765e61658ecfd3956d5c903a49c1e6de70a9`
  (`2,487,533` bytes); terminal note is
  `research/raw/Q3f_terminal_result_20260901.md`. Status is `FAILED`, with
  `BASE/current incumbent` fallback. Do not retry Q3f, pool its record or say
  that historical Q2 speed was reproduced; any child-visibility race fix needs
  new authorization and preregistration.

- **`R11/R12/E15` fork-per-block memory-integrity path (b700377).** Closed by the
  complete four-block E15 after-file (SHA-256
  `d14875e43ee800d8f1a29af966b8adad56245a414dd204f202a48b81d1f91b5c`): four fresh
  PIDs, flat per-block peaks, no swap growth, no correctness divergence. This is an
  engineering memory result only, not a speed claim; do not repeat the exact attempt.

- **`B25` KV cache reallocation during decode.** Nothing reallocates. The fixed-shape
  cache is allocated once per `serve()`: `mx.zeros` appears only in
  `_empty_fixed_state`, and `_caches_from_state` wraps the existing arrays rather than
  copying them. Measured, not just read: writing 56 tokens through `FixedKVCache`
  moved active memory from `65,644 B` to `32,876 B` — it *fell* by exactly one full
  keys+values copy (`32,768 B`), which is the warmup's double buffer being released
  once MLX takes the `slice_update` donation. Shape constant throughout.
  `tests/test_cache_allocation.py` holds both properties. The predecessor's `4.4263%`
  from cache growth copies (candidate 21) is gone with the growing cache it was
  measured on, so there is nothing here to claim.

  **One caveat worth carrying, because it shapes how the tuned gain reads.**
  `FixedKVCache.update_and_fetch` builds `mx.array(0)` and `mx.stack(...)` on every
  call, and `make_mask` an `mx.arange(capacity)` — per layer, per decode step. Under
  `compiled_fixed_cache=True` these are bound once when `mx.compile` traces the body,
  so they cost nothing. Under the untuned `BASELINE` they are rebuilt every step. Part
  of that knob's `0.9679` is therefore host work that stops happening, not GPU work
  that got faster — which is the documented purpose of `mx.compile`, and `E5` already
  put `3.3 ms` of host work on each step. How the ratio splits between constant rebuild
  and kernel fusion is not measured. The tuned gain against `BASELINE` is real, because
  `BASELINE` is what an untuned install actually runs; it is not a gain against a
  well-optimised floor.

- **`R11` measurement is gated on swap, not on a byte count.** The literal
  `12 * 1024**3` was wrong in both directions: it refused `gemma-3-12b-it-4bit` at a
  `17.51 GB` block that never swapped, and it passed a run that had to be discarded
  because swap climbed `2816 MB`. `ironmule/bench.py` now carries `MemoryGate`, which
  aborts on a *delta* against the run's own swap baseline — an absolute value would
  refuse every run on a machine already carrying backlog — with a coarse peak backstop
  derived from `hw.memsize` rather than typed in. Wired into `e14b_arms.py`,
  `e15_service.py` and `e12_window_falsification.py`; `e16_replication.py` keeps its
  per-child ceiling, which was always coherent because it forks. The self-check replays
  both reference runs from `B7`'s recorded numbers, so the gate is tested against what
  actually happened rather than against what sounds reasonable. A gate that can read
  neither swap nor installed memory reports itself `inert` instead of silently passing.

- **`R9` `ironmule.tune` resolves to the function, not the module.** `__init__.py:35`
  re-exports `tune` from `.tune`, rebinding the name in the package namespace, so
  `import ironmule.tune as m` yields the function and the module is reachable only via
  `importlib.import_module("ironmule.tune")`. Renaming would break the public API, so
  this is documented rather than changed — the decision its kill criterion allowed for.
  Checked across the package: exactly one of fifteen submodules is shadowed this way.
  `tests/engine/test_ironmule.py` asserts that, so a second one cannot appear unnoticed; the
  quirk stays a footnote instead of becoming a pattern.

- **B27e mirrored cross-commit control.** Four fresh 4B processes, source-surface
  digest `ec242c…`, all correctness/resource gates green. OLD/D1 block ratios were
  within 2%; mirrored D1/OLD made D1 appear 5.8–7.9% faster. Final
  `ORDER_OR_TEMPORAL_DRIFT`; a consistent D1 slowdown was not reproduced, but B27d
  remains formally inconclusive. Do not rerun the same two-block unconditioned design.

**Two lists, one of them closed.** The entries below marked `E*` come from this
project's ledger. The ones marked `cycle *` come from the predecessor project, whose
candidate catalogue is `EXPERIMENT_BACKLOG.md` in the source repository — 24 candidates
over 17 sealed cycles, most of them closed. That file is history and takes no new
entries; everything current goes here.

- **Prompt-lookup speculation.** `E0c`: `2.9x` slower, acceptance `0.17` per drafted
  token. The workload does not repeat itself enough. This does **not** kill `B13`,
  which uses a different draft source.
- **Projection fusion as a decode win.** `E5`: paired across six processes, decode
  ratio `0.9990` with a CI containing 1.0. Kept for its `-1.10%` prefill effect only.
  `E0b`'s `+2.4%` was noise.
- **A dedicated `M=1` fast path.** `E2`: the apparent `M=1` cost was a `~0.49 ms`
  `eval`+`synchronize` round trip, not kernel behaviour.
- **`prefill_into_fixed`.** `E1`: the phase it would optimise costs `1.47 ms` of
  `537 ms`. Killed before it was benchmarked.
- **Padding `M=322` to 384.** `E2`: `~4.74 ms` predicted against `4.43 ms` measured.
- **An adaptive width controller.** Realised width already adapts; nothing measured
  beats a fixed 4. Revisit only if `B1` finds the optimum is model-dependent.
- **A draft model drafting for a larger target** (predecessor candidate 11, 1B for 4B).
  Measured and rejected, recorded as `0.560x`. **The sign convention on that row is
  ambiguous** — elsewhere in that file a ratio below 1.0 marks a win — so re-derive the
  direction from the cycle's raw data before trusting it either way. See `B13`, which is
  the same idea at a target/draft ratio the predecessor never tried.
- **`mx.compile` over decode subgraphs on a growing cache** (predecessor candidate 12).
  `-23.8%` dispatch and **wrong tokens from position 2**. Rejected, and the older
  device-model compile numbers were invalidated with it. The same idea on a *fixed-shape*
  cache is what this runtime ships: cycle 16 measured `0.9296` with identical tokens
  across 18 arm executions, and `E0a` reproduced it. The lesson is about the cache, not
  about compiling. See `B3`.
- **A custom Metal kernel chosen without profiler evidence** (predecessor candidate 14).
  Locked because cycle 9 localised no single kernel hotspot. Still the right rule:
  `B24` before `B10` or `B23`, or it is guesswork with a compiler attached.
- **Bundled host readback**, reading the stop token only every `N` steps (predecessor
  candidate 18, cycle 17). Readback 8 was faster in every pair, but `0.9581` missed a
  preregistered 5% threshold, so the recorded decision is
  `no_clear_speedup_baseline_retained` and the `4.19%` is calculated rather than claimed.
  A valid negative result. It also points the wrong way for the scaling problem: a fixed
  per-step host cost is a *smaller* share of a longer step, so 27B would show less, not
  more. Do not re-run it hoping for a better draw.
- **B28 / `qwen_native_true_batch_v1` rejected at the correctness gate.** Widths 2, 3
  and 4 produced exact visible tokens and stop reasons with no fallbacks, but the final
  hybrid `kv_hash` differed from the sequential reference. Swap delta was `0 B`; no
  token-rate or other performance measurement is valid. Do not route this path.
- **B29c / `qwen_native_b1_v1` below target.** Widths 2, 3 and 4 passed exact
  correctness, final state and 16-token continuation with no fallback and zero swap
  delta. Candidate `16.0722` versus Interactive `15.6740` (`1.02541x`) and versus
  Throughput `16.0687` (`1.000219x`) remain below the `1.10` gate. No route.

- **B40 width sweep (experiment B40, `INCONCLUSIVE`).** W2/W4 and W3/W4 were
  directionally slower on all six blocks, but material epoch drift prevented a
  valid selection; all 18 children and safety gates were clean. No retry is
  authorized, and no W2/W3/W4 timing may be cherry-picked or treated as a
  selected profile. W4 remains the unchanged operational baseline.

## Rules

Fast mode (owner, 2026-11-11; AGENTS.md) suspends the protocol rules for experimental work until the owner says
otherwise. What stays in force for this file:

- **Correctness gates come first.** A path that gets answers wrong is out, whatever its speed.
- **A finished entry leaves this file**: one line under "Closed entries", and one in Tier 0 if it was rejected.
- **Rejected is not forbidden** (above): a reopening names the old entry and what is new.
- **Measure optimisations in combination**, not as the product of single gains.
- **Add what you learn the same day**, with its mechanism and what would close it.
