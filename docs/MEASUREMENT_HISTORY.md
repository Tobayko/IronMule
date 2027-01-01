# IronMule measurement history

[Current results](../README.md#how-much-faster) · [Earlier vLLM comparisons](#earlier-vllm-comparisons) · [Full experiment log (plain text)](https://raw.githubusercontent.com/Tobayko/IronMule/main/docs/LAB.md) · [Generation rules](GENERATIONS.md)

These notes preserve the results and limitations reported at each stage. The
experiments used different models, workloads, hosts and builds. Each percentage
belongs to the controls in its own study. A later offline result cannot qualify
an earlier deployment on a different device.

## 1 January 2027

The [new CPU and offline CUDA studies](HYBRID_STUDY.md) found fewer
decode calls on 0.8B and fewer logical expert tiles on archived 35B
routing data. The CPU trials still lost first-token latency. The CUDA
code awaits execution on a real device. G1 and vLLM results are unchanged.

## 30 December 2026

### Why the A40 comparison was rejected

IronMule and vLLM 0.11.0 ran Qwen3-32B on one NVIDIA A40. The first
comparison used the same Q4_K_M GGUF on both engines. In the second,
vLLM used its native AWQ checkpoint. Both covered six loads in three rounds.

IronMule chose five matrix shapes on the first launch and four after each
restart. That changes the work being timed, so combining rounds would
give a misleading ranking. **Neither comparison has a winner.** The new
memory limit still needs a fresh GPU measurement.

[72 timings and 1,296 answer grades](../lab/portable_gpu/results/qwen3-32b-a40-drift-20261230.json) · [Comparison method](COMPARE.md#replaying-the-ampere-comparison) · [Memory limit](COMPARE.md#keeping-a-w4-comparison-stable-across-launches)

### What the CUDA replay checked

Dream changed how the GPU would read quantized weights while processing
a prompt for Qwen3.5-35B-A3B Q4_K_M. The new code compiled for SM86.
An isolated CPU interpreter replayed the instructions on 52 synthetic
inputs. All 352,256 output words matched the reference. These checks
establish no GPU timing or second generation.

[Build and replay evidence](../lab/portable_gpu/results/q4k-scale-replay-20261230.json) · [How the checker detects errors](../tests/engine/test_dream_scale_replay.py)

## Qwen3.5-35B-A3B through 29 December 2026

**29 December, CPU replay** · We replayed the compiled expert projections
on the CPU using a four-block excerpt. All **87,220,224** intermediate
values matched a separate calculation bit for bit. This covers the two
inputs to the gate. The GPU and full-model checks are still open.

More training history hurt Dream on one family of variants. The full
history found a passing option within four inspections in **6 of 14**
eligible panels. A simple grid found one in all 14. The selection rule
stays disabled. [Replay the comparison locally](LAB.md#replaying-the-dream-search).

<details>
<summary>Earlier CPU, CUDA and 35B experiments from 20–29 December</summary>

**What changed in V590?** Dream changed how a pair of blocks locates
its inputs in the Q4 expert kernel. On the recorded 55-token pairs the new
code requests **7.63% fewer input bytes** and the replay counts **0.64%
fewer warp instructions** than V531, including the routing table. The
calculation now covers the cases where many requests choose the same
experts. [How we checked it](LAB.md#testing-both-sides-of-the-expert-table).
The effect on A6000 latency and tokens per second is still unknown. G1
remains the measured reference. There is no matched A6000 vLLM result.

**What changed in V570?** Dream reduced the instructions
needed to calculate Q4 weight addresses. On the recorded 55-token pairs
the CPU replay now shows **7.63% fewer requested input bytes and 0.43%
fewer warp instructions** than the V531 reader, including the cost of the
routing table. The program can still do extra work when tokens select the
same experts. [See the counterexample and verification steps](LAB.md#checking-the-limit-of-the-paired-reader).
The effect on A6000 latency and tokens per second is unknown. G1 remains
the measured reference. There is no matching vLLM comparison on the A6000.

**What changed in V552?** In an isolated
[CPU replay of the compiled CUDA instructions](LAB.md#sharing-weights-with-the-new-arithmetic).
On the recorded 55-token pairs this reader requested 7.63% fewer input
bytes than the strongest standalone reader, with 0.37% more simulated
warp instructions. The speed impact on an A6000 is unknown. G1 remains
the measured reference. There is no matching vLLM result on this workload.
[Replay the original arithmetic search](INFERENCE_PROFILE.md#replay-a-compiler-study)
to see how the first reader was chosen.

**What changed in V531?** Dream found a way
to use the high four bits of Q4 weights directly. In an
[offline comparison](LAB.md#using-the-high-four-bits-directly)
the new program used 2.41% fewer simulated warp instructions than
the previous single-tile version on the 55-token pairs. The version
that saves memory traffic still fails a compiler check with this change.
You can [replay the selection](INFERENCE_PROFILE.md#replay-a-compiler-study)
without a GPU. G1 remains the measured A6000 reference. There is no
comparable A6000 vLLM result for this model and load.

**What did Dream learn in V512?** The
[offline experiment](LAB.md#sharing-quantization-work-in-a-warp)
found two ways to reduce work inside a Q4 kernel. Sharing conversions
reduced simulated warp instructions by 1.53%. Adding tile pairing saved
7.63% of requested input bytes but reduced instructions by only 0.86%.
Both figures include routing and compare with the same earlier kernel.
Neither predicts tokens per second. G1 is still the measured reference.
There is no matching 35B vLLM result on this A6000.

**Can two requests share more of the GPU work?** In twelve recorded
prefill windows for two 55-token prompts, Q4 matrix operations took
178.31 of 588.80 ms. Dream generated a [paired CUDA reader](LAB.md#sharing-expert-weights-across-two-tiles)
for those operations. In CPU replay it requested **7.65% fewer input
bytes** but issued **0.79% more warp instructions** on the 55-token
pairs. The candidate stays offline. There is no new GPU timing or
comparable A6000 result against vLLM.

**What happened with wider batches?** Two 55-token prompts spend about
30% of their profiled prefill time on a particular set of Q4 matrix
operations. On 29 December Dream tested whether larger batches could use
fewer GPU registers. [Twenty offline CUDA builds](LAB.md#when-using-fewer-registers-adds-work)
yielded no eligible successor. Those wide kernels also had zero calls
in the twelve recorded 55-token pair windows. No new GPU timing or
vLLM comparison came from this test.

**Where does the time go for two 55-token prompts?**
In a [four-block CPU experiment](LAB.md#following-both-cpu-workers),
Dream identified `dense_4096_2048` as the largest remaining prefill
operator family. The rank held up in both paths.
The read-only `dream --native-profile` command reports time spent
working and the impact of running the observer. It can suggest an
isolated experiment. No full-model or GPU speedup has been established.

**What changed in the CPU experiment?** Dream generated eight
[compact Q8 programs](LAB.md#compact-q8-weight-access).
The selected program failed the primary isolation gate.
It won 60 of 64 held-out comparisons on one matrix shape.
For two 55-token prompts the median time saved in that operation
was +24.65%. This measures CPU replay only.
It leaves the A6000 result and the vLLM comparison unchanged.

**What did Dream learn about the two 55-token requests?**
An earlier profile traced about 30.3% of the time inside those
prefill markers to one family of matrix operations. Dream generated
[16 CUDA variants](LAB.md#issuing-and-committing-a-tile).
Six eliminated a repeated read in the instruction simulator. Four other
variants failed a copy-order check despite matching the reference numbers.
There is no new GPU timing, TTFT, 35B service rate or comparable vLLM result.

**Can the next transfer start while the current tile is in use?**
Dream generated [14 CUDA configurations](LAB.md#overlapping-the-next-expert-tile)
for the A6000 architecture. In six of them the compiler put useful matrix
work between a copy and its wait in seven of eight steps. Issuing that
work took extra instructions in the CPU model. Two other configurations
failed the shared-read check. No GPU ran these variants. There is no new
35B throughput, first-token latency or comparable vLLM result.

**Can Dream write a new CUDA data path?** The
[warp exchange study](LAB.md#exchanging-rounded-coefficients) compiled
ten variants for the A6000 architecture. Passing the rounded coefficients
directly between threads removed a shared-memory round trip in the
instruction model. It also used more registers. Every CPU arithmetic
check passed. Device latency, throughput and the 35B comparison with
vLLM remain unmeasured for these variants.

**Does a faster operation make the whole response faster?** In a
[CPU study of repeated input rows](LAB.md#reusing-equal-input-rows), the
selected code saved 65.01% of the time in one projection on a fresh panel.
Only 37 of 96 comparisons with the previous research build passed
all checks for the four-block model. IronMule kept the serving path unchanged.
The result gives no 35B service rate or new comparison with vLLM.

**What did Dream generate?** In the [offline Q4 study](LAB.md#moving-q4-coefficients),
Dream derived new ways to distribute work across GPU threads. Two
compiled variants avoid a predicted memory conflict and use more
shared memory. The arithmetic passed isolated CPU checks. Neither
has run on a GPU. The throughput table above is unchanged.

**Can batching change a token?** Yes. On a four-block CPU excerpt,
one 55-token request took a different second token when another prompt
shared its prefill. Dream traced that decision to the grouping and
selected two small cases for a check. A change that matched separate
inference disagreed with the old paired result. It stayed in the lab.

[Inspect the case](GENERATIONS.md#locating-a-changed-token) · [Read the evidence](LAB.md#one-request-two-answers)

**Where do late requests wait?** On a four-block CPU excerpt,
nine requests joining seven already in progress waited a median 1.429 s
for admission. Earlier native work occupied 1.422 s of that interval.
Changing arrival times also changed one token in another group.
Dream can now preview the work ahead of each client offline.
These checks leave the live schedule and GPU results unchanged.

[Preview a wave](GENERATIONS.md#previewing-staggered-arrivals) · [See the controls](LAB.md#separating-waiting-from-work)

**Can idle workers pick up more rows?** IronMule generated eight
CPU programs and tested the same math with fixed and dynamic work
assignment. On new prompts, dynamic assignment recovered 29 lost
comparisons and lost 30 that had passed. No program passed every
control. The running engine and 35B results are unchanged.

[Check the paired tests](LAB.md#letting-workers-claim-more-rows) · [Replay Dream's forecasts](GENERATIONS.md#replaying-the-row-assignment-study)

**What the CPU learned on 28 December.** Pairing input positions
cut the time for one 4096-to-2048 matrix operation by
**29.34%** at 110 tokens in an isolated test on four real model
blocks. The selected program lost four comparisons at 72 and 301
tokens and was rejected. Learning from all 128 training examples
helped predict success, but search still found 15 of 16 local hits,
the same as grid search. No change to serving, GPU results or G2.

[Inspect the four losses](LAB.md#where-the-operator-lost) · [Measure the value of more training](GENERATIONS.md#how-to-replay-the-v386-learning-curve)

**New offline Dream replay.** For two 55-token prompts the fixed
CPU program reduced output projection time by 52.10% and 45.94%
versus the original. Against the previous optimized implementation
it saved 5.41% in one order and **lost 3.95%** in the other.
The release stays unchanged. On new tasks the trained rule found
12 of 16 local hits, tying grid search. Random search averaged
56.70%. These figures describe a four-block CPU experiment.

[Replay the measurements](GENERATIONS.md#how-to-verify-the-v376-cpu-study) · [See the CPU results](LAB.md#frozen-projection-decisions)

**Held-out CPU results on 28 December.** In two isolated Q8 projections
from a four-block 35B excerpt, the selected programs saved a median
25.39% and 30.36% against the faster control. They lost 5 of 64 and
1 of 48 comparisons. Both stopped. In the separate budgeted search
replay, Dream found a passing operator in 16 of 16 tasks but tied two
simpler searches on one shape. No new serving rate, GPU result or G2.

[Read the forward test](LAB.md#independent-forward-test) · [Check the learning curve](LAB.md#did-extra-calibration-help)

**Local CPU research on 28 December.** The two new CPU paths together
cut median time to the last first token by **13.00%** for two
55-token prompts and engine time by **11.61%**, relative to the
earlier M path. The bundle passed 17/18 comparisons for that pair,
3/6 with four clients and 86/96 overall. One missed deadline
suffices to veto a change. These measurements cover four model
blocks and the full output head on two CPU threads. The linked
results include real CPU timings and separate search replays.
The serving settings stayed unchanged.

[View the engine measurements](LAB.md#2026-12-28--combining-dense-and-expert-projections)
· [Compare Dream with simpler searches](LAB.md#does-conditioning-on-expert-load-improve-search)

#### 28 December 2026 · Why the 55-token pair still needs work

**Did the 55-token pair get faster?** In a [two-worker CPU test](LAB.md#2026-12-28--from-dense-integer-arithmetic-to-first-tokens),
both requests reached their first token sooner in every primary comparison.
The later token arrived **8.55% earlier** in the median paired result.
The full engine interval fell **7.62%**. The test used four original
35B blocks, the complete output layer and two generated tokens per
request. One comparison lost on completion time. Across all workloads
77/96 primary comparisons passed, including only 3/6 with 16 mixed
requests. The new code stays in the lab.

Dream [profiled every graph operation](LAB.md#2026-12-28--what-else-runs-before-the-first-token),
generated eight SIMD programs for the largest dense operation and
selected one after checking every output. The isolated 55-token
pair operation took 29.41% less time. The [learning study](LAB.md#does-the-learner-use-additional-data)
compares its CPU decisions with simpler searches on twelve new widths.
The A6000 results below are unchanged.

**Did the new CPU kernel improve both requests?** On [four original
model blocks](LAB.md#2026-12-28--from-one-matrix-to-two-replies),
the later first token arrived 12.30% earlier in the median paired
comparison with instrumented GGML. Against the previous grouped
kernel it arrived 1.39% later. Only 8 of 24 comparisons with that
predecessor improved every measured deadline. IronMule rejected the
change. These local measurements do not establish A6000 performance.

**What changed locally?** Dream can [replay a study after an interrupted write](LAB.md#2026-12-28--packet-reuse-and-restart).
Reading 61 pieces of evidence took 114 ms instead of 7.03 s on the
test CPU. This saves research time. The separate experiment on the
55-token pair did not establish that memory reuse explains the slowdown.
The last qualified GPU performance figures and G2 decision are unchanged.

**Latest A6000 check.** The [isolated startup test](LAB.md#2026-12-27--cuda-startup-and-journal-recovery)
stopped at CUDA initialization, before the first kernel. No speed,
accuracy or G2 result came from this test. The gate kept the existing
champion. The vLLM comparison for 35B remains open.

**What happened with native CPU inputs?** For [the two 55-token requests](LAB.md#2026-12-27--native-q8-expert-projections)
the new program cut time for a single CPU matrix projection by a
median 29.49% relative to the earlier grouped kernel. It won every
individual check in only 13 of 24 cases. The new selector tied a fixed
choice on unseen lengths and cost more. Neither is active. There is
no new A6000 throughput result or matching vLLM run.

**Did more training help?** On [24 new CPU workloads](LAB.md#2026-12-27--output-rows-in-parallel),
Dream found a strictly faster implementation on 23 within two tries.
A simple rule found one on all 24. The learned policy stays off. On
the 55+55 subset a new SIMD kernel cut time for a small matrix slice
by 67.75% in the median, with one individual loss in 24 cases.
This isolated CPU result gives no new HTTP, A6000 or vLLM comparison.

**What did Dream generate next?** A [new way to read Q4 scales](LAB.md#2026-12-27--reading-q4-scales-together)
reduces five global load instructions to one in a compiled A6000
loop. It matched the CPU reference. Only a device trial can establish
the effect on waiting time and throughput.

**Did the new kernels run on the A6000?** The [isolated study](LAB.md#2026-12-27--a-stopped-device-study)
stopped during rental checks, before dispatch. Two CPU reference
implementations agreed on 303,104 value pairs. There is no new GPU
timing, serving record or G2. Dream keeps this separate from speed
and quality feedback.

**What changed on the A6000 path?** An [offline CUDA experiment](LAB.md#2026-12-27--packed-weights-in-the-matrix-loop)
keeps four-bit weights packed until the warp consumes them. The
compiled loop has four matrix load instructions where the control
has eight. The host arithmetic check matched the reference. GPU
latency, tokens per second and G2 qualification remain open.

**What actually helped the 55-token pair in the lab?** On an AMD EPYC
core, an [isolated CPU calculation](LAB.md#2026-12-27--which-work-disappears-on-the-cpu)
took 33.06% less time at the median after changing the integer reduction
and the way it reads quantization scales. The test used Q4_K weight
strips and synthetic inputs. [Pairing](LAB.md#2026-12-27--sharing-an-expert-across-two-tiles)
alone gave inconsistent results. No new GPU timing or serving gain follows.

**Can the full diagnostic library load?** An [isolated check](LAB.md#2026-12-27--loading-the-complete-observer)
linked all 150 units. The loader resolved seven functions with a CUDA
driver stub. No GPU ran. The next open question is which values the
A6000 actually sees during a 55-token pair.

**Can the lab follow one expert route?** An [offline CUDA build](LAB.md#2026-12-27--one-route-through-both-projections)
can record the selected weights, inputs, group sums and output after
both projections. The same reader passed four isolated CPU cases.
This checks a [rounding risk](LAB.md#2026-12-27--following-an-expert-route)
before device testing. No new GPU timing or 35B generation is claimed.

**Where is time spent on two 55-token prompts?** In twelve archived
A6000 prefill windows, the Q4 and Q5 expert matrix kernels took
45.66% of the recorded span. Their DS4 input conversions took 0.65%.
[The numerical check](LAB.md#2026-12-27--ds4-zero-groups)
built three guarded CUDA functions offline. A CPU simulation matched
the expected bytes. GPU correctness, serving speed and G2 remain open.
The separate [CPU repair](LAB.md#2026-12-27--quantization-and-output-placement)
also remains experimental.

On the RTX A6000 the [archived 55+55 timings](LAB.md#2026-12-27--expert-selection-and-matrix-time)
attribute 45.66% of marked device time to the Q4 and Q5 matrix
kernels of the 39 full expert projections. The [event audit](LAB.md#2026-12-27--checking-the-source-of-launch-events)
explains why these timings cannot be paired with the CPU routes.
G2 remains open.

**Can the profiler miss a launch detail?** In a CPU simulation, moving
driver events between kernels preserved every launch count and the
earlier summaries. The [new check](LAB.md#2026-12-27--profiler-loss-and-launch-identity)
caught the changes in both prefill and decode. The historical GPU
traces still cannot establish that every event reached the profiler.

**Can the dense reduction step be skipped?** The archived A6000 run spent
7.10% of marked 55+55 prefill time on Q8_0 reductions. A
[CPU reconstruction](LAB.md#2026-12-27--dense-stream-k-reductions)
found a contribution to valid output in all 307 such calls per pair.
An inactive block is insufficient evidence to delete a whole call.
There is no new GPU speed or G2 claim.

**Where does the 55-token pair spend its time?** In twelve archived
A6000 prefill windows for two simultaneous 55-token prompts, measured
quantized matrix kernels and their Q8 fixup took 67.46% of marked time.
The tracked row and copy kernels took 1.14%. A separate
[CPU cache experiment](LAB.md#2026-12-27--hybrid-cache-restoration)
found a repeatable placement change after interrupted planning.
The isolated correction has no measured serving gain or G2 approval.

**Can the right group sizes hide a wrong request?** Yes. In a simulated
2+14 workload, substituting a retired sequence ID left all four group sizes
unchanged. [The new host check](LAB.md#2026-12-27--sequence-identity-through-the-last-token)
caught it before profiling. This exercise used artificial responses and
provides no new 35B score or deployment approval.

**Why can seven requests take different amounts of time?** In two
archived A6000 traces, one decode step for seven active requests took
20.57 and 20.48 ms in one group. A later step with seven requests in
four groups took 50.89 and 51.95 ms. The arrivals and request progress
differed. [The archive analysis](LAB.md#2026-12-27--decode-groups-and-empty-slots)
explains the kernel order. It establishes no speedup or first-token gain.

**Can six runs agree and still miss work?** Yes. Removing the same
ordinary launch and its kernel from all six synthetic runs left the
previous comparison intact. The [new coverage check](LAB.md#2026-12-27--missing-launches-in-the-55-token-pair)
caught all six omissions using the archived 110-row prompt order.
This checks measurement integrity. There is no new GPU timing.

**Can we tell which experts made a request slow?** The A6000 archive
lacks the link between each kernel time and its expert choices. A new
[diagnostic library](LAB.md#2026-12-27--checking-the-observer-itself)
now builds and loads offline with a driver stub. The lab checks caught
swapped 110-row inputs and a simulated delay outside the timed kernel.
Testing on the GPU is still pending. There is no new G2 or speed result.

**How well do isolated kernels represent a real pair?** At 110 prompt
rows the older synthetic tests exercised 8, 55 or 84 experts. A separate
four-block CPU trace on two 55-token requests used 126, 138 and 132.
The target GPU routes are still unknown. On seven held-out RTX A6000
panels, the new timing model missed relative cost by 21.07 and 21.16
percentage points at 110 rows. Counting active tiles alone gave smaller
errors. Dream rejected the forecast and built [new CPU input checks](LAB.md#2026-12-27--expert-routing-and-synthetic-control-times).
This work measured no change in HTTP speed.

**Archived A6000 timings.** In twelve 110-row prompt calls, Q4_K matrix
kernels used 30.28% of marked time. Q8_0 matrix kernels used 14.70%,
plus 7.10% in separate Stream-K reductions. A small CPU model correctly
ranked the remaining Q8_0 versus Q5_K matrix cost at ten of eleven
input widths. It missed every 110-row call. The [full diagnosis](LAB.md#2026-12-27--archived-cpu-and-gpu-costs)
keeps the search paused. No new GPU run, service promotion or G2.

**vLLM** · The kernel trace does not measure HTTP throughput. There is
no matched vLLM result for this 35B service. Other workloads are listed
in the [service profiles](INFERENCE_PROFILE.md).

#### 27 December 2026 · Two optimizations on the same pair

**CPU evidence only.** On four original 35B blocks, grouped experts
and a narrow output projection together passed all eight timing checks
in 7 of 12 comparisons. Grouped experts alone passed 8. On one 55-token
pair the two operations saved 45.47 ms but the later first token arrived
84.84 ms later. A control check also found a delay before the output
projection ran. Dream paused the search and rejected a length-only
predictor after it lost to uniform search on held-out lengths.
[All pairs, controls and learning results](LAB.md#2026-12-27--two-optimizations-on-the-same-pair)
are archived. The live path is unchanged. G2 remains open.

**vLLM** · No like-for-like A6000 measurement here. See the separate
[service profiles](INFERENCE_PROFILE.md) for other configurations.

#### 27 December 2026 · Smaller activation panels

Dream profiled two simultaneous prompts on a **four-block CPU excerpt**,
generated a smaller Q8_0 kernel layout and checked its prediction. For
two 55-token prompts the last targeted projection took 8.59% and 17.74%
less time than the faster of two controls in each order. It regressed at
61 and 64 tokens. IronMule rejected the change. [All 20 comparisons](LAB.md#2026-12-27--smaller-activation-panels)
include packing. These timings cover one operation only. No new service
throughput, first-token improvement or G2 is established.

**vLLM** · No matched run exists for this experiment. [Service comparisons](INFERENCE_PROFILE.md)
remain separate from CPU measurements.

#### 27 December 2026 · Sharing expert weights across two prompts

**CPU experiment only.** On four real blocks and the output layer, sharing
unpacked weights across routed activations cut time in six matrix operations
by a median 61.31% against the faster control. On fresh pairs, time to the
later first token fell by a median 8.70% over ten comparisons. All four
55-token comparisons improved, with savings ranging from 0.72% to 22.14%.
Two comparisons at other lengths regressed. The candidate stays out of
the service. [Timings and failed cases](LAB.md#2026-12-27--sharing-expert-weights)
cover both orders and both controls.

**vLLM** · The CPU measurements include instrumentation. There is no matched
vLLM comparison or new A6000 service result. The two CUDA variants compiled
offline. Neither has run on a GPU. G2 remains open.

#### 27 December 2026 · Does a faster output layer help a delayed pair?

On a **four-block CPU excerpt**, Dream cut the time for a single output
projection on two 55-token prompts by 47.52% and 61.08% against the
faster control in each order. The whole pair still lost 4.80 ms in one
order. At 7+9, even removing every changed projection between arrival
and the first token would have left both target requests behind.
In a new 7+9 experiment, changing only earlier projections lowered both
target TTFTs in every comparison but delayed other jobs. No mask passed.
The serving path is unchanged. [Evidence and limitations](LAB.md#2026-12-27--output-projection-by-width).

**vLLM comparison** · No matched vLLM run exists for this CPU excerpt or
the A6000 35B service. The [A100 comparison](INFERENCE_PROFILE.md#vllm)
covers Qwen3-32B with different quantizations. No new GPU or G2 result.

#### 26 December 2026 · Can faster matrix operations fix delayed requests?

Dream generated and tested two CPU implementations for the 55-token pair.
Preparing inputs once cut the median time for an isolated matrix projection
from 37.79 to 28.66 ms. Neither implementation passed the complete timing
checks on a four-block excerpt of Qwen3.5-35B-A3B Q4_K_M. The original
remains active. In five of six delayed comparisons for the second
implementation, at least one request had already waited longer for its
first token before the optimized work started. [All timings](LAB.md#2026-12-26--inside-the-delayed-pair)
and [request path](INFERENCE_PROFILE.md).

**vLLM comparison** · No matched vLLM result is available for this CPU
excerpt or for the A6000 35B service. The [historical A100 comparison](INFERENCE_PROFILE.md#vllm)
uses Qwen3-32B and different weight formats. No new GPU result or G2.

#### 26 December 2026 · Which requests benefit from going first?

Dream rejected a change to the order in which six requests joined ten already running. In a four-block CPU experiment, the 26-token prompt received its first token 676 ms earlier, while the two 55-token prompts waited about 837 ms longer. The full wave showed no clear improvement. The next proposal targets work inside the paired prefill. [Measurements and limits](LAB.md#2026-12-26--who-waits-after-a-delayed-admission)

**vLLM comparison.** This isolated CPU experiment provides no matched vLLM throughput or A6000 G2 result.

#### 26 December 2026 · Should Dream switch settings as load changes?

On archived Qwen3.5-35B measurements from eight RTX A6000 cards, a fixed setting beat the new adaptive search on average under both search budgets. Nine apparent reversals between workloads disappeared when we required each setting's two measurements to lie entirely ahead of the other setting's two measurements. Dream retained the veto and proposed an order-controlled follow-up. [Reproducible comparison](LAB.md#2026-12-26--load-switching-and-measurement-order)

**vLLM comparison.** This replay adds no new service throughput, G2 result or matched vLLM run.

#### 26 December 2026 · Does Dream make better choices?

Dream now checks what each decision costs as well as how far its forecast misses. With fresh inputs on four CPU blocks of Qwen3.5-35B, the decision rule identified a busiest layer on **10 of 10 inputs**. A fixed choice of the first layer also scored 10. Only one request pair separated the decision rule from the forecast rule. This leaves adaptive selection unproven. [Results and equal observation budgets](LAB.md#2026-12-26--testing-the-decision-objective)

The Q5_K test programs compiled for SM86 and passed their host checks. Device execution and a G2 service result remain open.

**vLLM comparison.** No new paired service run. Layer occupancy supplies no throughput or latency estimate for either engine.

#### 26 December 2026 · How accurately can Dream choose a GPU experiment?

IronMule isolated a scheduling change for a Q5_K matrix operation that occupied 15.6% to 18.3% of kernel time on three prompt sizes in an earlier 35B trace. The new host dispatch passed offline checks. On fresh inputs a CPU excerpt of the 35B model let Dream predict active blocks more accurately. It picked the busiest layer in **8 of 10 cases**, behind the simpler tuner's **9 of 10**. The rule stays disabled. [Controls, ablations and remaining GPU checks](LAB.md#2026-12-26--direct-tiles-in-a-q5_k-projection)

**vLLM comparison.** No matched vLLM run or new service measurement. The last A6000 G1 veto still stands. The time share above is a measurement of existing work, with no speedup established.

#### 26 December 2026 · What did Dream learn about prompt processing?

IronMule generated and compiled two ways to divide a frequently used CPU matrix operation. On Qwen3.5-0.8B all checked output values matched. **Dream and the classical tuner for each input size made identical choices.** Each strategy preserved first-token and full-response compute time against both controls in only one of eight held cases. IronMule recorded the failures and kept the original path. [Experiment, forecasts and limits](LAB.md#2026-12-26--testing-the-work-inside-a-prompt)

**vLLM comparison.** No paired vLLM benchmark or new 35B service run. The A6000 veto still stands.

#### 26 December 2026 · Can the worker recover a missed pair?

With a real command pipe and asynchronous receiver, IronMule recovered four of four deliberately late pairs of 149-token requests on Qwen3.5-0.8B CPU. **The first request waited longer in all four cases.** In eight held 55+26 cases, the short request was already admitted when the long prompt began. The lab policies remain disabled. [Trace and controls](LAB.md#2026-12-26--when-the-second-command-is-ready)

**vLLM comparison.** This is a worker study without a matched vLLM run. It adds no new 35B service result. The A6000 G1 veto still stands.

#### 26 December 2026 · Does sharing prompt work reduce waiting?

In a CPU study on Qwen3.5-0.8B, Dream tested whether two requests could compute their common prompt once. The chosen policy preserved every greedy answer. **Only one of four held comparisons avoided all individual slowdowns.** Dream beat random choice on this small menu, tied a load-specific tuner and lost to a simpler pooled tuner. [Measurements and limitations](LAB.md#2026-12-26--sharing-work-before-the-first-token)

The two-client 35B veto involved two separately processed 149-token prompts. This experiment targets existing pairs of 26 or 55 tokens. G2 remains unqualified.

**vLLM comparison.** No matched vLLM measurement exists for this study. It establishes no speed advantage over vLLM.

#### 26 December 2026 · Could faster token selection fix the wait?

On Qwen3.5-0.8B on CPU, Dream cut 47 individual logit reads to five or six batch reads. **All 16 requests already had their first token** before that change. Even a free selection step would have saved at most 0.063% in output rate terms in the eight stock runs, holding every other cost fixed. The learned policy tied a fixed choice and failed the full worker comparison. [Experiment and limitations](LAB.md#2026-12-26--what-can-a-faster-reader-change)

**vLLM comparison.** This CPU experiment has no matched vLLM run. There is no new 35B result or G2 release.

#### 26 December 2026 · Does learning from wins help choose a second check?

In an offline replay of 17 three-way A6000 comparisons, Dream picked the least regressed option on its first try in **13 of 17** cases. Training on rejected variants alone found 8. Promoting the strongest first measurement found 15. All candidates had failed the original Watcher. The new ranking remains disabled. [Methods, matched budgets and limitations](LAB.md#2026-12-26--which-candidate-deserves-another-measurement)

For future Live-Y trials, IronMule now checks the variation between controls before carrying a warning into a new setting. **No new G2** has qualified.

**vLLM comparison.** These 35B service trials used local G1 controls. There is no matched vLLM result for this change.

#### 26 December 2026 · Did the change happen early enough to explain the gain?

Dream now checks when a candidate first changes execution. In a 7+9 training example, the worker finished 44 ms ahead of one control but had already gained 1,004 ms **before** the change. It lost 960 ms afterwards. The [CPU study](LAB.md#2026-12-26--did-the-intervention-precede-the-gain) verified 640 answers on Qwen3.5-0.8B. At two trials per held block, Dream matched grid and coordinate search. No candidate passed both controls on a held block. No serving change or new 35B record.

**vLLM comparison.** This experiment has no paired vLLM run. The existing A6000 G1 veto stands.

#### 26 December 2026 · Does an earlier first token predict an earlier finish?

Dream tested a shared timing signal on two groups of 16 requests with 55 and 26 prompt tokens. It missed one of eight held comparisons. The rule stays disabled. All 256 HTTP streams and 256 matched worker outputs reproduced the serial answers on **Qwen3.5-0.8B on CPU**. The [controlled replay](LAB.md#2026-12-26--can-one-clock-predict-the-end-of-a-mixed-wave) changes no 35B record or Watcher decision.

**vLLM comparison.** No matched vLLM run exists for this experiment. There is no new G2.

#### 26 December 2026 · Where do mixed requests lose time?

In 46 of 48 archived 35B attempts, even removing the final 55/26 pair's wait could not resolve the mixed losses. The first 16 requests need attention. Dream's forecast improved but selected the same diagnostic as a fixed grid. The new ranking stays disabled. [See the mixed-clock analysis and separate CPU intervention](LAB.md#2026-12-26--which-mixed-intervals-must-move-together). No new GPU run or G2.

**vLLM comparison.** No matched vLLM measurement exists for this replay.

#### 26 December 2026 · Does a better forecast improve the next choice?

On four held-out A6000 cards, Dream cut forecast error by **31%** for its own choices at four probes. Those choices still fell further behind the best measured setting than uniform random, grid or coordinate search. The new ranking stays disabled. A training-only check now flags reordered searches that open the same settings. [See the 35B archive replay and HTTP vetoes](LAB.md#2026-12-26--which-decisions-did-dream-get-wrong). No new GPU timing or G2.

**vLLM comparison.** This replay contains no paired vLLM service run. It cannot establish a relative speedup.

#### 26 December 2026 · Can Dream detect a wrong CUDA path?

A kernel name cannot show which width each block used. IronMule now has four separate diagnostic builds for that check. In a CPU simulation the full check detected **12 of 12 injected faults**. Counting widths alone found four. Dream's learned shortcut found only three, so it remains blocked. [See the independent replay and limits](LAB.md#2026-12-26--which-path-did-each-block-take). **No new GPU timing or G2.**

**vLLM comparison.** No matched 35B service run is available on this A6000 workload.

#### 26 December 2026 · Can Dream tell when a CUDA change might help?

Dream generated four CUDA variants for the geometry of two 149-token requests. They compiled for the RTX A6000 architecture. In a separate four-block CPU check, Dream's estimate held for three ordinary copy pairs and missed on all three repetitive pairs. With six observations it chose exactly the same layers as a tuner starting from scratch. IronMule blocked reuse of this prior. [See the controls, replay and limits](LAB.md#2026-12-26--which-projection-tiles-can-use-eight-columns). **No new GPU timing or G2.**

**vLLM comparison.** There is no matched 35B vLLM result on this A6000 workload.

#### 26 December 2026 · Does splitting 55 tokens preserve the result?

Dream located the first observed difference in the first block's expert down projection on a four-block CPU excerpt. The learned rule predicted changes in the CPU calculation better than a pooled estimate in **seven of eight comparisons**. One copy prompt lost, so Dream blocked transfer to individual requests. None of the eight settings preserved the original unsplit path across the panel. [See the single-layer interventions and equal-budget comparison](LAB.md#2026-12-26--where-does-splitting-a-prompt-change-the-result). **G2 remains open.**

**vLLM comparison.** The archived A6000 profiles have no matched vLLM run. This CPU diagnosis adds no new 35B service timing.

#### 26 December 2026 · When do two changes work together?

On four original 35B blocks on CPU, Dream combined per-request expert grouping with a change to the last router calculation. Both were needed to match every recorded stage in **12 of 12 pairs** when the reference used the same prompt splits. Dream tied grid search at equal probe counts. Against the full, unsplit 55/26 reference, **zero of four pairs matched**. [See the ablations and prediction check](LAB.md#2026-12-26--can-two-independent-changes-restore-the-serial-path). G2 remains open.

**vLLM comparison.** This CPU experiment measures numerical agreement. No matched vLLM run or new throughput result is available.

#### 26 December 2026 · Why did six distributions change?

On four original 35B blocks on CPU, asking for one or two output rows changed the expert routing scores in the last block. Six of 16 comparisons showed a different output distribution. The other ten concealed internal differences. Dream tested its prediction on fresh inputs and rejected the rule it had learned. Grid search found more affected cases at the same probe count. [See the controls and prediction errors](LAB.md#2026-12-26--does-the-number-of-output-rows-matter). **No serving change or G2.**

**vLLM comparison.** This CPU diagnosis adds no matched vLLM result or new 35B throughput measurement.

#### 26 December 2026 · Can expert grouping preserve both requests?

Dream used previous failures to select a CPU rule that separates work only when two requests call for different arithmetic. On four original 35B blocks, swapping the companion no longer changed the observed values in eight fresh pairs. Six pairs still differed from the serial control during prompt processing. [The study](LAB.md#2026-12-26--can-counting-experts-by-request-recover-serial-arithmetic) explains the 55/26 split, search budget and veto. **No serving change or G2.**

**vLLM comparison.** There is no matched vLLM measurement or new 35B throughput result.

#### 26 December 2026 · Why can a second prompt change the first result?

On four original 35B blocks on CPU, the number of tokens choosing an expert changed which arithmetic ran. A rule fitted on one copy pair located all 136 affected positions in three other comparisons, including a split 55/26 pair. Removing the effect still changed results against the serial reference. Dream kept the [failed controls and search comparison](LAB.md#2026-12-26--which-prefill-operation-changes-the-first-request). Grid search matched the transferred rule. **No serving change or G2.**

**vLLM comparison.** This CPU diagnosis adds no matched vLLM run or 35B throughput measurement.

#### 26 December 2026 · How much expert work can two requests share?

On a CPU replay of the first four original 35B blocks, the 55/26 pair shared 21 of 128 expert slots. Two copy requests shared 100. Only three of the 21 matches in mixed traffic occurred at the same rank. Dream rejected a timing study after an intermediate output check failed. The [four-block study](LAB.md#2026-12-26--which-experts-actually-overlap-in-a-two-token-decode) explains the correction and a remaining numerical difference when the second prompt changes. **G2 remains open.**

**vLLM comparison.** No matched vLLM run or new 35B service measurement. The ranks above were observed on CPU.

#### 26 December 2026 · Did learning change which bottlenecks Dream found?

**No added search advantage over raw Q4 timing.** Dream predicted Q5 timing differences best in 11 comparisons from one archived A6000 run. With four probes it chose exactly the same positions as sorting by Q4 time. It retired the extra selection rule. [Forecasts, equal inspection budgets and kernel checks](LAB.md#2026-12-26--when-a-better-estimate-buys-the-same-four-probes) show what passed on CPU. The two new CUDA kernels compiled and still need device tests. **G2 remains open.**

**vLLM comparison.** No matched vLLM measurement or new 35B throughput result.

#### 26 December 2026 · Can Dream predict the next expert kernel?

Dream used the difference in Q4_K time to predict the next Q5_K time difference on the archived 35B trace. It beat 13 comparison rules in both 2+14 waves. There was one A6000 and no new service run. The [expert checks](LAB.md#2026-12-26--paired-expert-predictions-and-address-checks) cover CPU arithmetic and four linked CUDA programs. The programs still need device tests. **G2 remains open.**

**vLLM comparison.** The trace has no matched vLLM control. These prediction errors do not measure a throughput gain.

#### 26 December 2026 · Can shorter prompts go first safely?

**No new G2.** On Qwen3.5-0.8B on CPU, processing the 26-token input first gave it an earlier first output in all eight cases. It delayed the 55-token request every time. Splitting two equal prompts passed only three of six cases. The [controlled worker study](LAB.md#2026-12-26--holding-worker-admission-fixed) also describes a separate A6000 finding. Four CUDA builds target an expert kernel seen in the archived 35B trace. Device speed and correctness remain untested.

**vLLM comparison.** There is no matched vLLM measurement for either experiment. The previous A6000 service numbers stand.

#### 26 December 2026 · Which request waits?

In a local **Qwen3.5-0.8B CPU** test, the 26-token request entered the queue first in 10 of 16 mixed pairs. The 55-token request still produced the first text in all 16. The shorter request finished first every time. Only three of eight comparisons kept the same path across all four runs. See the [request timeline and measurement limits](LAB.md#2026-12-26--two-http-streams-from-arrival-to-completion). This diagnostic adds no new 35B result, G2 or matched vLLM comparison.

#### 26 December 2026 · Do later first tokens mean later answers?

In 41 of 42 archived G1 comparisons, the 26-token request in a 55/26 pair started producing text later than both controls. It still finished earlier than both in 21 of those cases. Dream now checks how well the first token predicts completion. [Matched A6000 requests](LAB.md#2026-12-26--first-content-and-stream-completion) explain why the last G1 veto still stands. This retrospective analysis adds no new GPU result or vLLM comparison.

#### 26 December 2026 · Did the 32-row loop help the full model?

**No consistent gain.** The new loop produced answers directly on Qwen3.5-0.8B on CPU. All 480 responses across three processes passed. The candidate finished ahead of both original controls in 6 of 16 comparisons and passed every timing condition only once. Each original also passed once when scored as the candidate. IronMule kept the original. [Direct CPU test and separate A6000 analysis](LAB.md#2026-12-26--direct-state-update-and-paired-prompt-cost)

**vLLM comparison.** No matched run for this CPU test. The previous A6000 35B result is unchanged. No new G2.

#### 26 December 2026 · Can a smaller state update save work?

On Qwen3.5-0.8B on CPU, a generated 32-row loop used **6.90% less median thread time** in an isolated Gated Delta Net comparison. It matched every tested state and output byte. The original implementation still produced the responses. Dream did not beat all simpler search rules at equal budgets. [The ablation](LAB.md#2026-12-26--gated-delta-net-and-search-cost) shows both comparisons. No serving change or new G2.

**vLLM comparison.** No matched vLLM measurement. The A6000 numbers in this study come from a previously recorded 35B trace. The CPU result cannot predict GPU throughput.

#### 26 December 2026 · Should two waiting prompts share a call?

**No new G2.** On Qwen3.5-0.8B on CPU, sharing a call delayed the first request in all 12 comparisons. Dream avoided the delay in all four held-out cases, tying a fixed rule that processed the two prompts separately. The [fixed-slot study](LAB.md#2026-12-26--two-cold-prompts-in-fixed-slots) explains why more accurate forecasts did not produce a serving gain.

**vLLM comparison.** No matched vLLM data for this experiment. The latest 35B result on the A6000 is unchanged.

#### 26 December 2026 · Does starting the next request earlier help?

**No new G2.** On Qwen3.5-0.8B on CPU, sharing a prompt call across two groups saved one call in all four comparisons. It also delayed the last of the first seven clients in all four. Dream and grid search both found the least costly option. That option still lost 14.42% on its worst held-out timing comparison. The [7+9 study](LAB.md#2026-12-26--sharing-the-fourth-prompt-call) covers 384 correct streamed responses.

**vLLM comparison.** This CPU test has no matched vLLM run. The latest 35B result on the A6000 remains unchanged.

#### 26 December 2026 · Where do nine followers wait?

Dream now checks the tasks before tracing a wave. In a separate local **0.8B CPU diagnostic**, all 272 HTTP answers matched the serial model exactly. For nine requests following seven, the median share of time to first content spent while other prompts were processing was 81.8% and 85.8% in the two fully traced grouped runs. [Timing breakdown and limits](LAB.md#2026-12-26--where-nine-followers-wait)

**35B and vLLM.** G2 remains unqualified. This diagnostic adds no A6000 throughput result and no matched 35B vLLM comparison.

#### 26 December 2026 · Can a change confined to the five long prompts rescue a trial?

**No new G2.** Across 52 archived attempts, 47 needed changes to both the first mixed wave and the copy workload. If only the timings of the five 55-token requests changed, every attempt would still fail at least one check. A shared kernel could affect several requests at once. The initial queue depth alone also failed to predict lost pairs reliably on other cards. [Study and limits](LAB.md#2026-12-26--which-clocks-must-change)

Dream also checked its predictions in 152 local CPU waves with a separate 0.8B model. It kept all 1,172 answers, including 684 errors. The mixed tasks scored 488/552. Every short digit-copy probe failed the answer check (490 truncated and 130 malformed). Dream cannot infer an output-length effect from these probes.

**vLLM comparison.** The 35B numbers refer to the two G1 controls on each RTX A6000. There is no matched vLLM run for this workload.

#### 26 December 2026 · Which requests held back the 35B trials?

**No new G2.** In 104 archived A6000 comparisons, the slowest mixed response was always in the first 16 requests. Changing only the final 55/26 pair could not repair mixed latency in 49 of 52 attempts. Independent copy regressions blocked the rest. Dream now checks this constraint before suggesting the next diagnostic. The new CPU run used unchanged code to test prediction errors. [Evidence, limitations and device splits](LAB.md#2026-12-26--which-mixed-wave-needs-repair) · [Replay](GENERATIONS.md#replaying-the-control-diagnosis)

**vLLM comparison.** These archive comparisons are against two local G1 controls. No matched 35B vLLM measurement is available.

#### 26 December 2026 · Can Dream tell when a faster call will help the whole pair?

**No new G2.** Dream tried its 24-row CPU kernel only on the shorter input. All 440 responses across the experiment were correct, but the selected route passed only 9 of 40 blocks and lost throughput in 22. Its predictions failed against the faster control. Dream has no demonstrated search advantage on these ten task pairs. [Paired comparisons and search budgets](LAB.md#2026-12-26--selective-cpu-dispatch-on-new-task-pairs) · [Replay](GENERATIONS.md#replaying-selective-dispatch)

**vLLM comparison.** This local 0.8B CPU study has no matched vLLM run. It gives no new 35B performance figure.

#### 26 December 2026 · A faster CPU multiply reached the shorter request

**No new G2.** On Qwen3.5-0.8B, Dream generated and compiled a new 24-row CPU kernel. The median first prefill call took **4.14% less time for 26 tokens** and **0.40% more for 55 tokens**. Pair throughput fell in 12 of 24 blocks. All outputs matched the unmodified reference, including its wrong answer about Italy’s capital. The experiment was rejected. [Profile, controls and forecast errors](LAB.md#2026-12-26--generated-cpu-matrix-kernels-for-55-and-26-tokens) · [Reproduce the checks](GENERATIONS.md#replaying-the-native-cpu-study)

#### 26 December 2026 · Dream checked its predictions on mixed requests

**CPU experiment only. No new G2.** On Qwen3.5-0.8B all 384 replies matched. With the longer request submitted first, the median first-token change against the faster control was −32% for the shorter request and +82% for the longer one. All four variants failed. Dream improved its prediction for the short request. Coordinate search found the least-bad option more often. No method found a passing option. [Controls, ablations and equal-budget comparison](LAB.md#2026-12-26--two-ready-requests-on-separate-contexts) · [Replay](GENERATIONS.md#testing-parallel-contexts-and-forecast-selection)

#### 26 December 2026 · What Dream learned from the veto

**No new G2.** In an [isolated CPU test on Qwen3.5-0.8B](LAB.md#2026-12-26--testing-the-first-empty-worker-take), a bounded retry grouped all eight pairs at 0 and 1 ms requested delay. The first request waited longer in all eight. Five lost throughput. All 108 answers passed, and the retry was rejected. This CPU result does not measure 35B performance.

Dream also [rejected a new way to rank candidates](LAB.md#2026-12-26--rejecting-an-unreliable-ranking-change) before testing it on the comparison cards. In the archived four-setting search, that ranker would have picked the best setting in 1 of 9 blocks. The retained method picked it in 4 of 9, tied with grid search. [Reproduce both checks](GENERATIONS.md#testing-a-second-take-and-a-new-ranking-model)

#### 26 December 2026 · Two-client latency stopped the new 35B trial

**G1 failed local qualification. No G2 ran.** All 636 answers passed. Mixed throughput reached **88.19 / 99.24 output tokens/s** against the faster original control at **81.86 / 80.86**. With two clients in the first order, first-token p95 rose **3.54%** and end-to-end p95 rose **1.96%**. The Watcher kept the original. The isolated CUDA results do not count as HTTP gains.

Dream can now trace both losses to the same pair of requests and check that pattern on other cards. Across 21 studies, two cards showed it. A fixed queue delay would have misclassified real examples. [Measurements and counterexample](LAB.md#2026-12-26--g1-veto-at-two-clients) · [Replay the diagnosis and search comparison](GENERATIONS.md#learning-from-g1-and-checking-search-errors)

#### 26 December 2026 · Learning from two comparable vetoes

IronMule can now use both control runs in both orders to flag a risky setting for the next mixed-load search. The rule also checks copy throughput at two and four clients. In a retrospective check of five earlier 35B studies it would have left every third choice unchanged. [Build checks and limits](LAB.md#2026-12-26--learning-from-matched-service-vetoes) describe the evidence. **G1 remains the last qualified generation.** The new combined path has no 35B service result or matched vLLM comparison.

#### 26 December 2026 · Testing what Dream learned

On archived 35B measurements from three RTX A6000 cards held out from training, Dream reduced mean absolute log prediction error by **32.0%** against repeating the first measurements on the same settings. With four settings per search it found the best repeat in **4 of 9** blocks, tied with grid search. Coordinate descent found it in 3 of 9. Uniform random search averaged 31.1%. The tie with grid search persisted under equal recorded measurement time limits.

**No new G2 qualified.** One of Dream's nine choices matched a previously tested HTTP plan. The Watcher vetoed it. The other eight lack a matching service measurement in their block. This CPU replay establishes no serving speedup or vLLM result. [Learning comparison](LAB.md#2026-12-26--dream-prediction-and-selection-on-archived-35b-runs) · [Reproduce locally](GENERATIONS.md#checking-dreams-predictions)

#### 26 December 2026 · Two CUDA kernels passed the isolated tests

On one RTX A6000, the new J8 kernel beat both controls in **198/198** comparisons. The J16 follow-up passed **18/18** on the same GPU. Median kernel time fell by **16.40%** and **0.56%** respectively against the faster control in each comparison. [Measurements and limitations](LAB.md#2026-12-26--two-isolated-kernels-on-one-rtx-a6000)

**G1 remains the last qualified configuration.** These tests used fixed inputs without loading the model. The last qualified G1 delivered **102.27 / 105.50 mixed output tokens/s** in the two orders on an earlier card. The effect of the new kernels on first-token time and throughput is unknown. No matched vLLM result is available.

#### 23 December 2026 · Mixed requests with 26 and 55 tokens

**G1 remains the last qualified configuration.** In an [isolated RTX A6000 test](LAB.md#2026-12-23--the-paired-prefix-j8-veto-on-rtx-a6000), the candidate beat both controls in 194 of 198 comparisons. The four losses ruled it out. Two occurred on the 29 rows left after processing the first 26 tokens of each prompt together.

At that point the [follow-up](LAB.md#2026-12-23--j16-after-the-live-y-screen) had only local build and CPU test evidence.

#### 22 December 2026 · A second queue check before sending work

**G1 is still the qualified configuration.** On this A6000 it reached **102.27 / 105.50 output tokens/s** for 18 mixed requests, versus 89.62 / 86.34 for the faster original control. Copy throughput reached **392.75 / 390.31 tokens/s** versus 361.42 / 360.61. Both test orders together across G1 and three proposed successors returned 2,544 correct answers.

Checking the queue again without waiting let the three successors form **138 of 144** possible pairs at four and eight copy clients. The better-paired G1 control in each comparison formed **122** in total. Starting the 26-token prompt first reduced the median wait in all six 55/26 comparisons. The longer prompt waited more, and the maximum rose in five. The best mixed-throughput candidate across both orders gained 3.46% / 6.47% over G1 and lost 0.72% in each two-client copy test. **No G2 qualified.**

**vLLM comparison.** There is no matched 35B run on this GPU. [HTTP results](../lab/portable_gpu/results/rtx-a6000-before-35b-20261222.json) · [Queue counts and follow-up CPU experiment](KERNEL_PROFILE.md#checking-the-queue-before-sending-work)

#### 22 December 2026 · When do late requests reach the worker?

**No G2 qualified.** On a fresh RTX A6000, G1 achieved **402.21 / 404.03 tokens/s** on copy tasks versus 371.77 / 373.23 for the faster original control. Mixed throughput reached **108.39 / 109.22** versus 90.75 / 90.21. All 2,544 HTTP answers passed.

The second successor gained **2.00% / 3.01%** on mixed throughput against fresh G1. Its median time to first token rose **7.99%** in the second order. The new queue notification missed the first arrivals in all six 16-client mixed comparisons. All three plans improved the median for the 55- and 26-token pair in both orders. None held its maximum in both.

**No matched vLLM run** is available for this configuration. [Service results](../lab/portable_gpu/results/rtx-a6000-wake-35b-20261222.json) · [Isolated tests and queue timing](KERNEL_PROFILE.md#notification-before-the-first-response)

#### 22 December 2026 · Shorter waits for the 26-token request

**G1 remains the last qualified generation.** The controller tried three plans for the final 55- and 26-token prompts. All 2,544 HTTP answers passed. Each plan reduced the pair's median time to first token (TTFT) in both orders. Only the first also held the maximum in both. The 26-token request started in **33.09 / 33.16 ms** instead of 66.25 / 67.53 ms. The 55-token request waited longer, **66.11 / 66.31 ms** instead of 41.17 / 42.29 ms. Mixed throughput fell in one order and two-client throughput fell in both. **No G2 qualified.**

| Workload | Fresh G1 tokens/s | Faster original control | G1 gain |
| --- | ---: | ---: | ---: |
| Copy, all loads | 412.02 / 415.39 | 376.83 / 378.13 | +9.34% / +9.86% |
| Copy, 2 clients | 230.62 / 230.87 | 218.54 / 218.92 | +5.53% / +5.46% |
| Copy, 4 clients | 313.78 / 321.51 | 293.66 / 297.38 | +6.85% / +8.11% |
| Mixed tasks | 112.93 / 108.26 | 93.30 / 93.82 | +21.04% / +15.39% |

Values follow A/B/AA and B/A/AA order. **No matched vLLM run** exists for this 35B model, quantization, GPU and workload. [HTTP results](../lab/portable_gpu/results/rtx-a6000-short-35b-20261222.json) · [Isolated CUDA checks](../lab/portable_gpu/results/rtx-a6000-short-20261222.json) · [How the controller chose](KERNEL_PROFILE.md#shorter-prompts-in-the-last-mixed-pair)

#### 22 December 2026 · Two more decode kernels tested in isolation

**G1 remains the last qualified generation.** All six 35B successors below lost throughput with two clients in at least one measurement order. IronMule used the earlier GPU profile to target a dense Q8 decode kernel. In [isolated RTX A6000 tests](KERNEL_PROFILE.md#dense-decode-at-low-concurrency), both variants matched the CPU reference bit for bit. `warp-owner` beat both controls in **17/54** comparisons and `aligned-pair` in **13/54**. Neither qualified for a new 35B run. These synthetic inputs give no HTTP throughput, TTFT or vLLM comparison.

#### 22 December 2026 · Combined CUDA trial with Qwen3.5-35B-A3B

**G1 remains the last qualified generation.** On this RTX A6000 with a Xeon Gold 6342, G1 passed all checks against both original controls. All three proposed successors failed at least one check against fresh G1 controls. All **2,544 timed HTTP answers** passed the task checks.

| Workload | G1 tokens/s | Stronger original tokens/s | Gain | G1 median TTFT |
| --- | ---: | ---: | ---: | ---: |
| Copy, all loads | 371.96 / 366.91 | 339.69 / 340.37 | +9.50% / +7.80% | 220.01 / 224.03 ms |
| Copy, 2 clients | 210.39 / 208.06 | 199.03 / 199.22 | +5.70% / +4.44% | 83.73 / 85.17 ms |
| Copy, 4 clients | 291.27 / 276.81 | 268.31 / 270.50 | +8.55% / +2.34% | 143.87 / 144.27 ms |
| Mixed tasks | 96.05 / 91.44 | 84.04 / 83.16 | +14.29% / +9.96% | 202.18 / 216.49 ms |

Each pair follows the two measurement orders A/B/AA and B/A/AA. The second successor reached **383.12 / 386.25 tokens/s** on copy tasks. With mixed requests it reached **96.22 / 101.06 tokens/s**, versus **96.71 / 95.87** for its stronger G1 control. Median time to first token (TTFT) increased in both mixed comparisons. All three successors also lost throughput at two clients in both orders.

Both new kernels ran in the service trials. In [isolated tests](KERNEL_PROFILE.md#isolated-results-on-a-fifth-a6000) J8 saved **17.75%** of kernel time at the median and J16 saved **0.58%**. The controller tried regrouping staggered requests in direct probes. It selected plans without that option for HTTP. [Complete service results](../lab/portable_gpu/results/rtx-a6000-dual-35b-20261222.json) · [Experiment log](LAB.md#2026-12-22--two-prompt-kernels-on-one-rtx-a6000)

**vLLM on 35B.** No comparison on the same model, quantization, GPU and workload is available. The comparison with vLLM on Qwen3-32B above uses an A100.

#### 22 December 2026 · 35B service test with the new CUDA kernel

**G1 qualified. All three proposed successors failed.** On an RTX A6000 with an AMD EPYC 7543, all 2,544 HTTP answers passed the task checks. Each column below compares G1 with the stronger original control for that metric. Lower time to first token (TTFT) is better.

| Workload | G1 tokens/s | Original tokens/s | Throughput gain | Median TTFT, G1 | Median TTFT, original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Copy, all loads | 409.95 / 409.87 | 344.86 / 344.59 | +18.87% / +18.94% | 192.20 / 204.57 ms | 219.17 / 220.16 ms |
| Copy, 4 clients | 321.13 / 320.76 | 272.31 / 271.66 | +17.93% / +18.08% | 114.46 / 113.87 ms | 136.89 / 137.40 ms |
| Mixed tasks | 109.13 / 107.44 | 92.60 / 93.21 | +17.86% / +15.27% | 189.74 / 171.44 ms | 221.43 / 217.67 ms |

The two values follow **A/B/AA** and **B/A/AA** order. The fastest successor reached **425.57 / 429.27 tokens/s** on copy tasks. In the second mixed comparison, throughput fell from **113.82 to 103.36 tokens/s** and median TTFT rose from **160.82 to 203.66 ms** against the better G1 control. The watcher kept G1. [All trials and both controls](../lab/portable_gpu/results/rtx-a6000-j8-35b-20261222.json) · [Experiment log](LAB.md#2026-12-22--routed-prompt-multiplication-on-rtx-a6000)

**vLLM on 35B.** No matching run exists for this GPU, model and workload. The A100 results above use Qwen3-32B.

#### 22 December 2026 · Faster prompt matrix multiplication

The [new fixed-depth kernel](KERNEL_PROFILE.md#fixed-depth-experiment) used **19.00% less GPU time** at the median on an RTX A6000. It won **180/180** comparisons against the faster of two original controls, including **18/18** at the previously problematic 26-row size. The smallest saving was **5.79%**. The kernel outputs matched the original byte for byte. These are isolated CUDA timings with synthetic expert routing. The 35B trials above measured the full service, including a scheduling change. No vLLM kernel was timed here.

#### 22 December 2026 · Two CUDA kernels on three RTX A6000 cards

In [isolated tests](KERNEL_PROFILE.md#mixed-prompt-kernel-timings-on-22-december), `direct-writeback` reduced median kernel time by **2.73% and 3.13%** on the first two cards. It beat both original controls in **120/120** comparisons. `share-first-k` saved **4.83% and 5.06%** at the median but lost three 26-row cases on the second card. IronMule stopped that trial before serving. Both kernels matched the original GPU output byte for byte on all tested inputs.

A [third A6000](../lab/portable_gpu/results/rtx-a6000-j8-repeat-20261222.json) exposed one loss for `direct-writeback`. Across all three devices, `direct-writeback` won **179/180** comparisons and `share-first-k` won **177/180**. All four losses involved 26 rows. Neither kernel advanced to the HTTP trial.

The tests used ten prompt sizes observed in the 35B profile and three synthetic routing patterns. The percentages describe kernel time only. There is no matched 35B vLLM measurement.

#### 21 December 2026 · Where the A6000 spends time on a prompt

The [35B CUDA profile](KERNEL_PROFILE.md#measured-a6000-profile) found that one fused Q4_K matrix multiplication took **33.98% and 33.94%** of summed prefill kernel time for staged 7+9 requests. The two token-selection kernels together took **0.023%** in each pass. With four parallel copy requests the leading multiplication used a different tile size and took **29.94% and 30.06%**. All 224 responses passed the task checks across the profiled and untraced runs.

Dream nominated the eight-column kernel for isolated tests. The profile measures shares of GPU work. It shows no new HTTP speedup, G2 qualification or matched 35B vLLM result.

#### 21 December 2026 · A6000 requalification with Intel Xeon E5-2683 v4

**The first generation failed on this host.** All 636 responses matched, including both controls and repeated tasks. The candidate improved regular throughput, but mixed throughput fell 9.18% in the first order. Median time to first token increased at two and four clients in both orders. IronMule kept the original and stopped before the new 2+14 and 7+9 scheduling candidate could run.

| Original → attempted G1 | A, B, AA | B, A, AA |
| --- | ---: | ---: |
| Regular output tokens/s | 354.72 → 382.75 (+7.90%) | 355.97 → 379.07 (+6.49%) |
| Mixed output tokens/s | 79.38 → 72.10 (−9.18%) | 76.38 → 77.34 (+1.26%) |
| Four clients, median time to first token | 150.07 → 154.37 ms | 149.74 → 162.89 ms |
| Mixed P95 time to first token | 538.14 → 486.20 ms | 542.31 → 461.88 ms |

The separate eight-row CUDA reduction took 5.44% and 19.92% less time than the faster control. No G2 used it in the 35B service on this host. A matched 35B vLLM comparison remains unavailable.

#### 21 December 2026 · Load-dependent CUDA reduction on A6000 with AMD EPYC 7543

**G1 qualified again. All three G2 candidates were rejected.** IronMule checked 2,544 responses across four trials, including both controls and repeated tasks. All matched. Each column below uses the stronger original control for that metric. There is no matching 35B vLLM result.

| Original → local G1 | A, B, AA | B, A, AA |
| --- | ---: | ---: |
| Regular output tokens/s | 348.77 → 410.56 (+17.71%) | 343.40 → 407.31 (+18.61%) |
| Four clients, output tokens/s | 278.10 → 320.13 | 271.57 → 318.94 |
| Mixed output tokens/s | 88.85 → 110.30 (+24.15%) | 93.60 → 107.56 (+14.92%) |
| Mixed P95 time to first token | 488.32 → 378.86 ms | 484.27 → 369.48 ms |

The first candidate improved mixed throughput by 5.86% and 3.77% against its own G1 controls. It regressed at two and eight clients and cut the overall median time to first token by only 0.59% in one order. The other candidates lost mixed throughput in both orders. All three cut four-client P95 time to first token by 2.06% to 3.06%.

The isolated CUDA reduction took 6.16% and 6.00% less time at exactly eight output rows. The new path ran during eight-client copy requests and never fired in the mixed workload. The mixed gains cannot be attributed to that kernel.

#### 21 December 2026 · Selective prompt triples on A6000 with Intel Xeon Gold 6342

**G1 remains qualified.** IronMule tested whether grouping three short prompts could reduce the wait for the last first token. The 35B test has no matching vLLM run. See the [separate 32B comparison on A100](#qwen3-32b-on-one-a100-against-vllm).

| Original control → G1 | A, B, AA | B, A, AA |
| --- | ---: | ---: |
| Regular output tokens/s | 344.31 → 374.28 (+8.70%) | 344.66 → 373.96 (+8.50%) |
| Four clients, output tokens/s | 271.40 → 295.06 (+8.72%) | 273.30 → 294.20 (+7.65%) |
| 16 clients, output tokens/s | 490.14 → 547.86 (+11.78%) | 487.95 → 549.06 (+12.52%) |
| Mixed output tokens/s | 83.97 → 96.96 (+15.47%) | 85.33 → 94.75 (+11.04%) |
| Mixed P95 time to first token | 540.75 → 402.89 ms | 535.77 → 401.74 ms |

| Successor vs. local G1 | Regular tokens/s | Mixed tokens/s | Four-client P95 TTFT | Mixed P95 TTFT |
| --- | ---: | ---: | ---: | ---: |
| 1 | +4.72% / +4.94% | -3.74% / +0.76% | -2.73% / -2.39% | +7.04% / -7.44% |
| 2 | +4.25% / +5.05% | -2.86% / +1.32% | -0.32% / +17.22% | +8.13% / +5.58% |
| 3 | +4.74% / +5.19% | -5.62% / +1.41% | -2.57% / -2.93% | +1.78% / -3.81% |

Each pair follows A/B/AA and B/A/AA relative to the better control in each order. Lower time to first token (TTFT) is better. All 12 direct triple probes failed a separate greedy check, so the three HTTP nominees used pairs. All 2,544 HTTP answers passed. Each nominee lost mixed throughput in the first order. The third also lost 0.88% throughput at four clients in that order. None qualified as G2.

#### 21 December 2026 · Earlier queue dispatch on A6000 with Intel Xeon Gold 6342

**G1 remains qualified.** IronMule tried sending waiting requests to the worker before starting the output readers. Each figure uses the stronger of two controls in its own order. The 35B test has no matching vLLM run. See the [separate 32B comparison on A100](#qwen3-32b-on-one-a100-against-vllm).

| Original control → G1 | A, B, AA | B, A, AA |
| --- | ---: | ---: |
| Regular output tokens/s | 342.07 → 377.27 (+10.29%) | 342.94 → 375.66 (+9.54%) |
| Four clients, output tokens/s | 268.18 → 295.78 (+10.29%) | 271.83 → 295.16 (+8.58%) |
| 16 clients, output tokens/s | 484.07 → 552.01 (+14.04%) | 485.56 → 551.56 (+13.59%) |
| Mixed output tokens/s | 82.09 → 101.86 (+24.09%) | 85.57 → 98.78 (+15.44%) |
| Mixed P95 time to first token | 543.39 → 402.75 ms | 533.29 → 415.15 ms |

| Successor vs. local G1 | Regular tokens/s | Mixed tokens/s | Four-client P95 TTFT | Mixed P95 TTFT |
| --- | ---: | ---: | ---: | ---: |
| 1 | +4.17% / +4.87% | +5.31% / -5.74% | -1.97% / -2.63% | -0.21% / +9.52% |
| 2 | +4.01% / +5.00% | -5.66% / -5.43% | +20.23% / -2.28% | +2.27% / +2.85% |
| 3 | +5.42% / +5.53% | +4.19% / +0.55% | -3.03% / -3.10% | -6.41% / +5.78% |

The pairs above follow A/B/AA and B/A/AA. Lower time to first token (TTFT) is better. The third successor improved four-client P95 and mixed throughput in both orders. It lost mixed P95 in the second order and two-client throughput in both. All 2,544 HTTP answers passed the task checks. None of the three successors qualified as G2.

#### 21 December 2026 · First-token latency on A6000 with AMD EPYC 7543

**G1 remains qualified.** The original control → G1 figures below use the better control in each order. Throughput is total output tokens per second. There is no matching 35B vLLM result on this GPU.

| HTTP workload | Order 1 (A, B, AA) | Order 2 (B, A, AA) |
| --- | ---: | ---: |
| Regular, all loads combined | 380.29 → 414.32 (+8.95%) | 378.81 → 411.29 (+8.57%) |
| Four concurrent requests | 301.37 → 322.34 (+6.96%) | 300.65 → 320.02 (+6.44%) |
| 16 concurrent requests | 543.15 → 615.51 | 538.31 → 608.66 |
| Mixed tasks | 92.90 → 109.00 (+17.33%) | 94.69 → 108.96 (+15.07%) |
| Mixed median time to first token | 220.37 → 189.08 ms | 218.54 → 181.43 ms |

The search gave more weight to slow first replies. All three successors reduced four-client P95 time to first token in both orders, by 1.56% to 4.10% against G1. The second successor improved mixed throughput by 1.46% and 5.40%, but mixed P95 rose by 0.97% in the second order. Regular throughput gains of 3.91% and 3.47% also missed the 5.57% minimum set by the watcher after the controls varied. All 2,544 HTTP answers passed the task checks. No successor qualified as G2.

#### 20 December 2026 · Partial streaming on A6000 with AMD EPYC 7543

**G1 remains qualified.** IronMule retested the original and G1 on this host. Each cell shows the better original control → G1. Rates are total output tokens per second. These gains are relative to IronMule’s original configuration. A 35B comparison with vLLM is still open.

| HTTP workload | Order 1 (A, B, AA) | Order 2 (B, A, AA) |
| --- | ---: | ---: |
| Regular, all loads combined | 379.64 → 413.52 (+8.93%) | 380.65 → 410.81 (+7.92%) |
| 16 concurrent requests | 541.38 → 610.16 | 542.21 → 609.53 |
| Mixed tasks | 94.96 → 111.21 (+17.11%) | 93.92 → 111.43 (+18.64%) |
| Mixed median time to first token | 216.95 → 168.44 ms | 220.15 → 178.62 ms |

IronMule tried starting a small group while letting other short requests join in arrival order. The rule ran in three of six mixed HTTP trials. In separate direct tests with seven requests followed by nine more, all 82 candidate probes matched the reference output. None of the six HTTP trials reproduced an exact 7+9 split.

All 2,544 HTTP answers passed the task checks. The third successor improved mixed throughput by 1.05% and 2.28% over G1, but the 95th percentile of time to first token rose by 3.48% and 0.56%. It also slowed first replies at four concurrent requests in the first order. None of the three successors qualified as G2.

#### 20 December 2026 · A6000 with Intel Xeon Gold 6342

IronMule requalified its first configuration (G1) on this host. Each cell shows the better original control → G1. The throughput is total output tokens per second. Lower time to first token (TTFT) is better.

| HTTP workload | Order 1 (A, B, AA) | Order 2 (B, A, AA) |
| --- | ---: | ---: |
| Regular, all loads combined | 345.35 → 372.07 (+7.74%) | 340.34 → 373.15 (+9.64%) |
| 16 concurrent requests | 488.58 → 545.04 | 483.87 → 548.11 |
| Mixed tasks | 84.76 → 103.66 (+22.31%) | 84.07 → 95.88 (+14.05%) |
| Mixed median TTFT | 243.50 → 188.67 ms | 243.95 → 199.87 ms |

**G1 remains qualified.** The closest of three successors raised mixed throughput by 5.23% and 3.31% over G1. It lost throughput at two concurrent requests in one order and increased mixed median TTFT by 1.42% in the other. All 2,544 HTTP answers passed the task checks.

In a separate test, nine requests joined after the first token of an initial seven. All 12 probes that synchronized the next decode step changed the expected output. IronMule excluded that option before HTTP selection. This is a lab experiment.

#### 20 December 2026 · A6000 with AMD EPYC 7543

On 20 December 2026, IronMule’s first qualified configuration (G1) delivered **407.92 and 408.38 output tokens/s** across the regular workload on one RTX A6000 with an AMD EPYC 7543. That’s **18.39% and 18.45% more throughput** than the faster original run in each test order.

Each cell shows **original → G1** in total output tokens/s across concurrent requests. A and AA are independent runs of the original IronMule configuration. B is G1. We calculated the gains before rounding.

| HTTP workload | Order 1 (A, B, AA) | Order 2 (B, A, AA) |
| --- | ---: | ---: |
| **Regular, all loads combined** | **344.55 → 407.92 (+18.39%)** | **344.78 → 408.38 (+18.45%)** |
| 2 concurrent requests | 201.98 → 226.55 (+12.16%) | 202.11 → 226.65 (+12.14%) |
| 4 concurrent requests | 273.82 → 319.29 (+16.60%) | 271.29 → 318.77 (+17.50%) |
| 8 concurrent requests | 343.33 → 415.93 (+21.15%) | 345.57 → 416.54 (+20.54%) |
| 16 concurrent requests | 502.67 → 599.63 (+19.29%) | 503.64 → 601.82 (+19.49%) |
| **Mixed tasks** | **92.33 → 108.22 (+17.21%)** | **92.00 → 105.88 (+15.09%)** |

At 16 concurrent requests, the median per-request rate was **37.74 and 37.89 tokens/s**. Across the regular workload, median time to first token fell from 220.67 to 186.95 ms and from 222.27 to 186.53 ms, using the lower control time in each order.

Each run included 88 number-copy requests and 18 short arithmetic, extraction and factual questions. All 636 answers in the G1 comparison passed. **G1 remains the qualified configuration.** Each of the three proposed successors lost mixed-task throughput in at least one order. This experiment uses a separate lab build. The public server’s `--agent on` option does not run it.

</details>

<details>
<summary>Earlier RTX A6000 comparison from 19 December 2026</summary>

On 19 December 2026, a separate lab build compared its first qualifying variant (B) with the original (A) and a repeat (AA). Each percentage uses the stronger control for that metric.

| Run order | Output tokens/s (A / AA → B) | Change | Median time to first token in ms (A / AA → B) | Change |
| --- | ---: | ---: | ---: | ---: |
| A, B, AA | 373.08 / 369.14 → 403.15 | +8.06% | 223.37 / 226.71 → 204.21 | −8.58% |
| B, A, AA | 371.79 / 360.62 → 404.03 | +8.67% | 226.70 / 240.44 → 198.36 | −12.50% |

All 636 answers passed the checks, including 108 on mixed tasks. The public server’s `--agent on` option does not run this experiment.

**The second candidate did not qualify against the first generation.** All 636 additional answers passed. In the two orders above, throughput rose by 4.36% and 5.19% and overall median time to first token fell by 13.67% and 17.45%. Median waits increased by 3.05% and 1.60% at eight concurrent requests and by 13.14% and 7.64% on mixed tasks.

</details>

<details>
<summary>More performance highlights on CPU and NVIDIA GPUs</summary>

<a id="what-the-pilot-found-on-an-a100"></a>

- **Faster startup on A100.** Across six paired cold starts, the first 32 answers finished in a median of **51.06 seconds**, down from 55.29 seconds, with identical tokens. [Calibration experiment](https://github.com/Tobayko/IronMule/blob/4b6971e5ba59f0fb74bf56cf7a4249b5d88fb9d5/lab/pk6/local-calibration.md)
- **Local chat on four Intel Xeon vCPUs.** Qwen3-4B Q8_0 delivered **10.1 tokens/s** in IronMule versus 8.0 in llama-server and 8.6 in Ollama. Each scored 49/50 in this single run. [CPU measurements](LAB.md#2026-11-13-cmp1-ironmule-against-llamacpp-ollama-and-lm-studio-on-this-cpu-same-gguf)

<a id="single-gpu-inference-against-vllm"></a>

- **Same GGUF on NVIDIA L40S.** At 32 clients, IronMule served Qwen3-32B at **174.5 tokens/s** versus 130.4 in llama-server. [Same-file comparison](LAB.md#2026-11-18-qwen3-32b-on-nvidia-l40s-identical-gguf) · [Native AWQ comparison with vLLM](LAB.md#2026-11-18-qwen3-32b-gguf-and-native-awq-on-one-l40s)

</details>

<details>
<summary>Apple Silicon and NVIDIA GPUs (MLX path)</summary>

On MLX, IronMule checks that exact mode matches stock MLX token by token before use.

| Model (4-bit) | Apple M1 Max | NVIDIA Tesla T4 | T4, opt-in `--compute-dtype float32` |
| :-- | --: | --: | --: |
| Gemma 3 1B | **1.61× · +61%** | **1.82× · +82%** | — |
| Gemma 3 4B | **1.27× · +27%** | 1.05× · +5% | **1.91× · +91%** |
| Gemma 3 12B | **1.11× · +11%** | 1.03× · +3% | **2.04× · +104%** |

Each device is compared with stock MLX on that device. The float32 column uses different arithmetic and requires a quality check. Results for six more model families, native kernels and server batching are in
[docs/BENCHMARKS.md](BENCHMARKS.md).

</details>

## Details of the earlier mixed-load generation studies

### Odd prompt triples on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule tested a selective triple at the start of an odd run of equally long cold prompts. The same load-aware CUDA search kept the paired controls and a separate trial without burst dispatch. The HTTP tests preserve natural arrival timing. Separate direct probes keep the same output checks on 2+14, 10+6 and 7+9. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.70% / +8.50% | -6.32% / -5.73% | +15.47% / +11.04% | -23.54% / -19.13% |
| Trial 1 vs. G1 | +4.72% / +4.94% | -24.32% / -5.58% | -3.74% / +0.76% | +8.67% / -5.63% |
| Trial 2 vs. G1 | +4.25% / +5.05% | -18.97% / -23.61% | -2.86% / +1.32% | +3.88% / +4.71% |
| Trial 3 vs. G1 | +4.74% / +5.19% | -22.94% / -16.17% | -5.62% / +1.41% | +2.06% / +0.20% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-odd-20261221.json) · [Scheduling and checks](GENERATIONS.md#selective-triples-for-odd-runs) · [Experiment log](LAB.md)

### Earlier FIFO joins on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule could send new requests after the first command reached the worker and before starting the output readers. Every verified early arrival had to match the queued request in FIFO order. The HTTP tests preserve natural arrival timing. Separate direct probes keep the same output checks on 2+14, 10+6 and 7+9. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +10.29% / +9.54% | -28.15% / -22.34% | +24.09% / +15.44% | -25.84% / -22.09% |
| Trial 1 vs. G1 | +4.17% / +4.87% | -23.81% / -0.26% | +5.31% / -5.74% | +3.23% / +27.81% |
| Trial 2 vs. G1 | +4.01% / +5.00% | -6.16% / -11.13% | -5.66% / -5.43% | +11.90% / +10.33% |
| Trial 3 vs. G1 | +5.42% / +5.53% | -23.41% / -9.88% | +4.19% / +0.55% | -7.23% / -0.65% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-early-20261221.json) · [Scheduling and checks](GENERATIONS.md#earlier-fifo-joins-after-the-first-write) · [Experiment log](LAB.md)

### Protecting long waits on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule used the previous tail latency regressions to rank programs by the slowest first replies to mixed tasks and groups of four. It could also try the original four-column CUDA path while retaining the other columns. The HTTP tests preserve natural arrival timing. Separate direct probes keep the same output checks on 2+14, 10+6 and 7+9. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with AMD EPYC 7543 32-Core Processor. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.95% / +8.57% | -23.53% / -16.23% | +17.33% / +15.07% | -14.20% / -16.98% |
| Trial 1 vs. G1 | +3.69% / +3.35% | -1.96% / -1.93% | -2.31% / +1.61% | +3.72% / -1.10% |
| Trial 2 vs. G1 | +3.91% / +3.47% | -3.43% / -8.95% | +1.46% / +5.40% | -3.18% / -6.00% |
| Trial 3 vs. G1 | +4.43% / +3.55% | -6.04% / -7.54% | -4.00% / +0.30% | +20.07% / +9.35% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-tail-20261221.json) · [Scheduling and checks](GENERATIONS.md#protecting-long-waits-while-ranking-cuda-programs) · [Experiment log](LAB.md)

### Partial streaming on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule learned a cutoff for streaming short requests after a small initial group. The HTTP tests preserve natural arrival timing. Separate direct probes keep the same output checks on 2+14, 10+6 and 7+9. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with AMD EPYC 7543 32-Core Processor. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.93% / +7.92% | -17.67% / -4.97% | +17.11% / +18.64% | -22.36% / -18.86% |
| Trial 1 vs. G1 | +3.55% / +3.88% | +3.87% / -3.68% | +2.77% / -1.13% | -5.52% / +8.80% |
| Trial 2 vs. G1 | +3.41% / +3.43% | +7.90% / -6.97% | -3.80% / -0.79% | +5.39% / +2.61% |
| Trial 3 vs. G1 | +3.78% / +3.11% | -7.41% / -0.77% | +1.05% / +2.28% | -2.77% / -6.84% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-fifo-20261220.json) · [Scheduling and checks](GENERATIONS.md#streaming-a-partial-fifo-group) · [Experiment log](LAB.md)

### Joint decode on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule can try decoding the next token together for early and late requests once each has received its first token. The live HTTP test keeps natural arrival timing. The separate 7+9 test releases nine requests after the first token of the initial seven. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +7.74% / +9.64% | -5.64% / -8.88% | +22.31% / +14.05% | -22.52% / -18.07% |
| Trial 1 vs. G1 | +4.32% / +4.54% | -12.08% / -4.61% | -5.18% / -1.18% | +17.33% / +10.06% |
| Trial 2 vs. G1 | +5.31% / +5.63% | -24.03% / -16.17% | +5.23% / +3.31% | -9.32% / +1.42% |
| Trial 3 vs. G1 | +4.57% / +5.45% | -2.75% / -14.67% | -4.30% / -2.65% | +21.35% / +9.67% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each load must also pass the watcher checks. **vLLM** has no matching 35B measurement on this GPU. The archived A100 comparison covers Qwen3-32B.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-join-20261220.json) · [Scheduling and checks](GENERATIONS.md#joint-decode-after-staggered-arrivals) · [Experiment log](LAB.md)

### Retained arrival split on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule retained the 7+9 direct probe from two studies and excluded a pairing change after twelve output mismatches. It can now test a different CUDA launch on one locally supported width while keeping the parent grid for other widths. In all three searches the best repeatable eight-column margin remained below 1%, so the isolated launch stayed out of the HTTP trials. The 7+9 direct timings improved, but every candidate lost mixed throughput in at least one HTTP order. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with AMD EPYC 7543 32-Core Processor. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +18.39% / +18.45% | -15.28% / -16.08% | +17.21% / +15.09% | -15.63% / -8.22% |
| Trial 1 vs. G1 | +4.37% / +3.98% | -14.11% / -11.08% | -3.93% / -7.69% | +18.38% / +2.45% |
| Trial 2 vs. G1 | +3.16% / +2.53% | -12.91% / +1.64% | +2.43% / -6.01% | -2.31% / +8.42% |
| Trial 3 vs. G1 | +3.23% / +3.46% | -14.95% / -2.04% | -6.60% / +2.84% | +26.51% / -8.41% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each individual load must also pass the watcher checks.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-retained-20261220.json) · [Scheduling and checks](GENERATIONS.md#retaining-a-verified-split-after-output-divergence) · [Experiment log](LAB.md)

### Staggered arrivals on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule identified a recurring arrival pattern in the previous study. Seven requests initially reached the worker, then nine more joined. This became an additional direct CUDA probe. In all 12 direct tests with additional pairing, the 7+9 output differed from the reference. IronMule excluded this option before the HTTP trials. The HTTP comparison follows the original workload. The new session tested Qwen3.5-35B-A3B-Q4_K_M on one RTX A6000 with Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The task checks accepted 2,544 of 2,544 HTTP answers.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.95% / +9.29% | -5.75% / -20.04% | +19.62% / +16.64% | -28.48% / -21.08% |
| Trial 1 vs. G1 | +2.52% / +2.92% | -16.24% / -23.40% | -5.26% / +2.79% | +10.87% / -0.73% |
| Trial 2 vs. G1 | +2.16% / +3.39% | -6.37% / -21.69% | -9.75% / +1.59% | +35.10% / +2.28% |
| Trial 3 vs. G1 | +2.31% / +4.28% | -6.39% / -3.24% | -0.38% / -2.72% | -2.36% / -6.63% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. Each individual load must also pass the watcher checks.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-stagger-20261220.json) · [Scheduling and checks](GENERATIONS.md#learning-an-arrival-split) · [Experiment log](LAB.md)

### Load-aware search on RTX A6000

**G1 remains the local winner. No successor qualified as G2.** IronMule checked 2,544 HTTP answers on Qwen3.5-35B-A3B-Q4_K_M. The host used AMD EPYC 7763 64-Core Processor and one RTX A6000. The comparison covers concurrency 2, 4, 8 and 16 and a separate mixed workload. Both measurement orders must pass every panel.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +11.49% / +10.34% | -6.48% / -16.17% | +36.04% / +16.59% | -22.61% / -16.70% |
| Trial 1 vs. G1 | +2.77% / +3.67% | -6.26% / +3.29% | -7.43% / -6.50% | +2.16% / +8.05% |
| Trial 2 vs. G1 | +1.88% / +8.46% | -9.43% / -11.22% | -10.49% / +21.71% | +12.97% / -0.45% |
| Trial 3 vs. G1 | +2.75% / +2.71% | -9.50% / -7.11% | -1.14% / -6.26% | +11.96% / +25.21% |

Values show A/B/AA then B/A/AA relative to the better control in each order. Higher throughput and lower time to first token (TTFT) are better. The mixed column measures the quality task waves. All results are local to this workload and device.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-adaptive-20261220.json) · [Search and qualification](GENERATIONS.md#load-aware-search) · [Experiment log](LAB.md)

### Paired dispatch on RTX A6000

**One successor improved all seven metrics at concurrency two in both orders. It did not qualify as G2.** On an Intel Xeon Gold 6342 with one RTX A6000, IronMule qualified G1 from scratch against the original Qwen3.5-35B-A3B-Q4_K_M worker. The second successor reduced p95 time to first token at concurrency two by 6.98% and 4.97% versus G1. Its p95 increased at concurrency four, and mixed throughput fell 3.22% in the second order.

Each cell shows A/B/AA followed by B/A/AA. B is compared with the stronger control for that metric. A negative time change is faster.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +8.81% / +9.65% | -7.04% / -11.83% | +12.90% / +12.59% | -16.48% / -20.79% |
| Trial 1 vs. G1 | +1.89% / +2.52% | -10.69% / -16.39% | -5.62% / +3.43% | +6.69% / -3.79% |
| Trial 2 vs. G1 | +3.83% / +2.39% | -18.21% / -3.60% | +5.49% / -3.22% | -12.08% / +3.75% |
| Trial 3 vs. G1 | +2.72% / +2.97% | -8.43% / -15.02% | +4.10% / -0.18% | -1.34% / +8.47% |

The search ran 77 direct probes and nominated three distinct strategies that shared one generated two-slab CUDA header. All 2,544 HTTP answers passed the task checks. The watcher rejected all three successors. G1 remained the last qualified generation in this journal. These are measurements of whole strategies on this host.

[Measurements](../lab/portable_gpu/results/rtx-a6000-mixed-dual-20261219.json) · [Experiment details](LAB.md) · [Verification](GENERATIONS.md)

### Worker admission on RTX A6000

**G1 passed both comparisons on this host. All three successors were vetoed.** IronMule ran Qwen3.5-35B-A3B-Q4_K_M on an RTX A6000 with an AMD EPYC 7543. G1 picked up a late arrival in four of eleven worker waits. All 2,544 HTTP answers passed the task checks. The host changed since the preceding run. These figures measure the whole configuration against controls on this host.

Each cell shows A/B/AA followed by B/A/AA. B is compared with the stronger control for that metric. A negative time change is faster.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +12.97% / +15.45% | -5.79% / -27.87% | +21.02% / +20.54% | -21.88% / -25.47% |
| Trial 1 vs. G1 | +3.52% / +2.80% | +3.96% / +2.48% | -0.45% / -7.87% | +5.38% / +13.04% |
| Trial 2 vs. G1 | +2.58% / +3.00% | +9.25% / +3.63% | -4.13% / -2.19% | -1.04% / +8.66% |
| Trial 3 vs. G1 | +3.70% / +3.90% | -1.72% / -1.49% | +4.59% / -1.32% | -0.75% / -3.13% |

Dream generated three different CUDA layouts for short prompts. Device counters recorded the short path in all 12 mixed candidate waves. Trial 3 reduced median mixed TTFT in both orders, but mixed throughput fell in the second order. With two simultaneous requests its p95 time to first token regressed in both. G1 stayed in the local journal. The private experiment ended without changing a live server.

[Paired results](../lab/portable_gpu/results/rtx-a6000-mixed-pair-20261219.json) · [Generation checks](GENERATIONS.md)

### Native dispatch on RTX A6000

**In the preceding study on the Intel host, the original worker stayed active in its separate journal.** Qwen3.5-35B-A3B-Q4_K_M answered all 636 requests correctly. In the first order at concurrency two, G1 increased p95 time to first token by 0.45% and p95 end-to-end latency by 2.26%. Either regression vetoes the proposal. Dream stopped before any successor or native-first dispatch comparison.

The two numbers show A/B/AA and B/A/AA against the better control in each order. Negative time changes are faster.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +7.95% / +8.38% | -4.78% / -5.74% | +16.36% / +13.29% | -19.30% / -5.50% |

[Paired results](../lab/portable_gpu/results/rtx-a6000-mixed-queue-20261219.json) · The earlier qualified G1 below belongs to its own device history.

### Mixed prompts on RTX A6000

**G1 remains the last qualified worker.** With Qwen3.5-35B-A3B-Q4_K_M, Dream generated three CUDA variants for short prompts. Device counters confirmed that the compiled code ran in every mixed candidate wave. All 2,544 HTTP answers passed the task checks. Each proposed successor lost throughput on mixed tasks in at least one order, so the watcher kept G1.

Each cell shows A/B/AA followed by B/A/AA. B is compared with the stronger control for that metric. A negative time change is faster.

| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |
| --- | ---: | ---: | ---: | ---: |
| G1 vs. original | +7.62% / +7.88% | -7.03% / -6.53% | +18.60% / +11.78% | -23.65% / -6.50% |
| Trial 1 vs. G1 | +4.68% / +4.66% | -7.27% / -8.90% | -7.96% / -2.81% | +14.08% / +3.29% |
| Trial 2 vs. G1 | +5.31% / +5.26% | -14.93% / -16.45% | -9.40% / -5.62% | +23.53% / +2.95% |
| Trial 3 vs. G1 | +4.58% / +4.56% | -19.92% / -16.68% | -5.80% / +1.18% | +9.52% / +1.51% |

[Measurements for this study](../lab/portable_gpu/results/rtx-a6000-mixed-cuda-20261219.json) · [How Dream checks short prompts](GENERATIONS.md#generating-and-checking-the-short-prompt-path) · [Study notes](LAB.md)

At the time of this earlier study, the small-queue admission change had CPU coverage only. The worker admission study above also screened it directly on the GPU. The following tables describe earlier, separate studies.

## CUDA Dream

These two December 2026 studies used separate GPUs. Each generation was judged against its own local controls.

### RTX A6000 with Qwen3.5-35B-A3B-Q4_K_M

On 19 December 2026 the RTX A6000 started with an empty local history. An earlier A40 result suggested a first candidate. The original worker ran twice as A and AA. Each comparison uses the stronger control separately for throughput and time to first token (TTFT).

| Candidate vs. local control | Run order | Output tokens/s, control → B | Change | Median TTFT, control → B | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| G1 vs. original | A, B, AA | 373.08 → 403.15 | +8.06% | 223.37 → 204.21 ms | -8.58% |
| G1 vs. original | B, A, AA | 371.79 → 404.03 | +8.67% | 226.70 → 198.36 ms | -12.50% |
| G2 trial vs. G1 | A, B, AA | 405.65 → 423.36 | +4.36% | 196.05 → 169.25 ms | -13.67% |
| G2 trial vs. G1 | B, A, AA | 403.13 → 424.05 | +5.19% | 202.74 → 167.37 ms | -17.45% |

All 1,272 answers passed the task checks. G1 was the last qualified worker in this study. The second trial received a veto. With eight concurrent requests the median wait increased by 3.05% and 1.60%. Mixed tasks took 13.14% and 7.64% longer to produce the first token. The first order also had a 6.56% higher aggregate p95. These runs used the earlier FIFO recorder. The [mixed-prompt study](MEASUREMENT_HISTORY.md#mixed-prompts-on-rtx-a6000) uses the later recorder.

[RTX A6000 measurements](../lab/portable_gpu/results/rtx-a6000-35b-20261219.json) · [Experiment log](LAB.md) · [Qualification rules](GENERATIONS.md#how-a-trial-is-decided)

### One measured example on an NVIDIA A40

In the December 19 study, each order compared the first qualified generation (B) with the original worker (A) and a repeat of the original (AA). Each metric uses the stronger of its two controls.

| Run order | Output tokens/s, control → B | Change | Median time to first token, control → B |
| --- | ---: | ---: | ---: |
| A, B, AA | 325.72 → 353.20 | +8.43% | 249.20 → 229.66 ms |
| B, A, AA | 326.49 → 352.16 | +7.86% | 250.54 → 230.78 ms |

All 636 answers across the six workers passed the task checks, including 108 mixed-task answers. The next candidate stopped after 17 preliminary probes. **One generation qualified.** At the time of this A40 study, the updated FIFO clock and adaptive layout search had CPU and build checks only. These results apply to the tested Q4_K_M build and workload.

[Aggregate measurements](../lab/portable_gpu/results/a40-35b-columns-20261219.json) · [Study notes](LAB.md#2026-12-19--a40-one-requalified-35b-generation-and-one-stopped-search) · [Build requirements](CUDA_DREAM.md#reproduce-the-experiment) · [Run, resume and roll back](GENERATIONS.md)

From a source checkout with the Python dependencies installed, inspect the available options without starting a GPU trial.

```bash
python -m lab.portable_gpu.cuda_dream --help
```

## Earlier vLLM comparisons

Throughput is total output tokens per second. Each table reports a separate Qwen3-32B study. The [current 35B result](../README.md#how-much-faster) uses a different model and hardware.

### Earlier Qwen3-32B measurements on NVIDIA L40S

Two November 2026 studies used the same GPU model and different vLLM weight formats.
Their results illustrate why the choice of baseline matters.

| Concurrent clients | IronMule GGUF | vLLM, identical GGUF | IronMule GGUF in the second study | vLLM, native AWQ-Marlin |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 38.11 | 15.28 | 37.91 | 32.92 |
| 8 | 112.32 | 25.30 | 107.36 | 143.24 |
| 32 | 174.46 | 27.22 | 165.02 | 225.11 |

Both engines passed 162 short-answer checks per study. IronMule had higher
throughput on the [identical Q4_K_M file](../evidence/comparison/qwen3-32b-l40s-20261118.json).
With [different weight files](../evidence/comparison/qwen3-32b-l40s-native-awq-20261118.json),
vLLM had higher throughput at 8 and 32 clients. Each cell is a median of three waves.

<a id="what-the-pilot-found-on-an-a100"></a>

### Qwen3-32B on one A100 against vLLM

These are **archived runs on separate machines**. The IronMule run took place on 12 December 2026. IronMule used the optional `swift` profile and Q4_K_M GGUF. vLLM used AWQ-Marlin.

IronMule served **241 tokens/s with 8 clients** and **330 tokens/s with 32 clients**. That’s **22.02% and 12.36% more throughput** than the fastest archived vLLM run. With 32 clients, the median wait for the first text fell from **1.51 s to 1.21 s**.

| Clients | IronMule | Last vLLM | Change | Fastest vLLM | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100.03 | 51.78 | +93.18% | 54.08 | +84.97% |
| 8 | 241.03 | 183.27 | +31.52% | 197.53 | +22.02% |
| 32 | 329.63 | 273.18 | +20.66% | 293.37 | +12.36% |

**Median time to first text** in milliseconds, measured against the fastest archived vLLM run by throughput. Lower is better. With a single client, vLLM started replying 8.6 ms sooner.

| Clients | IronMule | vLLM |
| ---: | ---: | ---: |
| 1 | 118.5 | 109.9 |
| 8 | 363.3 | 766.6 |
| 32 | 1207.3 | 1514.6 |

**What that means for a chat app**

- **Faster first replies.** With eight clients, the median wait for the first text was **363 ms** versus **767 ms** for the fastest archived vLLM run.
- **Room for bursts.** IronMule handled a [load test up to 64 clients](../lab/pk1/results/a100-recovery-20261212-swift.json) with **236 completed requests** and zero errors or cancellations.
- **Checked answers.** All **162 short-answer checks** in the comparison passed, along with [180 additional arithmetic and extraction questions](../lab/pk1/results/a100-holdout-20261212-swift.json).

**How we measured.** The [IronMule run](../lab/pk1/results/a100-ironmule-http-20261212-swift.jsonl) used Q4_K_M GGUF and the optional [`swift` profile](../lab/pk1/rotate/README.md#run-locally) with a 1,280-token limit per prompt and answer combined. The table shows median total output tokens/s across three HTTP waves with 32-token answers. Repeated prompt patterns helped later waves. The first single-client wave reached 53.51 tokens/s.

The comparison uses four earlier vLLM 0.11.0 AWQ-Marlin runs on separate A100 SXM4 80 GB machines. [Pod 21](../lab/pk1/results/a100-vllm-awq-pod21.jsonl) was the last and [pod 19](../lab/pk1/results/a100-vllm-awq-pod19.jsonl) the fastest. IronMule led all four runs by at least 10% at every load.

[Full results, streaming pauses and harder tasks](LAB.md#2026-12-12-a100-shared-ffn-inputs) · [Compare performance profiles](../lab/pk1/rotate/README.md)

From the checkout, recalculate the result and preview the build without a GPU. The normal installer leaves the experiment off.

```bash
python -m lab.pk1.score_archive lab/pk1/results/a100-ironmule-http-20261212-swift.jsonl --summary
python -m lab.pk1.rotate.prepare --profile swift --output ./a100-trial --dry-run
```

[Archive scoring guide](COMPARE.md#comparing-one-ironmule-server-with-the-a100-archive)
