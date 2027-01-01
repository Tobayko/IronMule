# Which changes could help the next 35B trial?

1 January 2027 · [Measurement history](MEASUREMENT_HISTORY.md) · [Qualification](GENERATIONS.md)

**G2 remains open.** The last fresh RTX A6000 run stopped at G1 on two
149-token prompts. Its first-order p95 time to first token (TTFT) exceeded
the faster control by [3.54%](MEASUREMENT_HISTORY.md#26-december-2026--two-client-latency-stopped-the-new-35b-trial). An optimizer that only speeds up later
tokens cannot close that gap. The following experiments ran on a shared
Linux CPU or compiled offline. None changed the server's execution plan.

## Fewer expert tiles

The [earlier measurements](KERNEL_PROFILE.md) point to matrix work.
In one A6000 copy-pair prefill trace, quantized matrix operations occupied
49.23 of 67.85 ms of accumulated kernel time. The 16-column Q4_K family
alone occupied 20.38 ms. These are kernel totals. They are unsuitable as
an additive breakdown of client time. The new intervention targets the
**eight-column** path used by narrower calls, including a serial 149-row
call. It leaves an already combined 298-row call alone. Log the actual
call shape on the target before attributing any gain.

The [generator](../lab/portable_gpu/expert_fold_cuda.py) combines two
tiles of the same expert so one block can reuse its weights. Its masked
consumer computes eight columns for a short tail and sixteen otherwise.
Eligibility requires the pinned SM86 shape, a fused Q4_K gate and up
projection, 256 experts, eight choices and 9–256 input rows. The
[alternate placement](../lab/portable_gpu/expert_fold_parity.py)
preserves global scratch space and the original grid. It marks the donor
descriptor empty. Shared storage rises from 40,992 to 42,048 bytes per
active block and fewer blocks do useful work. Either cost could erase a gain.

| Input | Layer histograms | Original nonempty tiles | Folded tiles |
| --- | ---: | ---: | ---: |
| 149 tokens, one prompt per call | 12 | 3,157 | 2,560 |
| 55 + 55 together | 24 | 4,924 | 4,290 |
| 55 alone | 18 | 3,016 | 2,924 |
| 26 alone | 6 | 647 | 635 |
| Twenty different workload groups, V661 | 111 | 17,084 | 14,549 |

These are **logical counts** from the first three router layers of CPU
excerpts of Qwen3.5-35B-A3B Q4_K_M. The 18.91% reduction for 149 and
12.88% for 55 + 55 apply to nonempty tiles. Repeated inputs are correlated.
There is no conversion factor from these counts to DRAM traffic or tokens/s.

- The original [placement study](../lab/portable_gpu/results/q4k-expert-order-20270101.json)
  changed only descriptor order. Placing tails nearby increased modeled
  misses in 51 of 9,300 cache scenarios. A search over 12 rules reduced
  this to 14, with 48 losses in 2,880 synthetic scenarios. Keep both vetoes.
- Folding on its own lost 69 of 7,560 cases. The frozen placement rule
  with folding lost two on those data and eight on synthetic maps.
  The subsequent alternating layout had zero losses on the initial four
  schedule models over 678 maps and five capacities. The challenge with
  three, four and eight queues found **176 losses in 10,170 cases**.
  Real issue order and cache residency remain unknown.
- The scalar tests under ASan and UBSan covered 3,744 routing tables and
  6,873,408 positions. Both paths charge 10,328,896 padded lanes. Always
  computing sixteen columns would cost 12,856,352. A second host harness
  exercised the generated loads in 4,656 cases including 288 empty tiles,
  71,808 bounded integer dots and three detected faults (stride, mask and
  width selection). It does not execute GPU barriers or the final activation.
- NVCC 12.8 compiled the SM86 objects offline. Three layouts used identical
  consumer machine code, 36,608 bytes and 145 registers. The alternating
  producer used 34,816 bytes and 48 registers. No reported spills. The
  objects were neither linked into a server nor run on a GPU.

The per-layer learner estimated tile savings for 20 archived V661 groups
from 141 earlier layer observations on 18 V571 groups. The mean absolute
error was 24.74 tiles, against 27.50 for nearest width and 100.23 for uniform
routing. At one and four inspections, the learner and nearest width both
missed the best opportunity by 35 and zero tiles respectively. Across 256
random orders the corresponding gaps averaged 103.05 and 40.86. A cold
Gaussian-process search also reached zero by four. This post hoc comparison
matches query counts only. There is no proven decision advantage, time
saving or transfer to a different device. Automatic selection stays off.

[Build and evaluation receipts](../lab/portable_gpu/results/q4k-expert-fold-20270101.json) ·
[Route counts](../lab/portable_gpu/results/q4k-expert-fold-maps-20270101.json) ·
[Earlier tables](../lab/portable_gpu/results/q4k-expert-order-maps-20270101.json)

### Keeping the original slots

The 176 losses motivated a [more conservative writer](../lab/portable_gpu/expert_fold_subset.py).
Combine a pair only when it holds **all** the columns of one expert.
Keep the first original slot, turn the second into an empty slot and
leave larger groups in place. The original grid and consumer stay the
same. This gives up some of the potential savings.

| Input | Stock | Combine every pair | Combine only complete groups |
| --- | ---: | ---: | ---: |
| 149 tokens, one prompt per call | 3,157 | 2,560 | 2,902 |
| 55 + 55 together | 4,924 | 4,290 | 4,454 |
| 55 alone | 3,016 | 2,924 | 2,947 |
| 26 alone | 647 | 635 | 637 |
| Twenty V661 workload groups | 17,084 | 14,549 | 15,733 |

These are again nonempty tile counts. For a cold, fully associative
LRU cache of weight slabs and an **identical traversal of grid slots**,
each collapsed slab now has exactly one compulsory miss. Each unchanged
slab has at most as many distinct intervening slabs between uses. That
argument does not hold if a merged group retains multiple uses. For
example, removing the middle A in A B A C A increases misses from
three to four at capacity two.

The [new audit](../lab/portable_gpu/results/q4k-expert-subset-20270101.json)
covers 378 archived and 420 synthetic maps, including 120 new ones.
At eight issue orders and five capacities, 13,221 comparisons improved,
18,699 tied and zero regressed. Changing the traversal between arms
in a separate synthetic example raised misses from 72 to 184. A warm
cache, unrelated loads, occupancy and physical scheduling can all
change the result. The host address check covered 3,864 assignments
and 6,986,976 column positions. The new SM86 producer used 48 registers
and 34,944 bytes of machine code. The consumer matched bit for bit.
The device and service checks remain open.

### Would the host select this code?

The [host probe](../lab/portable_gpu/expert_fold_route.py) compiled seven
fragments from the generated source, including the upstream width selector
and configuration table. It supplied synthetic tensor metadata for a
fused Q4_K projection and an 84-SM Ampere device. The initial link missed
CUDA constant registration. Linking the pinned static runtime fixed it.
The probe contains no device entry or kernel launch.

Across lengths 1 through 512, the guard selected the experiment for
9 through 256 (248 cases) and retained the ordinary path for 264.
For each eligible length it rejected 42 changes to the device or tensors.
Six separate corruptions after selection reached the expected assertion
before dispatch. A clean rebuild confirmed the [host results](../lab/portable_gpu/results/q4k-expert-dispatch-20270101.json).
This establishes reachability with the supplied metadata. Actual device
dispatch, execution and numerical equivalence still need to be observed.

### Would this be enough for the two-client veto?

The [timing replay](../lab/portable_gpu/expert_fold_impact.py) checks 168
two-copy waves from 21 archived G1 studies in both orders. With eight
observations per arm and order, p95 is the maximum. Use the smaller of
the two control maxima for each metric independently. In the last failed
pair the first-content threshold came from A (124.05 ms) and the completion
threshold from AA (1,263.23 ms). The candidate needed to save **4.39 ms
to first content and 24.70 ms to completion** on one reply. The other
needed 11.36 ms to completion.

Consider an optimistic scenario in which the entire interval from the
common barrier until the later first token scales linearly with nonempty
tiles. Count that interval once and pass any saving through to both
finishes with no overhead. Assume fixed arrivals and downstream work.
Apply the pooled ratios from the four CPU excerpts to the two split
waves. The other 166 waves already used a joint 298-row call, outside
the new guard.

| Split wave | First-token window | Largest finish gap | Gap remaining with every pair folded | Gap remaining with complete groups only |
| --- | ---: | ---: | ---: | ---: |
| Earlier study, wave 1 | 111.08 ms | 25.03 ms | 4.02 ms | 16.06 ms |
| Latest study, wave 14 | 128.44 ms | 24.70 ms | 0.41 ms | 14.33 ms |

With the conservative writer, even fixing the latest first-content gap
would require about 42% of that window to scale with the pooled tile
count. For completion the required share exceeds 100%. Using each
excerpt separately leaves 12.59–15.88 ms for the conservative writer.
One of the four more aggressive scenarios crosses zero at wave 14.
These [sensitivity results](../lab/portable_gpu/results/q4k-expert-impact-20270101.json)
describe different inputs under a model. They establish no GPU limit.
Measure when the second prompt becomes ready and how much of the
later stream is blocked by prefill, decode or delivery. Test the writer
separately before combining changes.

## Does reducing decode work help the first token?

These are local engine observations on an AMD EPYC 9V74, two CPU threads,
Qwen3.5-0.8B Q4_K_M, llama-cpp-python 0.3.38. The worker uses the model
itself to verify continuations found in the same request. It can rewind a
bounded suffix of the recurrent state. After a match ended prematurely in
the first panel, a new cursor followed the original match. A separate
change copied a common prefix across cold slots within the same wave.
The default engine has no such plan.

Each panel kept ten loads in each order, A → B → AA and B → A → AA.
A and AA are independent unchanged runs. The second panel included five
loads per order with the cursor alone and with the same cuts but recomputed
prefixes. All grades below include the control runs and any ablations.

| Observation | First panel | New seeds with cursor and sharing |
| --- | ---: | ---: |
| Correct answers | 378/414 | 618/648 |
| Main comparisons with identical token IDs and stop reasons | 20/20 | 20/20 |
| Native calls per control → candidate, all main waves | 1,320 → 713 | 1,250 → 602 |
| Target-accepted extra tokens | 3,488/3,492 | 4,760/4,760 |
| Comparisons with worse first-token latency | 15/20 | 14/20 |
| Comparisons without a diagnostic veto | 2/20 | 5/20 |

Only the 16-copy load cleared both orders on the second panel. The
observed visible throughput was 28.20 vs 20.05 and 25.87 vs 19.95 tokens/s
against the stronger control. Mixed workloads still had wrong answers
on all arms. The 55 + 26 pair produced no continuation. The shared host
also ran offline checks. Compilation on a separate core overlapped part
of the first order on the second panel. These observations cannot establish
a speedup attributable to the intervention.

The [critical-path replay](../lab/portable_gpu/recurrent_bounds.py)
recomputes medians, tails and maxima after scaling one class of work.
Even removing all decode time could not repair any of the 14 first-token
losses on the second panel. The measured first panel informed a frozen
84-axis prediction for the new inputs. Absolute error was 0.316 against
0.271 for the historical median and 0.343 for no change. The predicted
worst repeated loss was median TTFT at width two. The observed one was
mixed p95 completion. The [learner and journal](../lab/portable_gpu/recurrent_journal.py)
keep this miss in a separate CPU domain and pause. Their records cannot
restore a serving authorization.

[Workloads, predictions and responses](../lab/portable_gpu/results/epyc-hybrid-20270101.json)

## Which recurrent writes can be skipped?

For a two-position rollback window the pinned backend permits a partial
rewind only after a two- or three-token update. The [graph experiment](../lab/portable_gpu/recurrent_codegen.py)
keeps the final state and skips unreachable snapshots in convolution
and gated delta net operations. It tests each change alone, both together,
the original twice and an ordinary execution without speculation.

On the same CPU and 0.8B model, 112/112 answers across 44 waves passed.
Four instrumented graphs each reproduced 98 full vectors of 248,320 FP32
logits bit for bit, including after a rewind. Logical state output fell
from 12,444,106,752 to 11,636,047,872 bytes. The allocation bound remained
423,886,848 bytes against 208,404,480 for ordinary execution.

For 55 + 26 the changed graph finished in 1.632 and 1.338 seconds,
ahead of both snapshot controls in each order. Ordinary execution took
1.504 seconds in the first order. For 55 + 55 the candidate lost both
orders to the better snapshot control (3.308 vs 1.868 and 1.958 vs
1.764 seconds). Keep the ordinary path.

[Instrumented graph evidence](../lab/portable_gpu/results/epyc-recurrent-graph-20270101.json)

## Replay the evidence

Run from the source checkout with the CPU dependencies installed. These
commands read fixed public evidence, verify digests and repeat the analyses.
They do not build code, rent hardware or start a service.

```bash
python -m lab.portable_gpu.recurrent_archive
python -m lab.portable_gpu.recurrent_history
python -m lab.portable_gpu.recurrent_graph_archive
python -m lab.portable_gpu.expert_order_review
python -m lab.portable_gpu.expert_fold_review
python -m lab.portable_gpu.expert_fold_subset_review
python -m lab.portable_gpu.expert_fold_impact
```

The two archive commands accept `--full` and an optional `--gguf` with
the exact 0.8B fixture for tokenization checks. The first accepts
`--record DIR` and `--resume DIR` for an isolated local journal.
The history command recovers the measured inputs in memory and checks
11 calibration, 11 initial and 15 transfer source hashes. From this
revision use `--patch cal` or `--patch unseen` to print the corresponding
reverse diff. Apply only to a separate copy for historical inspection.
Historical analyses of placement, forecasts on existing archives and
sensitivity to alternate schedules are post hoc. They leave the original
decisions intact.

## What must happen on the actual device?

First establish the executed dispatch, source identity, target arithmetic,
output scatter, memory safety and speed in isolation, including the writer.
Requalify G1 against G0 on that A6000. Only then compare a new candidate
against that G1 in both orders with both controls. Retain every load, both
response and token checks, throughput floors and all latency tails. A
failure leaves the previous champion intact. No comparable vLLM result
exists for this 35B protocol.
