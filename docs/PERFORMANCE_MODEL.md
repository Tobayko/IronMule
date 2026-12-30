# How IronMule estimates the next useful experiment

[Local inference](../README.md) · [Study history](MEASUREMENT_HISTORY.md) · [Qualification](GENERATIONS.md) · [Performance limits](LIMITS.md)

IronMule runs the language model with the original weights. Its CPU controller
learns about execution. The research planner can price a proposed experiment,
inspect possible limits and rank alternatives. Only the independent qualification
process can change the worker used for inference.

## From timing to a decision

1. **Account for elapsed time once.** [The clock model](../ironmule/critical_path.py)
   partitions half-open spans on one monotonic clock. Repeated markers of the same
   kind count once. When the trace includes release times, resource dependencies
   and joins, replay it with a changed duration and include the new critical path.
   Without a dependency graph, [the planner](../ironmule/performance_plan.py)
   uses exclusive exposure. Shared time is reported separately. An uncovered gap
   alone cannot identify a GIL stall, a launch delay or an idle GPU.
2. **Estimate conditional limits.** [The resource model](../ironmule/resource_roofline.py)
   keeps compute, DRAM, cache traffic and link transfer separate. It distinguishes
   theoretical rates from independent calibration for a device and protocol.
   Service time for a fixed demand is bounded below by the largest applicable
   demand divided by its rate. An unknown demand stays unknown. Adding every
   channel time would charge overlapping work twice. Cache and bandwidth
   estimates need actual traffic evidence.
3. **Account for work that can change.** [Architecture and weight storage](../ironmule/performance_architecture.py),
   [active MoE experts](../ironmule/performance_moe.py) and
   [batch and attention demand](../ironmule/performance_work.py) condition each
   estimate on the model, quantization and load. A lower-traffic layout or a
   different algorithm gets a new demand estimate. For a known serial fraction
   `f` sped up by a factor `s`, the ideal whole-path speedup before extra
   costs is `1 / (1 - f + f / s)`. A conditional bound does not establish a gain.
4. **Price and rank.** The planner considers the expected whole-path saving,
   probability of a useful result, information value and upper resource costs.
   Missing or excessive cost, invalid probes and off-path work can block a
   proposal. [The learner](../ironmule/performance_learning.py) records
   predictions and observed effects. [The audit](../ironmule/performance_audit.py)
   checks prediction error. A favorable component or a simulator result confers
   no deployment authority.
5. **Keep the objectives separate.** [Service metrics](../ironmule/performance_metrics.py)
   distinguish total and per-user output rate, request rate, useful tokens within
   the service contract, first-token delay, end-to-end delay, memory and cost.
   Energy efficiency requires a measured energy input. Compare a Pareto frontier
   only across compatible configurations and measurement coverage. A frontier
   member can still fail a latency or accuracy requirement.
6. **Decide when to stop.** [The limit classifier](../ironmule/performance_limits.py)
   separates observed opportunity, diminishing returns, an exhausted search,
   insufficient evidence and proximity to a conditional limit. Vetoes alone
   cannot show a hardware maximum. The next experiment can change the algorithm
   or reduce work instead of tuning the same parameters.

## Reproduce the A6000 ranking experiment

From a source checkout with the CPU dependencies installed, run

```bash
OPENBLAS_NUM_THREADS=1 python -m lab.portable_gpu.dream_race_replay
```

This command uses [38 KB of anonymous numeric observations](../lab/portable_gpu/results/rtx-a6000-dream-race-20261229.json).
It does not contact a provider, compile a candidate, train on customer messages
or change serving state. It rebuilds the CPU policies and verifies the recorded
decisions **before** grading the mirrored runs. It checks the resulting scores
and the attribution against separate SHA-256 commitments. A different numerical
environment can fail this exact replay. The first seven hosts also have to match
the [earlier public inputs](../lab/portable_gpu/results/rtx-a6000-dream-inputs-20261226.json).

**What was measured.** The original direct probes used Qwen3.5-35B-A3B Q4_K_M
on RTX A6000 hardware. Four earlier hosts provided training history. Four later
hosts supplied three evaluation blocks each. Every block contains six actions
and a reverse pass. The actions vary stripe width (8, 16 or 32) and packing
(on or off). The pressure points include four simultaneous clients, mixed
and staggered first-token delays, elapsed times and decode costs at multiple
widths. This is a retrospective replay on the same GPU family. It cannot
establish transfer to a different architecture or a new HTTP generation.

**Budget.** Each strategy begins with stripe 8 and packing off. That direct
reference consumes one of four possible probes. Each block gives every policy
four times its reference duration. If the next probe exceeds the remaining
time, its measurements stay hidden and it consumes the time left. The mirrored
pass grades all policies equally. The random baseline enumerates all 120
orders after the common start. The alternate fixed-opening analysis allows
four probes with a shared generous clock. Neither analysis includes GPU setup,
download or lease charges.

| Strategy | Mean excess log cost, lower is better | Best choice in the reverse pass | Mean completed probes |
| --- | ---: | ---: | ---: |
| Learned ranking | 0.009739 | 2/12 | 3.08 |
| No prior history | 0.009248 | 2/12 | 3.08 |
| Previous Dream | 0.009204 | 4/12 | 3.17 |
| Grid search | 0.009204 | 4/12 | 3.25 |
| Coordinate search | 0.010347 | 3/12 | 3.08 |
| Fixed from training data | 0.009723 | 2/12 | 3.25 |
| Widest stripe heuristic | 0.010794 | 3/12 | 3.08 |
| Random, mean across permutations | 0.009658 | 21.67% | 3.17 |

[Scoring](../lab/portable_gpu/dream_performance_race.py) measures the excess
worst-axis log cost of the selected action over the best action in the reverse
pass. It averages blocks within each host and weights hosts equally. These are
diagnostic losses. No entry is a throughput percentage or a qualified win.
A direct improvement in all eight dimensions was possible in only four blocks.
This leaves the time and cost per **qualified** gain unknown.

**Decision.** Keep the learned ranking disabled. The full history and the cold
policy visited the same probes in all 12 blocks under the time limit. The
[decomposition](../lab/portable_gpu/dream_performance_regret.py) attributes
0.002270 of the 0.009739 mean loss to candidates the policy never opened, and
0.007469 to its choice among the candidates it saw. Ranking deserves the next
test. This describes where the loss occurred and leaves its cause open.

On the same two observations per block, forecast error for zero, one, two and
four training hosts was 0.005234, 0.006883, 0.006446 and 0.005876 respectively.
The largest history failed to improve on the cold start. Even if all four test
hosts had preferred the same rule, the smallest one-sided sign-test probability
would be 1/16. That is insufficient for the existing simultaneous comparison
against seven alternatives. Additional independent hosts would be needed for
promotion. Replaying the same rows cannot create more independent observations.

### Can a different final choice reduce regret?

The [follow-up](../lab/portable_gpu/results/rtx-a6000-dream-rank-20261230.md)
keeps the original learned search, including probes cut short by the clock.
It changes only the choice among completed probes. All methods below saw the
same rows at the same time. The comparison with the seven earlier controls
keeps their own search orders and the same time limit.

The [CPU ranker](../lab/portable_gpu/dream_rank_transfer.py) predicts how far
each action would move the worst-axis log cost from the reference in the
reverse pass. It removes each action's training mean, fits one regularized
correction across eight input metrics and adds the mean back. The earlier
V67 fit regularizes slopes and action offsets together. Another check uses
the original forecasts for the cheapest setting on each metric across all
six actions. An unopened action stays ineligible in every case.

| Decision on the original search path | Excess log cost | Mean absolute prediction error | Reference choices out of 12 | Regressed on any axis |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.009739 | 0.012309 | 6 | 6 |
| Earlier V67 fit | 0.008763 | 0.011483 | 5 | 6 |
| Six forecast minima | 0.009739 | 0.012298 | 6 | 6 |
| Training means alone | 0.009723 | 0.011766 | 12 | 0 |
| Direct fit, one training host | 0.008755 | 0.014799 | 7 | 5 |
| Direct fit, two training hosts | 0.010973 | 0.013825 | 9 | 2 |
| Direct fit, four training hosts | 0.009723 | 0.011893 | 12 | 0 |

**The new fit stays disabled.** Under the original clock the four-host
fit never changed the decision made from the training means alone. Always
keeping the reference avoided regressions by construction. The four-host
fit lost to the average random search on mean loss and beat it on two of
four hosts. Giving every search four completed probes reduced the fit's
loss to 0.007183 versus 0.008835 for the original. It changed one decision
from the reference and that choice regressed on at least one metric.
These are retrospective checks on direct probes. None establishes a new
HTTP generation or a token-rate gain.

Reproduce the two clocks, the full comparison and the independent replay
of the original decisions with

```bash
OPENBLAS_NUM_THREADS=1 python -m lab.portable_gpu.dream_rank_transfer_replay
```

## Where the 55-token pair spent time

Recompute the original counts and forecasts with

```bash
python -m lab.portable_gpu.dream_moe_replay
```

[The input](../lab/portable_gpu/results/rtx-a6000-moe-clock-20261221.json)
contains anonymized measurements from the 21 December CUPTI study of
Qwen3.5-35B-A3B Q4_K_M on one RTX A6000. The ordered markers include
the wave, local index, phase, token and logit counts, wall and occupancy
counters in nanoseconds. The family columns give call count, work,
covered time and exclusive time. The archive also includes sorted
per-layer marginal counts and aggregate shape features from the CPU
excerpt. It contains no prompts, model weights or GPU expert assignments.

Across 152 native windows the 369,399 calls occupied 3,801.312371 ms
in a total of 4,552.690974 ms. The raw duration sum counted 1.751700 ms
twice. Multiple kernel families shared 0.944254 ms. That shared time
belongs to none of their exclusive totals. No GPU event covered the
remaining 751.378603 ms. The archive cannot separate CPU computation,
queueing, launch overhead or synchronization inside these gaps.

The first seed selected a family by total exclusive time and another
by frequency. Here is their exclusive exposure on the second seed.

| Phase | Selected by time | Exposure | Selected by count | Exposure |
| --- | --- | ---: | --- | ---: |
| Prefill | Q4 gate and up, J=8 | 367.643 ms | Other kernels | 160.127 ms |
| Decode | MMVQ | 315.214 ms | Other kernels | 195.154 ms |

This retrospective check identifies the largest recorded family in both
phases. It does not reconstruct the complete HTTP critical path. For the
twelve 55 + 55 prefill windows, Q4 gate and up accounted for 178.307176 ms
of 588.798118 ms. If that part alone took half as long, all of it were
serial and there were no overhead, these windows would shrink by 15.14%.
Actual savings remain unknown. The conditional bandwidth calculation uses
one cold read per active weight and the nominal 768 GB/s rate. The trace
contains no DRAM counters or cache hit rates.

The MoE predictor used 70 CPU graphs across three layers after excluding
55 and 110 tokens. It fitted timing coefficients to 25 first-seed windows,
sealed its forecasts and graded all 45 unused windows separately. The
second seed contains 35 windows, including ten at unseen lengths. Its six
110-token windows are a subset of those ten. The remaining ten unused
windows come from the first seed. This split checks shape transfer on
one device. It cannot certify transfer to a different device.

| Second-seed panel | Count | Token count MAE | Expected tile count MAE |
| --- | ---: | ---: | ---: |
| All J=8 windows | 35 | 0.4377 ms | 0.5994 ms |
| 55 and 110 tokens | 10 | 0.8929 ms | 1.5077 ms |
| 55 + 55 only | 6 | 0.3998 ms | 1.4596 ms |

Keep the tile model disabled. Its independent-token assumption and the
transfer from three CPU layers to 39 GPU projections remain hypotheses.
The data cannot show which assumption caused the error.

## Does a host cost model choose better experiments?

The [CPU tile study](LAB.md#2026-12-30--reusing-one-activation-tile-across-both-row-halves)
compares four changes to a fixed eight-column control. Nominal labels can
produce exactly the same ordered calls. The comparison collapses these to
the first representative and excludes the control itself from search.

The training block comprises four 52-token and four 110-token inputs. The
first four have one distinct alternative each. The last four have four
each. A separate set uses 2, 7, 17, 43, 65, 101, 171 and 256 tokens with
independent synthetic assignments. Only four of these eight present a
choice among distinct alternatives. The measurement program and selection
rules were fixed before collecting training clocks. All candidate rankings,
predicted ratios and the conditional coordinate search were saved before
the first held-out timing.

The CPU model forecasts candidate duration in units of control duration.
Divide the number of 4-, 8- and 16-lane tiles by the number of original
tiles. Count two paired half owners as one 16-lane tile and one extra
packing operation. The 8-lane coefficient is one. For the other three,
use a ridge penalty of 0.05 around 0.75, 1.5 and 0.04. Each training panel
has equal total weight, divided among its distinct options. The response
is the median of eight ratios, including slowdowns. Clip the two fitted
tile costs to [0.125, 4] and the extra packing cost to [0, 1]. Report
errors per panel so that panels with many alternatives cannot dominate.

### Equal budgets on the held-out host inputs

Every method can inspect at most two different proposals or the entire
smaller search space. Each has 300 seconds per input across the measured
candidate and both control calls. No additional device trials. This is
a replay of the same observations. It excludes common preparation,
warmups, fitting and hash verification. The random baseline averages
all permutations. Grid search follows the table in the lab notes.
Coordinate search tries narrow first and adds pairing if that passes.
Otherwise it tries pairing alone. The fixed method ranks labels by mean
training gain. Native-first starts with both, then reuse. The lane count
method assumes half cost for four lanes and double for sixteen. The
no-history equation uses the three initial coefficients unchanged.

Gain is zero unless every required timing check passes. A passing option
gets its least favorable median saving across both clocks, both orders
and both controls. Regret is the gap to the largest such saving on that
input. Lower is better. The primary metric is first-choice mean regret.
A new policy must strictly improve that metric against every baseline,
avoid losing successes, avoid increasing two-choice regret or regret
on the four inputs with a choice, and match or improve the no-history
mean absolute error.

| Method | Regret after one | Regret after two | First probe passes | Time per success after two |
| :--- | ---: | ---: | ---: | ---: |
| Calibrated | 4.521 pp | 0.000 pp | 12.50% | 70.09 s |
| No history | 0.000 pp | 0.000 pp | 25.00% | 70.09 s |
| Lane count | 5.653 pp | 4.521 pp | 0.00% | 145.60 s |
| Training only | 4.521 pp | 0.000 pp | 12.50% | 70.09 s |
| Native first | 4.521 pp | 0.000 pp | 12.50% | 70.09 s |
| Grid | 5.653 pp | 5.237 pp | 0.00% | 144.77 s |
| Coordinate | 5.653 pp | 5.237 pp | 0.00% | 144.77 s |
| Random | 3.853 pp | 2.380 pp | 12.50% | 94.98 s |

Regret is in percentage points of control time. Time per success divides
all charged time by the number of inputs with a success, including the
cost of failed inputs in the numerator. The second probe is charged if
available even after a first success. For random order the ratio uses
the expected costs and expected count.

**Keep the untrained equation as the offline reference.** Calibration
reduced mean absolute ratio error from 0.15312 to 0.03976. Counting lanes
alone gave 0.33339. The fitted costs were 0.97132, 1.36363 and zero.
The zero penalty made Both and Reuse tie on all four inputs with a
choice. The fixed tie rule put Both first. The untrained model ranked
Reuse first. The learned first choice succeeded on one of eight inputs,
the untrained first choice on two of eight. Random order had lower
first-choice regret than the learned model. On just the four inputs with
a choice, first-choice regret was 9.042 pp for calibration, 7.706 pp for
random and zero for the untrained equation.

Forecasting the average cost ratio misses a key part of this decision.
For example, on panel 14 the median ratio across checks favored Both
(0.67588) over Reuse (0.69571). Only Reuse passed all the controls and
tail checks there. These results explain the ranking miss. They do not
establish why individual tail times varied. A future study of tail risk
needs fresh inputs. Reordering the same holdout would provide no new
evidence.


The [portable reader](../lab/portable_gpu/dream_column_replay.py)
reconstructs the fit and the complete search replay. The model was tested
on unknown routes on one CPU. It has no authority over serving, hardware
transfer or the separate vLLM experiment.

### Retain and recheck the experiment

A private journal can link the arithmetic check, eight training observations,
the frozen forecast, eight held-out observations and the final decision.
The [importer](../lab/portable_gpu/dream_column_memory.py) reconstructs all
nineteen records before one transaction. Each observation keeps both passing
and failing comparisons and the cost of each alternative. Coefficients and
the forecast precede the held-out records. The final record also links the
signed prediction errors. Repeating the import adds no records.

```sh
journal=$(mktemp -d)
python -m lab.portable_gpu.dream_column_memory "$journal" --import-archive
python -m lab.portable_gpu.dream_column_memory "$journal"
```

These are imported observations even when the CPU name matches. Recall
checks the content hashes, dependency order, full archive and derived
decision. A missing dependency, changed byte or partial graph stops the
import. Recovery uses a valid backup of the same journal. The conclusion
authorizes zero trials and carries no local qualification. This preserves
the measured rejection reasons without assuming their cause transfers.

### Diagnose the frozen decisions

Use the same journal to retrieve the position of each failed control,
the tied forecasts and the decision loss for every held-out input.

```sh
python -m lab.portable_gpu.dream_column_memory "$journal" --explain
```

This retrospective view excludes the labels that produced duplicate work.
The tail column covers p95 and the maximum, which coincide for eleven calls.
A case counts once even if the same failure appeared on both clocks.

| Distinct comparisons | Median only failed | Tail only failed | Both failed | Passed |
| --- | ---: | ---: | ---: | ---: |
| Training | 1 | 7 | 9 | 3 |
| Held out | 2 | 7 | 7 | 4 |

For panel 14, the first A in the A–B–A order vetoed Both. Its maximum
wall time was 376.69 ms against 278.13 ms. CPU time also regressed on that
check. The data cannot tell whether the excess came from a particular
instruction, competition for resources or some other cause.

For each order, clock and position, divide the ratio for Both by the
product of the ratios for Narrow and Pair. These ratios use each variant's
own control. A value below one means the combined change used less median
time than predicted by independent multiplicative effects. Among eight
panels with distinct alternatives, only panel 10 stayed below one in all
eight comparisons. The other seven had mixed signs. These correlated
observations justify testing tail risk on new inputs. They confer no
hardware approval or additional search budget.

## What this leaves open for G2

A token count and a kernel instruction count are weak substitutes for the
observed critical path. For a 55 + 55 pair, measure the projections and
the overlapping queue, transfer, synchronization and decode work on the
target host. Verify numerical agreement and actual kernel dispatch in isolation
before spending a full comparison on a new implementation. The last locally
qualified predecessor remains the reference. On a replacement machine, qualify
G1 again against its own controls before testing a successor. Both orders and
both controls, all retained tasks, token checks and latency guards still apply.
