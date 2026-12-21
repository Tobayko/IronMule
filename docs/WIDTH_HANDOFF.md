# A6000 qualification and learning after a veto

## Evidence from 21 December 2026

Both studies used Qwen3.5-35B-A3B Q4_K_M with the same model digest and two
workload seeds. The three arms ran in orders A, B, AA and B, A, AA. A and
AA each ran a control. Comparisons use the faster control for throughput
and the lower value for latency in each order. G1 must qualify against the
original on the current system. G2 needs that local G1 for both controls.
The copy and mixed workloads have separate records. Each full comparison
includes 636 graded responses across the six arms, with repeated tasks.

| Study and comparison | Copy output tokens/s, B | Mixed output tokens/s, B | Mixed change | Mixed p95 time to first token, B |
| --- | --- | --- | --- | --- |
| V18 G1 vs original | 410.56 / 407.31 | 110.30 / 107.56 | +24.15% / +14.92% | 378.86 / 369.48 ms |
| V18 proposal 1 vs G1 | 426.24 / 426.76 | 113.93 / 112.41 | +5.86% / +3.77% | 356.75 / 362.60 ms |
| V18 proposal 2 vs G1 | 424.28 / 427.39 | 113.47 / 107.39 | −0.25% / −6.41% | 365.58 / 368.74 ms |
| V18 proposal 3 vs G1 | 426.19 / 425.78 | 111.44 / 110.48 | −1.98% / −0.72% | 372.97 / 377.01 ms |
| V19 attempted G1 vs original | 382.75 / 379.07 | 72.10 / 77.34 | −9.18% / +1.26% | 486.20 / 461.88 ms |

The [V18 results](../lab/portable_gpu/results/rtx-a6000-width-20261221.json)
and [V19 results](../lab/portable_gpu/results/rtx-a6000-handoff-20261221.json)
include both controls for each order. The arrays contain A, B, AA and the
percentage improvement against the stronger control. These are aggregate
summaries. The complete private archives support raw replay.

V18 used an AMD EPYC 7543 host. All 2,544 responses matched. G1 passed.
The first successor lost throughput at two clients, increased median
first-token time at eight and fell short of the overall first-token target.
The other two lost mixed throughput. The independent Watcher rejected all
three, started a learning pause and left the successful parent in the
journal. Restart and rollback checks passed. The experiment ran privately.

V19 used an Intel Xeon E5-2683 v4 host. All 636 responses matched. The
original achieved 354.72 / 355.97 copy tokens/s and 79.38 / 76.38 mixed
tokens/s. G1 lost median first-token latency at both two and four clients
in both orders. The final two-request mixed wave lasted 183.80 / 185.18 ms
against 146.38 / 145.16 ms for the faster control for that wave. This
comparison alone cannot identify the cause. The journal stayed at generation
zero. No G2 screen, G2 HTTP trial or G2 recovery audit ran in V19.

The standalone CUDA kernel reduced time for eight logits rows by 6.16% /
6.00% in V18 and 5.44% / 19.92% in V19. The V18 worker counters show the
specialized path ran in eight-client copies and never in mixed requests.
The V19 kernel measurement was isolated. Changing scheduling alongside the
kernel prevents causal attribution of the HTTP results to the kernel.
There is no matched 35B vLLM reference. The README reports the archived
A100 comparison separately.

## Private control flow

The exact-eight implementation keeps the 256-thread, 64-partition reduction
except for an exact eight-row invocation, where it uses 128 partitions.
The original, G1 and both controls keep their own frozen binaries. A
width-specific worker counter is checked on every qualifying candidate.

After the three V18 vetoes, the [feedback reader](../lab/portable_gpu/width_feedback.py)
replays the entire study. Among the 36 uniform probes, 35 lost at width
two against the faster control. Three of six first mixed waves missed at
least one possible pair. Two of these showed early writes. Arrival at the
worker requires separate evidence. The next search can spend unused slots
on two-row controls while keeping both packing modes, the matched no-burst
probes, repetitions and the 30-observation ceiling.

When assigned, the private scheduler starts one short prefill and then
groups untouched prompts with incoming work at the next ordinary poll.
The model-free tests exercise the scheduler, cancellation, recovery and
the Watcher. A manual CPU layout replay on the 0.8B model preserved all
32 continuations and stop reasons for 2+14 and 7+9. Both layouts needed
11 decode calls versus 12. This is a mechanics check. On a qualified GPU,
the [forced releases](../lab/portable_gpu/handoff_probe.py) must preserve
all token and stop digests on the frozen binary. The independent
[HTTP verifier](../lab/portable_gpu/handoff_watch.py) checks actual events.
A scripted release cannot count as a real mixed activation.

## Generate a diagnostic from a rejected first generation

Use the final source tree with the CPU dependencies and the Rust Dream
planner built. Supply the trusted digest independently of the input ZIP.
For the V19 measurement the input is the G1 bundle inside its evidence
archive. The two measurement archives have their own replay instructions
and source snapshots.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
python -B -m lab.portable_gpu.veto_probe "$G1_ZIP" \
  b392bf9e13193b6a74e43aa678cdb2547ccea165e90067c29b8a4142647188a1 \
  --nvcc "$NVCC" --output "$NEW_DIRECTORY"
```

For a split CUDA toolkit, supply the matching system include tree with
`--system-headers`. The [probe generator](../lab/portable_gpu/veto_probe.py)
checks the bundle, contiguous decisions, raw comparisons, hardware, local
calibration protocol and current journal state. It accepts only an open
sequence of first-generation vetoes on this model and GPU class. It replays
the failed trials and their real durations in a temporary Dream model.
There is no live memory import. Every failed shape remains excluded.

Two- and four-client regressions in both orders nominate widths to investigate.
The number of logits rows in a native call can differ from the request count.
For each nominated row count, both the fitted time ratio and every recorded
calibration ratio must be below 0.98 relative to the calibration default of
256 threads and 32 partitions. This filter only prioritizes experiments.
The observations used for fitting also enter the filter.

The V19 replay used 90 calibration cells. The seeded 256×64 proposal had
failed, and Dream selected 128×128 after learning the veto. The new
standalone program changes only rows two and four. All other rows retain
256×32. Both libraries compiled and linked for SM86. The device code is
shared. A host predicate selects the launch. The libraries have no serving
entry point. There is no GPU timing or 35B speed claim for this proposal.

Before deployment, require independent numerical and timing probes on
fresh hardware, followed by a full local comparison against the original.
Only a qualified parent allows the two-order G2 comparison. Verify every
workload, latency and throughput gate, real activation, response grading,
restart and rollback before any promotion.
