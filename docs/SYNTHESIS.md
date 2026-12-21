# Generating new CUDA programs from measurements

Two experiments expand the existing [Dream controller](GENERATIONS.md).
Both produce reviewable code in an isolated output directory. Neither can
change a serving pointer. The studies on 2026-12-18 used one NVIDIA A40
(SM86) and the existing Qwen3.5-35B-A3B Q4_K_M workload.

## From calibration grids to a CUDA reduction

The [program generator](../ironmule/reduction_synthesis.py) takes up to
64 complete calibration grids. Each grid has 90 cells for 18 launch shapes
and widths 1, 2, 4, 8 and 16. The solver minimizes the sum of log timing
ratios to the fastest median in each width, plus 0.02 per extra branch.
Dynamic programming determines where to split the width ranges. For each
distinct choice the compiler generates coalesced loads, a balanced tree of
comparisons in registers and a warp and block reduction. It preserves the
original rule that the lowest token ID wins ties. A nonfinite value rejects
the batch. The fixed measurement harness allocates workspace for 128
partitions even after a smaller launch.

The [lab command](../lab/portable_gpu/synthesis_lab.py) verifies the study
journal, uses the last admitted reduction for its control and generates
both CUDA translation units again inside a separate process. It passes
fixed arguments to NVCC. A fresh temporary directory holds the compiled
libraries. The process does not load source from a proposal file. Its
isolation is intended for bounded generated code, not for untrusted native
programs. Use an isolated GPU worker with CUDA 12.8 and the environment
from [CUDA Dream setup](CUDA_DREAM.md#reproduce-the-experiment).

```bash
python -m lab.portable_gpu.synthesis_lab "$STUDY" --out "$FRESH_DIRECTORY"
python -m lab.portable_gpu.synthesis_lab "$STUDY" --replay "$FRESH_DIRECTORY"
```

The second command is CPU-only. It regenerates the source, imports the
separate private export into a temporary journal, matches artifacts and
recomputes the comparisons from individual timings. Leave the private
experience directory and keys on the measuring host. Only the two .cu
files, report.json and experience.zip are needed alongside the source study
for replay. Replaying a portable export checks consistency and provides
no proof of the machine's identity.

### A40 result

The 360 calibration entries produced three branches.

| Rows | Threads | Partitions | Loads per tree |
| --- | ---: | ---: | ---: |
| 1 | 512 | 128 | 4 |
| 2–8 | 256 | 32 | 8 |
| 9–16 | 256 | 128 | 8 |

The controller compiled and executed this code and the 256 × 64 reference.
Each matched 816 row results against NumPy, including ties, signed zeros,
extreme values and a subnormal. Each rejected 288 batches containing a NaN
or infinity. Timings use deterministic synthetic FP32 logits of length
248,320 and include copying the chosen token back to the CPU. They exclude
language model execution. Each arm measures 41 repetitions after a warmup.
Positive percentages mean a lower median time against the faster control.

| Rows | A/B/AA | B/A/AA |
| --- | ---: | ---: |
| 1 | −1.46% | −1.68% |
| 2 | −38.29% | −69.72% |
| 4 | −2.52% | −0.72% |
| 8 | −2.11% | +4.05% |
| 16 | +3.57% | +3.06% |

The proposed program loses substantial time at width 2. It remains a
negative training example. No HTTP speedup or promotion follows from this
experiment.

### Compiling the standalone reduction for five targets

The [offline checker](../lab/portable_gpu/cuda_check.py) accepts
`--arch 80`, `86`, `89`, `90` or `120`. It defaults to SM86. Install
`nvidia-cuda-nvrtc-cu12==12.8.93` and `nvidia-cuda-nvcc-cu12==12.8.93`
in a private directory. Set `IRONMULE_NVRTC_ROOT` to the absolute path of
its `nvidia` subdirectory. To regenerate the device code from one complete
G1 calibration, set `CALIBRATION` to the corresponding `calibration.json`
and run from the project root.

```bash
mkdir reduction-check
python - "$CALIBRATION" <<'PY'
import json
import sys
from pathlib import Path
from ironmule import reduction_synthesis as s

cal = json.loads(Path(sys.argv[1]).read_bytes())
program = s.plan([cal["timings"]])
Path("reduction-check/reduction.cu").write_bytes(s.device(program))
PY
for sm in 80 86 89 90 120
do
    python -m lab.portable_gpu.cuda_check reduction-check/reduction.cu \
        --arch "$sm" --ptx "reduction-check/sm_$sm.ptx" \
        --cubin "reduction-check/sm_$sm.cubin" || exit 1
done
```

NVRTC targets `compute_N` and ptxas targets `sm_N` for the same number
`N`. The checker reads the PTX target, ptxas entry report and ELF64
header before writing either output. It requires CUDA machine code 190.
With this toolkit SM80 through SM90 use OSABI 51, ABI version 7, with the
SM number in the low byte of `e_flags`. SM120 uses OSABI 65, ABI version 8,
with the SM number in the second byte and 2 in the low byte
(`0x06007802` in the observed cubin). Unknown formats fail the check.

The 2026-12-19 offline check used 90 timings from one G1 calibration.
The generator emitted three distinct reduction kernels and one final
kernel. All four entries compiled and assembled for each of the five
targets. This covers the standalone device translation unit only. No
kernel ran, no model was loaded and no serving configuration changed.
Device correctness and end-to-end qualification require separate runs.

## From expert routing traces to an input-processing proposal

CUPTI observed 8,964 kernels over four warmed pairs of 149-token requests
on the admitted G1 build. The fused Q4_K multiplication at tile width 16
took 95.772 of 299.933 ms of summed GPU kernel time across 156 calls.
Its grid had 405 columns and eight row tiles. The next step targets this
specific branch. Other tensor types, non-fused paths and Stream-K keep
their existing launch mapping.

The profiling child recorded only expert numbers and inactive tiles for
six held-out input pairs (seeds 13–18), 39 layers each. The first
instrumented attempt hit the CUDA graph stream-capture restriction.
The child was restarted with graphs off solely to read the routing
metadata. The training and holdout traces come entirely from the fresh
process. Times from that probe are excluded. There are 117 training and
117 disjoint holdout traces.

The [layout generator](../ironmule/expert_layout.py) interleaves three
row-index bits among six low-order block-index bits. It derives the
column-index expression from the unused bits and masks the final partial
strip. For each window of 16 blocks the proxy counts distinct weight tiles
twice, distinct activation tiles once and one unit per padding block. It
ranks 20 possible mappings on the training set and tests the winner once
on the holdout. Only a strict improvement on both emits a patch.

```bash
python -m lab.portable_gpu.layout_dream "$LLAMA_SOURCE" routes.json "$FRESH_DIRECTORY"
```

The command checks the pinned header, never writes it, and emits the
candidate diff, device indexing check and a manifest. The selected bits
were 0, 1 and 2. Proxy costs went from 579,068 to 427,977 on training
and from 582,174 to 431,284 on holdout. These counts are **not elapsed
time**. CPU tests ran every generated expression against its expected
tile coordinates, including ragged launches. NVRTC and ptxas accepted the
selected indexing expression. NVCC 12.8.93 also compiled the entire original and modified
`mmq-instance-q4_k.cu` translation units for SM86. Both object files
exposed the same 192 `mul_mat_q` signatures, including the fused Q4_K
specialization seen in the profile. This was an offline compile using
G++ 14.2 and a private copy of Debian 12 glibc headers to avoid a host
math declaration conflict with CUDA 12.8. Full service linking, numerical
device checks and a matched GPU performance study remain open.

For the optional offline device check, install the NVIDIA Python packages
`nvidia-cuda-nvrtc-cu12==12.8.93` and `nvidia-cuda-nvcc-cu12==12.8.93` into
a private directory. Set `IRONMULE_NVRTC_ROOT` to its absolute `nvidia`
subdirectory. The tool uses NVRTC and ptxas without launching a kernel.

```bash
python -m lab.portable_gpu.cuda_check "$FRESH_DIRECTORY/index.cu"
```

## Testing the fused Q4_K specialization in isolation

The [layout laboratory](../lab/portable_gpu/layout_lab.py) checks the
original study with the generation verifier, takes its last approved
reduction as the parent and requires an unchanged upstream MMQ path.
A portable winner supplies context only. It gives the worker no right
to serve. The laboratory checks a manifest of 128 headers from the
llama.cpp tree bundled with llama-cpp-python 0.3.38, makes a private
copy and regenerates the proposed header. The two programs compile
from that copy with the same fixed [CUDA worker](../lab/portable_gpu/mmq_oracle.cu).
The worker instantiates the original host launcher and the fused Q4_K
kernel at J=16 with Q8 inputs. Its small context implements only the
services needed by this specialization. A build has 120 seconds and
each execution has 60 seconds. The runner cleans up its process group
and temporary programs and never edits the reference tree.

### What the data can establish

Each of the 234 recorded traces contains 149 seam positions and 256
possible expert tails. Exact per-expert counts and tensor values were
never recorded. The [inverse solver](../lab/portable_gpu/route_fixture.py)
finds one compatible allocation of 2,384 slots to experts. Each expert
can own at most 298 slots. The solver tracks feasible cumulative totals
and inverts the upstream tile assignment. The independent forward
check reproduced all 234 sets of labels. The selected holdout patterns
at indices 0, 60 and 74 have 213, 246 and 267 active tiles respectively.
The reconstructed extents, shuffled output indices, gate/up weights
and activations are synthetic. They cannot recover the original prompts
or establish the latency of a language model.

The C++ worker packs Q4_K and Q8_1 data and computes each SwiGLU result
with scalar integer dot products of length 2,048. The independent
[Python implementation](../lab/portable_gpu/layout_oracle.py) constructs
the mathematical inputs directly and uses matrix multiplication. The
maximum sum of absolute products is 4,773,888, below the exact integer
limit of float32. The scalar results must agree with the independent
values within 1e-8 absolute plus 1e-6 relative error. A first draft
carried the scale sequence across weight rows. An independent scalar
check caught it. The corrected fixture restarts the sequence at every row.

### Running and replaying

Use a clean pinned llama.cpp tree for LLAMA_SOURCE, the four-trial
TTFT study for STUDY and the recorded routing archive for ROUTES.
Point PATH at a trusted NVCC installation with CUDA and cuBLAS headers.
The offline pass and replay use no GPU. Only the compiler step needs NVCC.

```bash
export OPENBLAS_NUM_THREADS=1
python -m lab.portable_gpu.layout_lab "$STUDY" "$LLAMA_SOURCE" "$ROUTES" --offline "$NEW_RESULT"
python -m lab.portable_gpu.layout_lab "$STUDY" "$LLAMA_SOURCE" "$ROUTES" --replay "$NEW_RESULT"
```

The 2026-12-19 offline pass on Linux x86-64 used NVCC 12.8.93 with
the private Debian 12 headers described above. Both standalone
executables linked. Their CPU paths returned identical bits for
3 × 2,384 × 512 = 3,661,824 values. All agreed with the independent
calculation. The two programs share the packed CPU path. This result
tests the fixture and oracle. No GPU tensor computation took place.
A separate C++ test ran the generated host and device index clauses
on CPU coordinates and checked that each tile is visited exactly once.
This includes the selected mapping and a padded mapping, plus fallback
cases for other device classes, tensor types, fusion modes and tile sizes.

For a separate synthetic device experiment use the following only on
one isolated SM86 GPU with the CUDA driver on the system loader path.

```bash
python -m lab.portable_gpu.layout_lab "$STUDY" "$LLAMA_SOURCE" "$ROUTES" --device "$NEW_DEVICE_RESULT"
```

The device path checks the device UUID digest and reads the actual grid,
block dimensions and shared memory from the captured CUDA graph node.
For bits 0, 1 and 2 the generator must change 405 × 8 × 1 to 3,240 × 1 × 1.
A silent stock launch fails. All 512 output rows of every routed slot
must be finite and match both independent references to 2e-7 absolute
plus 3e-5 relative error. The complete arrays must also agree bitwise
across direct and captured execution and all six workers. Each worker
performs eight warmups and 41 CUDA-event timings per case. It poisons
the destination before each timed launch and checks the copied result
and adjacent guards afterwards, outside the timed interval. These guards
detect nearby writes. They cannot rule out invalid reads or races.

The two orders A/B/AA and B/A/AA each use the faster control median
per case. There is no HTTP throughput or TTFT record in this experiment.
A portable export contains one observation with the numerical arrays.
Replay checks hashes, recalculates every reference value and compares
the launch evidence and recorded timings. It verifies consistency, with
no claim of hardware authentication. Never transfer private keys or
the local database. Only report.json and experience.zip are needed with
the original study, source and routing file. A full service build,
device evaluation and independent HTTP qualification are still open.

### Measuring the generated layout inside Dream

The instrumented variant uses the same block mapping. A single thread
increments a device counter once per remapped grid. The counter advances
during CUDA graph execution. Recording a graph must leave it unchanged.
The [generator](../ironmule/layout_codegen.py) pins the complete generated
header separately for each of the 20 expressions.

For a standalone offline build use a fresh output directory.

```bash
python -m lab.portable_gpu.layout_lab "$STUDY" "$LLAMA_SOURCE" "$ROUTES" --instrumented --offline "$NEW_RESULT"
python -m lab.portable_gpu.layout_lab "$STUDY" "$LLAMA_SOURCE" "$ROUTES" --replay "$NEW_RESULT"
```

New instrumented tests use `mmq-layout.v3`. Both isolated programs
include the pinned CUDA graph header and use the service build's
release, fast-math, graph, extended-lambda and position-independent
code options. The fused activation contains an exponential and a
division, so differences in math settings matter. A local generation
requires this protocol and a device result.

Replay selects the protocol from the receipt and still reads
`mmq-layout.v1` and `mmq-layout.v2`. In v2 and v3 a device run reads
the counter before launch, after the direct kernel, after capture,
after eight warmups and after 41 timed replays. For each of the
three cases, the required offsets are 0, 1, 1, 9 and 50. Readbacks occur
outside the timed interval. Each new candidate process starts at zero
and must finish at 150. An offline record must contain no such readings.

[Dream](GENERATIONS.md#generating-a-fused-q4_k-layout) runs its own
isolated device experiment against a local champion before the first
35B probe of that layout. The experimental inputs are synthetic even
when the tile labels came from a production model. The isolated controls
always use the upstream MMQ header. The HTTP controls use the current
champion, which can itself contain an earlier generated layout. These
comparisons answer different questions and keep separate records.

## Training an exact-row probe

The [offline controller study](../lab/portable_gpu/training_history.py)
replays pinned measurements from private archives. Supply the trusted
index and digest independently. The primary folders under `ROOT` are
`mixed-{cuda,pair,dual,adaptive,stagger-retry,retained,join,fifo,tail,early,odd}/analysis`.
The external check uses `a6000-retest/analysis` and `burst-35b/analysis`.
Each folder needs the original measurement and audit JSON files and their
cumulative transfers. Each JSON index maps study names to SHA-256 digests
of measurement.json. Primary names omit the mixed- prefix. Neither index
contains device identifiers. A transfer contributes only its newest trial.

```bash
args=(--root "$ROOT" --index "$INDEX" --sha256 "$DIGEST" --store "$PRIVATE")
python -m lab.portable_gpu.training_history "${args[@]}" > comparison.json
python -m lab.portable_gpu.training_history "${args[@]}" \
    --external "$EXTERNAL" --external-sha256 "$EXTERNAL_DIGEST" > transfer.json
python -m lab.portable_gpu.width_probe "${args[@]}" --nvcc "$NVCC" --output "$NEW_DIR"
```

Append `--restart` to either training invocation to require a matching
checkpoint. Use a private study directory on Linux. For a relocatable
CUDA toolkit the optional `--system-headers` points to a compatible system
include directory with an x86_64-linux-gnu subdirectory. The compiler runs
in an isolated temporary directory with fixed flags. Generated shared
libraries are discarded without being loaded.

The [calibration comparison](../lab/portable_gpu/kernel_prior.py)
separates increasing the number of training studies from changing the
estimator. The [repeat predictor](../lab/portable_gpu/repeat_learning.py)
uses centered log timings within a six-setting sweep, one ridge slope and
six offsets per metric. It minimizes the worst predicted gap to the fastest
option across the four-client and mixed tails, the separate 7+9 tail,
elapsed times and three decode groups. Later ranks score the actual reverse
sweep. A flat forecast breaks ties by fixed action order. Repetitions
share one device and do not count as additional independent studies.

The [local model](../lab/portable_gpu/local_shape_learning.py) estimates
the fraction of each width's shift on a new device that persists after its
first calibration. The [probe generator](../lab/portable_gpu/width_probe.py)
takes the best aggregate prediction on the eight training devices. It
keeps an exact row count for exploration only if every training device's
median candidate-to-parent time ratio times 1.02 is below one. This is a
new hypothesis after observing the retrospective results. No outcome from
the held-out files enters the fit. Generated sources use the original
partial and final kernels, a constant maximum scratch allocation and a
host-side equality test. All unlisted row counts keep the parent shape.
The measured reduction width is the number of logits rows in a native
call. It need not match the number of clients. The program lacks a
serving entry point. Before any production change, require a fresh device
oracle and paired timings, followed by full local qualification against
the latest G1 in both HTTP orders including both controls.

## Learning after a failed first generation

The [A6000 follow-up](WIDTH_HANDOFF.md) documents the measured exact-eight
kernel, the limits of its HTTP results, and how to generate a diagnostic
from a verified first-generation veto using the CPU model and Dream.
