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
