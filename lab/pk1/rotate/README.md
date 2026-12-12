# Signed rotation for Qwen3-32B prefill

This is an opt-in Linux experiment for one NVIDIA A100 SXM4 80 GB and the
[Q4_K_M GGUF used in the A100 comparison](../../../docs/LAB.md#2026-12-11-a100-ironmule-only).
Use a dedicated GPU, a private state directory and a single immutable model.
The weights on disk stay unchanged. Automatic width selection stops at 32
streams. Choose a profile at build time. Each needs a dedicated 80 GB GPU.
The limit includes both prompt and answer and applies to each stream.

| Profile | Cached INT8 projections | Extra weight memory | KV | Token limit | First text |
| --- | --- | ---: | --- | ---: | --- |
| `rotate` (default) | FFN up and gate | 15.64 GiB | FP16 | 2,048 | after packed prefill |
| `chat` | FFN up, gate and down from 256 rows | 23.46 GiB | FP16 | 1,280 | when the shorter prompt finishes |
| `balanced` | FFN up and gate from 128 rows, down from 256 | 23.46 GiB | FP16 | 1,280 | when the shorter prompt finishes |
| `swift` | Same thresholds as `balanced`, shared FFN input | 23.46 GiB | FP16 | 1,280 | when the shorter prompt finishes |
| `short` (rejected) | FFN up, gate and down from 128 rows | 23.46 GiB | FP16 | 1,280 | when the shorter prompt finishes |
| `wide` | FFN up, gate, down and attention query | 25.96 GiB | Q8_0 | 2,048 | when the shorter prompt finishes |
| `bounded` (rejected) | FFN up, gate and 20 down matrices | 18.08 GiB | FP16 | 2,048 | when the shorter prompt finishes |

**Use `bounded` and `short` only to reproduce the failures.** Both passed startup
qualification but missed an arithmetic question with 32 clients.
See the [results and tradeoffs](../../../docs/LAB.md#2026-12-12-a100-signed-rotation-and-group-drafts).

Early streaming can cause a long pause after the first token while longer
requests finish prefill. The cache competes with the context and CUDA graphs
for memory. Stop other GPU jobs before running any profile.

## Run locally

From the repository root with the usual IronMule dependencies, a working CUDA
toolkit (tested with 12.8), CMake and `patch` installed, set `GGUF` to the model
path. The build downloads llama.cpp through its pinned Python source package,
applies the patches and checks the native counters. The default profile also
compiles a local plugin and tunes cuBLASLt. Use
`--dry-run` to inspect the steps first.

```bash
experiment=$(mktemp -d)
python lab/pk1/rotate/prepare.py --output "$experiment/build" --profile swift --jobs 8
source "$experiment/build/env.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m ironmule_cli setup --state-dir "$experiment/state" --mode server
python -m ironmule_cli serve --gguf "$GGUF" --state-dir "$experiment/state" \
  --agent on --no-thinking --api-key-env IRONMULE_COMPARE_LOCAL_KEY \
  --host 127.0.0.1 --port 8866
```

To reproduce another profile, use a fresh directory and change
`--profile swift` to the desired profile, e.g. `--profile chat`. Use a clean shell
without other IronMule overrides. Keep the comparison key
unset on this isolated loopback server. Wait for readiness. In another shell,
follow the [HTTP comparison](../../../docs/COMPARE.md#comparing-one-ironmule-server-with-the-a100-archive).
The comparison reads existing vLLM results. Keep the generated algorithm plan
local to the calibrated device and library versions. Start a fresh shell and
use a separate state directory and the ordinary build for a control.

## What changes

For a 5,120-channel row, split the channels into 40 groups. Each group uses
four sets of 32 channels spaced 256 positions apart. Apply the same deterministic
signs and 128-point Walsh–Hadamard transform to each input row and each weight
row. The orthogonal transform preserves the dot product before quantization.
The signs and mixing spread isolated large values across channels, following
the idea behind [QuaRot](https://arxiv.org/abs/2404.00456).

Each transformed row gets its own absolute maximum and signed INT8 scale.
[cuBLAS](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#cublasgemmex)
accumulates INT8 products in INT32. A CUDA kernel restores FP32 values with
both row scales and the normalization factor. This changes rounding and
can change tokens. For the 25,600 down-projection channels the down kernel uses 25 groups of
1,024 channels each and a different normalization. The worst possible absolute
accumulator is 412,902,400, within INT32. There is no model training step.

- `IRONMULE_ROTATE=1` selects eligible Q4_K feed-forward up and gate projections.
  Use `2` for up only, `3` for gate only, or `0` to disable rotation.
  Mode `4` adds the down projection to mode `1`. Mode `5` also adds attention
  queries. Mode `7` keeps the standard down projection below 256 rows even if
  the other projections use rotation. Modes `4`, `7` and `8` use FP16 KV for up
  to 1,280 tokens per stream. At larger limits they qualify Q8_0 KV against
  the FP16 reference. Mode `5` always tests Q8_0.
  Mode `8` shares a rotated activation between gate and up projections
  within one graph execution. Reuse requires the same tensor, buffer,
  element count, precision and CUDA stream. The extra workspace for
  8,192 rows is 40 MiB plus 32 KiB of scales. Qualification checks for
  actual reuse. The `swift` profile disables prompt prefix reuse and
  waits for 20 ms of quiet when collecting a burst.
  Mode `6` keeps FP16 KV and the usual query projection. In layers 0–19
  the down projection is cached. Later layers rebuild it in temporary
  storage only at 512 rows and above. Smaller calls in those layers keep
  the normal computation. The `bounded` profile switches off prompt prefix
  reuse to keep the rows of equal-length inputs aligned within a burst.
- `IRONMULE_CUBLAS_MIN_ROWS` sets the smallest eligible prompt matrix.
  The `chat` profile uses 256 rows. The others use 128. All profiles keep
  small decode steps on the ordinary path. For `rotate`, the [cuBLASLt tuner](../gemm/README.md) searches
  alternative kernels for the remaining prompt matrix multiplies. The other
  profiles leave those remaining operations on the ordinary cuBLAS path.
  Check `ggml.prefill_trial` in the server's `/health` response for the
  qualified INT8 projections and cuBLASLt status.
- Qualification disables both experiments for the reference. For each enabled
  method the candidate must execute the native kernel while scoring the text
  chunks. The numerical and factual checks still apply. The mode, threshold,
  native build, plugin digest and algorithm plan digest affect cache identity.
  At restart, IronMule checks the stored profile and launch counts for each
  approved cache layout. A missing or inconsistent result triggers another
  qualification using valid checkpoints where available.
  Even a fast cuBLASLt plan can fail if it has no eligible scored shapes.
  Keep a passing profile or return to the ordinary build in that case.
- Group drafts can use 32 rows for verification. The target model checks
  every proposed token. The optional collective history uses prior requests
  in this process. Do not mix independent trust domains in one worker.

## Independent device check

The check builds a dense CPU transform from parity, compares the quantized
coefficients and scales, and tests in-place dequantization of signed accumulator
bit patterns. It includes zero, constant, extreme and random inputs.

```bash
nvcc -O3 --use_fast_math -arch=sm_80 -std=c++17 lab/pk1/rotate/check.cu -o "$experiment/check"
"$experiment/check"
```

To check responses through overload and recovery after the comparison,
run `python -m lab.pk1.rotate.transition` in the second shell with no other
clients active. It sends a new request mix with 64-token limits at 1, 8, 32,
64, 8 and 1 clients. Each wave grades six seeded calculations, six seeded
extractions and six fixed facts. The report
contains timings and counts. A missing request, wrong answer, cancellation
or server error fails the check. These loads have no matching archive.

Run `python -m lab.pk1.rotate.holdout` after recovery to check 180 additional
answers. Each of ten waves submits nine arithmetic and nine extraction tasks.
The client excludes prompt texts already used in startup, the archive comparison,
the stress questions and the default recovery run. It stores only question IDs,
the prompt digest and counts. A miss returns a nonzero exit status.
