# Packed prefill GEMM experiment

This optional Linux experiment tests cuBLASLt algorithms against PK2's
`cublasGemmEx` for Qwen3 32B on one visible SM80 GPU. Both paths use FP16
inputs, FP32 accumulation and FP32 output. The plugin excludes split-K and
algorithms requiring workspace. The main IronMule build leaves it disabled.

## Tune on the target GPU

Use a fresh private directory and an idle GPU with up to 2.4 GB free for
buffers plus CUDA and cuBLAS overhead. Run from the IronMule root in Bash.

```bash
exp=$(mktemp -d)
gemm="$PWD/lab/pk1/gemm"
nvcc -arch=sm_80 -O3 -std=c++17 -Xcompiler -fPIC -shared "$gemm/tune.cu" \
    -o "$exp/liblt.so" -lcublas -lcublasLt
(
    cd "$exp" || exit 1
    IRONMULE_LT_ROWS='224 240 264 420 441 480 960 1056 1600 1644 6400 6576' \
        python -c 'import ctypes, sys
sys.exit(ctypes.CDLL("./liblt.so").ironmule_lt_tune(b"lt.plan"))'
)
```

Choose up to 48 token counts from 64 to 8192. For each count and five
projection shapes, the probe times up to 24 candidates in three rounds.
A candidate with a median time at least 1.5% lower gets five extra paired
rounds. Adoption requires a 2% lower median and a maximum absolute error
divided by the maximum absolute reference value of at most 5e-5 on the
synthetic inputs. Only confirmed candidates undergo the error check.
Stop on nonzero exit or if no shape was selected. Keep the plan private.
It contains a GPU UUID and requires the same driver and cuBLASLt version.

## Test in a separate PK6 build

The patch requires the PK6 variant of `ggml-cuda.cu` with PK2 support.

```bash
python tools/build_ggml.py --dest "$exp/build" --cuda 80 --jobs 8 --env-file "$exp/env"
source "$exp/env"
tree="$IRONMULE_GGML_BINDINGS/vendor/llama.cpp"
patch -d "$tree" -p1 < "$gemm/pk6-lt.patch"
cmake --build "$tree/build" --target llama -j 8
export IRONMULE_LT_LIB="$exp/liblt.so" IRONMULE_LT_PLAN="$exp/lt.plan"
```

Keep the usual PK2 threshold (e.g. `export IRONMULE_CUBLAS_MIN_ROWS=128`)
identical in both tests. Start a fresh worker and look for
`IronMule: cuBLASLt plan engaged` in stderr. For a control run, unset
both variables and restart. Use separate clean state directories for the
comparison. `ironmule/prefill_trial.py` binds the SHA-256 digests of the
plugin and its plan to the machine key. Changing either file requires
requalification. Only load a library you built and trust.

At runtime the closest tuned token count within 5% supplies a candidate,
including a possible decision to retain stock. The other dimensions must
match. The plugin rechecks algorithm availability for the actual shape.
Missing matches, CUDA graph capture and unaligned buffers use the original
path. Numerical differences are possible. Check model outputs and measure
end-to-end performance on real prompts before accepting any local speedup.
