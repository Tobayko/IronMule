# Overlapping prompt weight conversion

This single-GPU CUDA experiment tests whether the next matrix can be converted during the current cuBLAS multiplication. It targets the PK5 build of llama.cpp at `4227c9b` in llama-cpp-python 0.3.16. Run these commands from the repository root in Bash. Use a separate tree without the experimental FP16 weight cache.

The lab patches require the source as it stood after PK5. In a fresh temporary build, reverse PK6 once if the builder installed it and remove its marker. Setting `IRONMULE_PK6=0` only changes runtime behavior and leaves the source modified. Keep this tree separate from the server build and use CMake for any rebuilds here.

```bash
set -e
experiment=$(mktemp -d)
python tools/build_ggml.py --dest "$experiment" --cuda 80 --jobs 8 --env-file "$experiment/env"
source "$experiment/env"
tree="$IRONMULE_GGML_BINDINGS/vendor/llama.cpp"
if [[ -f "$tree/.ironmule-pk6" ]]; then
    patch -R -f "$tree/ggml/src/ggml-cuda/ggml-cuda.cu" < native/ggml_patches/pk6/ggml-cuda.cu.diff
    rm "$tree/.ironmule-pk6"
fi
patch -f -d "$tree" -p1 < lab/pk1/overlap/overlap.patch
cmake --build "$tree/build" --target llama -j 8
```

Run matched IronMule measurements in separate processes with `IRONMULE_PREFILL_OVERLAP=0` (default) and `IRONMULE_PREFILL_OVERLAP=1`. The product gate does not track this experimental flag. Use separate fresh state directories, the same dispatch table, fixed PK2 threshold and identical prompt traffic. Check for `IronMule: consumed a prefetched weight` in the worker's native logs. For engine measurements read the `uint64_t ironmule_overlap_hits()` counter from the loaded `libggml-cuda.so` before and after each wave to confirm use. Discard conclusions about speed if the counter stays flat, generated output digests change, quality fails or memory runs out.

The first eligible matrix takes the ordinary path. Subsequent Q4_K or Q6_K weights use alternating buffers of at most 256 MiB each in the backend pool. The auxiliary CUDA stream waits for the previous consumer of its slot, then runs the existing converter. The main stream waits on the conversion event before consuming that slot. The last pending conversion joins the main stream before the buffers return to the pool. Reuse never spans graphs. Only direct graph evaluation with at least 64 prompt columns, PK2 active, contiguous immutable GPU weights and one visible GPU can enter. CUDA graph capture and replay retain ordinary behavior.

Use a single worker without concurrent parameter changes. The first allocation requires 2 GiB available. That check cannot guarantee space for later allocations. Measure wall time and peak memory because the auxiliary kernels can compete with cuBLAS for GPU resources.

## Optional Q6_K conversion

Apply `q6.patch` after `overlap.patch` in the same temporary tree. Mode 1 tests the kernel used in PK6. Both lab modes use `IRONMULE_Q6_VECTOR` here because PK6 has been removed. The test needs PyTorch with CUDA and about 1 GiB of free GPU memory plus the CUDA context.

```bash
patch -f -d "$tree" -p1 < lab/pk1/overlap/q6.patch
cmake --build "$tree/build" --target llama -j 8
so="$tree/build/bin/libggml-cuda.so"
LD_LIBRARY_PATH="$(dirname "$so"):${LD_LIBRARY_PATH:-}" python lab/pk1/overlap/check_q6.py "$so"
```

The check compares both kernels against the original CUDA converter on random blocks with finite FP16 scales, including signed zeros and subnormals. It checks every output bit and a guard region, then reports median kernel times. Run it on the target GPU before engine measurements.

Set `IRONMULE_Q6_VECTOR=1` for four half2 stores per lane or `IRONMULE_Q6_VECTOR=2` for one 16-byte store. Each warp decodes 256 values using FP32 multiplication and round-to-nearest FP16 output. Adjacent Q6_K blocks start 210 bytes apart, so packed input loads use two-byte alignment. With PK2 enabled the setting applies to eligible conversions on either stream, independently of `IRONMULE_PREFILL_OVERLAP`. Leave it unset or use `0` for the upstream converter. Restart the process between runs. Confirm the selected mode in the native log, then compare full engine throughput and output digests against mode 0 with all other settings fixed.
