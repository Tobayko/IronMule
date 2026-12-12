# Experimental prefill weight cache

For a single CUDA worker with immutable Qwen3-32B Q4_K_M weights, test whether repeated PK2 matmuls benefit from keeping some converted weights. This experiment targets the CUDA build of llama.cpp at `4227c9b` in llama-cpp-python 0.3.16, after IronMule's patches through PK5. The ordinary builder does not apply this patch.

Run these commands from the repository root in Bash with the usual IronMule CUDA build dependencies. Use a separate tree without the overlap experiment.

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
patch -f -d "$tree" -p1 < lab/pk1/experimental/f16-cache.patch
cmake --build "$tree/build" --target llama -j 8
```

With that library, run separate processes with these settings, a new product state directory per setting and the same model, driver and workload. The experimental environment variables are read once and the product's normal gate cache key does not include them.

| Environment | Operation |
|---|---|
| `IRONMULE_F16_CACHE_MIB=0` | Control, the default |
| `IRONMULE_F16_CACHE_MIB=8448` | Cache Q6_K matrices first encountered in prefill |
| `IRONMULE_F16_CACHE_MIB=14336 IRONMULE_F16_CACHE_Q4=1` | Also admit Q4_K matrices in execution order |

The slab belongs to one CUDA weights buffer per process. Only full contiguous non-view matrices on the current GPU qualify. PK2 must be active, with at least 64 columns in the activation matrix. First use runs the existing conversion and waits for that stream before sharing the copy. CUDA graph capture bypasses the cache. A GGML buffer write after insertion disables reuse for the rest of that buffer's lifetime. Memory is released with the buffer. Do not use this experiment for training, direct device-side weight writes or concurrent parameter edits.

The ceiling is 32,768 MiB. The first allocation requires an additional 12 GiB free and otherwise falls back to transient conversions. Later KV growth or other processes may still exhaust device memory. Record peak memory, cold startup cost, steady-state prefill and full HTTP timing separately. Check the log for `IronMule: first fp16 weight reuse` or read the exported `uint64_t ironmule_f16_cache_hits()` in the serving process before and after the wave. A zero delta provides no evidence of cache use. Reject the result on any output digest difference against the same settings without caching, a failed quality check or an allocation failure.
