#!/usr/bin/env bash
# pod start command: build, tune W4R, then profile_wave.py in the served IP1 + PS1 + PK6 configuration
set -uo pipefail
mkdir -p /work/out; cd /work/out && (python3 -m http.server 8000 > /dev/null 2>&1 &)
exec > /work/out/run.log 2>&1
date -u; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd /work/IronMule
VLLM=0 JOBS=16 bash lab/rp/setup.sh 89 > /work/out/setup.log 2>&1; echo "setup rc=$?"
T=$(ls -d ~/.cache/ironmule/ggml/ironmule/cuda/llama_cpp_python-0.3.16)
export IRONMULE_GGML_BINDINGS=$T LLAMA_CPP_LIB_PATH=$T/vendor/llama.cpp/build/bin PYTHONPATH=$PWD IRONMULE_KG=0
G=/models/Qwen3-32B-Q4_K_M.gguf
python -m ironmule.w4_kernels --gguf $G --out /work/w4 > /work/out/w4_tune.log 2>&1; echo "w4 tune rc=$?"
eval "$(grep '^export IRONMULE_KG_LIB' /work/out/w4_tune.log)"
IRONMULE_W4_INPLACE=1 IRONMULE_PS1=1 IRONMULE_PK6=1 IRONMULE_GGML_UBATCH=8192 IRONMULE_CUBLAS_MIN_ROWS=33 \
  python lab/l40s_theory/profile_wave.py $G /work/out/profile.json > /work/out/profile.log 2>&1; echo "profile rc=$?"
date -u; echo ALL-DONE
