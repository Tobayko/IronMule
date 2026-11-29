#!/usr/bin/env bash
# L40S stacked-lever HTTP run (2026-11-29), the pod's start command. Results in /work/out, served on port 8000.
set -uo pipefail
mkdir -p /work/out
cd /work/out && (python3 -m http.server 8000 > /dev/null 2>&1 &)
exec > /work/out/run.log 2>&1
date -u; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd /work/IronMule
VLLM=0 JOBS=16 bash lab/rp/setup.sh 89 > /work/out/setup.log 2>&1; echo "setup rc=$?"
T=$(ls -d ~/.cache/ironmule/ggml/ironmule/cuda/llama_cpp_python-0.3.16)
export IRONMULE_GGML_BINDINGS=$T LLAMA_CPP_LIB_PATH=$T/vendor/llama.cpp/build/bin PYTHONPATH=$PWD
# run 1: an 8192-row micro-batch in the gate's tuning child left no room for W4R's second weight copy
export IRONMULE_GGML_PACK=1 IRONMULE_CUDA_GRAPHS_ROWS=32
export IRONMULE_COMPARE_LOCAL_KEY=ironmule-local-bench RP_DEADLINE=$(( $(date +%s) + 9000 ))
(while true; do nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader >> /work/out/gpu.csv; sleep 5; done) &
if [ -n "${ARMS:-}" ]; then  # IP1 preflight with visible stderr: the W4R library, a decode/prefill smoke, the tuning child
  G=/models/Qwen3-32B-Q4_K_M.gguf
  python -m ironmule.w4_kernels --gguf $G --out /work/w4 > /work/out/w4_tune.log 2>&1; echo "w4 tune rc=$?"
  eval "$(grep '^export IRONMULE_KG_LIB' /work/out/w4_tune.log)"
  IRONMULE_KG_LIB= python lab/l40s_theory/decode_step.py $G stock /work/out/pre.jsonl > /work/out/pre_stock.log 2>&1; echo "pre stock rc=$?"
  IRONMULE_W4_INPLACE=1 IRONMULE_PS1=1 IRONMULE_PK6=0 IRONMULE_GGML_UBATCH=8192 IRONMULE_CUBLAS_MIN_ROWS=0 \
    python lab/l40s_theory/decode_step.py $G inplace /work/out/pre.jsonl > /work/out/pre_inplace.log 2>&1; echo "pre inplace rc=$?"
  IRONMULE_W4_INPLACE=1 IRONMULE_PS1=1 IRONMULE_PK6=0 IRONMULE_GGML_UBATCH=8192 IRONMULE_CUBLAS_MIN_ROWS=0 \
    IRONMULE_GGML_SEQS=32 IRONMULE_GGML_SEQ_CTX=1024 \
    python -c "import json,sys; from ironmule.ggml_engine import autotune; print(json.dumps(autotune(sys.argv[1])))" $G \
    > /work/out/pre_autotune.log 2>&1; echo "pre autotune rc=$?"
  unset IRONMULE_KG_LIB IRONMULE_W4_TABLE
fi
python lab/l40s_theory/stack_trial.py --models /models --state /work/state --out /work/out/http ${ARMS:+--arms $ARMS}; echo "trial rc=$?"
date -u; echo ALL-DONE
