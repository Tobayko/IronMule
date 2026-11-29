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
if [ -n "${ARMS:-}" ]; then  # IP1 preflight with visible stderr: the gate itself on the P settings, before any server
  G=/models/Qwen3-32B-Q4_K_M.gguf
  python -m ironmule.w4_kernels --gguf $G --out /work/w4 > /work/out/w4_tune.log 2>&1; echo "w4 tune rc=$?"
  eval "$(grep '^export IRONMULE_KG_LIB' /work/out/w4_tune.log)"
  IRONMULE_W4_INPLACE=1 IRONMULE_PS1=1 IRONMULE_PK6=0 IRONMULE_GGML_UBATCH=8192 IRONMULE_CUBLAS_MIN_ROWS=33 \
    IRONMULE_GGML_SEQS=32 IRONMULE_GGML_SEQ_CTX=1024 IRONMULE_GATE_STDERR_DIR=/work/out/pre-gate-stderr \
    python -c "import json,sys; from pathlib import Path; from ironmule.ggml_engine import gate; print(json.dumps(gate(sys.argv[1], sys.argv[1], cache=Path('/work/pregate')), default=str))" $G \
    > /work/out/pre_gate.json 2> /work/out/pre_gate.log; echo "pre gate rc=$?"
  unset IRONMULE_KG_LIB IRONMULE_W4_TABLE
fi
python lab/l40s_theory/stack_trial.py --models /models --state /work/state --out /work/out/http ${ARMS:+--arms $ARMS}; echo "trial rc=$?"
date -u; echo ALL-DONE
