#!/usr/bin/env bash
# L40S decode-step check (2026-11-29), the pod's start command: stock MMQ, the W4R library (tuned standalone) and the
# KG4 library (native Q4_K layout) on 32 / 16 / 8-row decode steps. Results in /work/out, served on port 8000.
set -uo pipefail
mkdir -p /work/out
cd /work/out && (python3 -m http.server 8000 > /dev/null 2>&1 &)
exec > /work/out/run.log 2>&1
date -u; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd /work/IronMule
VLLM=0 JOBS=16 bash lab/rp/setup.sh 89 > /work/out/setup.log 2>&1; echo "setup rc=$?"
T=$(ls -d ~/.cache/ironmule/ggml/ironmule/cuda/llama_cpp_python-0.3.16)
export IRONMULE_GGML_BINDINGS=$T LLAMA_CPP_LIB_PATH=$T/vendor/llama.cpp/build/bin IRONMULE_KG=0
G=/models/Qwen3-32B-Q4_K_M.gguf
date -u; echo stock
IRONMULE_KG_LIB= python lab/l40s_theory/decode_step.py $G stock /work/out/decode.jsonl > /work/out/stock.log 2>&1; echo "stock rc=$?"
date -u; echo w4-tune
python -m ironmule.w4_kernels --gguf $G --out /work/w4 > /work/out/w4_tune.log 2>&1; echo "w4 tune rc=$?"
eval "$(grep '^export IRONMULE_KG_LIB' /work/out/w4_tune.log)"
cp /work/w4/*/measurement.json /work/out/w4_measurement.json 2>/dev/null
date -u; echo w4
[ -n "${IRONMULE_KG_LIB:-}" ] && python lab/l40s_theory/decode_step.py $G w4 /work/out/decode.jsonl > /work/out/w4.log 2>&1; echo "w4 rc=$?"
unset IRONMULE_KG_LIB IRONMULE_W4_TABLE
date -u; echo kg-tune
python -c "
from pathlib import Path; from ironmule.kernel_gen import ensure
print('KGLIB', ensure('$G', Path('/work/kg')))" > /work/out/kg_tune.log 2>&1; echo "kg tune rc=$?"
cp /work/kg/*/*.json /work/out/ 2>/dev/null
KG=$(grep '^KGLIB' /work/out/kg_tune.log | awk '{print $2}')
date -u; echo kg
[ -f "$KG" ] && IRONMULE_KG_LIB=$KG python lab/l40s_theory/decode_step.py $G kg /work/out/decode.jsonl > /work/out/kg.log 2>&1; echo "kg rc=$?"
date -u; echo ALL-DONE
