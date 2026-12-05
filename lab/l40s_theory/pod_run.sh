#!/usr/bin/env bash
# L40S theory check (2026-11-29), run as the pod's start command: build, then (1) gemm_rows.py and (2) the 48-chunk
# numeric gate for cuBLAS from 128 rows. Results and logs in /work/out, served read-only on port 8000 for collection.
set -uo pipefail
mkdir -p /work/out
cd /work/out && (python3 -m http.server 8000 > /dev/null 2>&1 &)
exec > /work/out/run.log 2>&1
date -u; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd /work/IronMule
VLLM=0 JOBS=16 bash lab/rp/setup.sh 89 > /work/out/setup.log 2>&1; echo "setup rc=$?"
cp /work/logs/*.log /work/out/ 2>/dev/null
T=$(ls -d ~/.cache/ironmule/ggml/ironmule/cuda/llama_cpp_python-0.3.16)
export IRONMULE_GGML_BINDINGS=$T LLAMA_CPP_LIB_PATH=$T/vendor/llama.cpp/build/bin IRONMULE_KG=0 IRONMULE_KG_LIB=
G=/models/Qwen3-32B-Q4_K_M.gguf
date -u; echo gemm
python lab/l40s_theory/gemm_rows.py $G /work/out/gemm.jsonl > /work/out/gemm.log 2>&1; echo "gemm rc=$?"
date -u; echo gate
IRONMULE_CUBLAS_MIN_ROWS=128 python -c "
import json; from pathlib import Path
from ironmule.ggml_engine import gate
r = gate('$G', '$G', cache=Path('/work/gatecache'))
print(json.dumps(r, default=str))" > /work/out/gate.json 2> /work/out/gate.log; echo "gate rc=$?"
date -u; echo ALL-DONE
