#!/usr/bin/env bash
# pod start command: vLLM 0.11.0 in a venv, then gemm_vs_marlin.py; results on port 8000
set -uo pipefail
mkdir -p /work/out; cd /work/out && (python3 -m http.server 8000 > /dev/null 2>&1 &)
exec > /work/out/run.log 2>&1
date -u; nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm --format=csv
python3 -m venv /opt/vllm && /opt/vllm/bin/pip install -q vllm==0.11.0 > /work/out/pip.log 2>&1; echo "pip rc=$?"
cd /work/IronMule && /opt/vllm/bin/python lab/l40s_theory/gemm_vs_marlin.py /work/out/gemm.jsonl > /work/out/gemm.log 2>&1; echo "bench rc=$?"
date -u; echo ALL-DONE
