#!/usr/bin/env bash
# Q4 session 8, part 3 (same pod, after lab/q4/s8b.sh): MMQ tiling for MoE products (Q4F7, GGML_CUDA_MMQ_MOE_TILING=1)
# against stream-k. s8b's 32-request decode step: mul_mat_q 7.85 ms and 259 stream-k fixups 2.14 ms of 16.1 ms.
# Engine at 8 and 32 requests, 2 repeats each arm, alternating; nsys of the 32-request step with tiling.
#   bash lab/q4/s8c.sh > /work/s8c.log 2>&1
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
W=/work/s8
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
export PATH=$PATH:/opt/im/bin
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d .)
JOBS=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ "${JOBS:-0}" -gt 0 ] || JOBS=$(nproc)
G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
stamp "IronMule $(git log --oneline -1)"
/opt/im/bin/python tools/build_ggml.py --cuda $CC --upstream $SHA --jobs $JOBS --env-file $W/ggml.env > $W/build_q4f7.log 2>&1
echo "build rc=$?"
source $W/ggml.env
EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
BASE="IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192 PK1_SPEC=0"
echo "power $(nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader)"
for arm in sk0 tile0 sk1 tile1; do
  case $arm in sk*) T=0 ;; tile*) T=1 ;; esac
  (env $BASE GGML_CUDA_MMQ_MOE_TILING=$T PK1_LABEL=$arm timeout 1500 $EB --widths 1,8,32 --repeats 1 > $W/eb_$arm.jsonl 2> $W/eb_$arm.err)
  /opt/im/bin/python -c "
import json,sys
for r in map(json.loads,open(sys.argv[1])):
    if 'width' in r: print(r['label'], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), 'prefill_s', r.get('prefill_s'), r['digest'])
" $W/eb_$arm.jsonl
done
(env $BASE GGML_CUDA_MMQ_MOE_TILING=1 PK1_LABEL=k32t timeout 900 nsys profile -t cuda -f true -o $W/k32t $EB --widths 32 --repeats 1 --limit 24 \
   > $W/k32t.jsonl 2> $W/k32t.err)
nsys export -t sqlite -f true -o $W/k32t.sqlite $W/k32t.nsys-rep > /dev/null 2>&1
/opt/im/bin/python lab/q4/step_kernels.py $W/k32t.sqlite 2>&1 | tail -n 33 | head -12 | tee $W/k32t.txt
echo "power $(nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader)"
(cd $W && tar czf /work/s8c.tgz eb_sk*.jsonl eb_tile*.jsonl k32t.txt 2>/dev/null)
stamp "S8C-DONE"
