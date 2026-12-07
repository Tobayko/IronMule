#!/usr/bin/env bash
# Q4 session 8, part 2 (same pod, after lab/q4/s8.sh, repository fetched to the commit with Q4F5): DSV4_HC_PRE/POST
# with four columns a thread (Q4F5). test-backend-ops for both ops, then the engine at 8 and 32 requests, 2 repeats
# (digests against s8's eb_plain), and nsys of the 32-request prompt pass by kernel (lab/q4/step_kernels.py).
#   bash lab/q4/s8b.sh > /work/s8b.log 2>&1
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
/opt/im/bin/python tools/build_ggml.py --cuda $CC --upstream $SHA --jobs $JOBS --env-file $W/ggml.env > $W/build_q4f5.log 2>&1
echo "build rc=$?"; tail -2 $W/build_q4f5.log
source $W/ggml.env
cmake --build $LLAMA_CPP_LIB_PATH/.. --target test-backend-ops -j $JOBS > $W/tbo_build.log 2>&1; echo "tbo build rc=$?"
for op in DSV4_HC_PRE DSV4_HC_POST; do
  $LLAMA_CPP_LIB_PATH/test-backend-ops -o $op -b CUDA0 > $W/tbo_$op.log 2>&1
  echo "$op: $(grep -c ' OK' $W/tbo_$op.log) OK $(grep -c FAIL $W/tbo_$op.log) FAIL"
done
EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
BASE="IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192 PK1_SPEC=0"
echo "power $(nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader)"
(env $BASE PK1_LABEL=q4f5 timeout 1500 $EB --widths 8,32 --repeats 2 > $W/eb_q4f5.jsonl 2> $W/eb_q4f5.err)
for f in $W/eb_plain.jsonl $W/eb_q4f5.jsonl; do
  /opt/im/bin/python -c "
import json,sys
for r in map(json.loads,open(sys.argv[1])):
    if 'width' in r: print(r['label'], r['repeat'], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), 'prefill_s', r.get('prefill_s'), r['digest'])
" $f
done
(env $BASE PK1_LABEL=k32 timeout 900 nsys profile -t cuda -f true -o $W/k32f5 $EB --widths 32 --repeats 1 --limit 24 \
   > $W/k32f5.jsonl 2> $W/k32f5.err)
nsys export -t sqlite -f true -o $W/k32f5.sqlite $W/k32f5.nsys-rep > /dev/null 2>&1
/opt/im/bin/python lab/q4/step_kernels.py $W/k32f5.sqlite 2>&1 | head -30 | tee $W/k32f5.txt
(cd $W && tar czf /work/s8b.tgz eb_q4f5.jsonl k32f5.txt tbo_DSV4*.log 2>/dev/null)
stamp "S8B-DONE"
