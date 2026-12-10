#!/usr/bin/env bash
# Q4 session 8, part 2 (same pod, after lab/q4/s8.sh, repository fetched to the commit with Q4F5 and Q4F6):
# DSV4_HC_PRE/POST with four columns a thread (Q4F5) and no PLE row prefetch for prompt passes (Q4F6). test-backend-ops
# for both ops, then the engine at 8 and 32 requests, 2 repeats, with the prompt-call timers (digests against s8's
# eb_plain); nsys of the 32-request prompt pass by kernel (lab/q4/step_kernels.py); the one-draft MTP arm that s8 ran
# with speculation off by mistake (PK1_SPEC=0), now with PK1_SPEC=1; the traced HTTP server s8 could not start (no
# product state), 8 and 32 clients.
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
(env $BASE PK1_LABEL=q4f5 LLAMA_DECODE_PROF=1000 timeout 1500 $EB --widths 8,32 --repeats 2 > $W/eb_q4f5.jsonl 2> $W/eb_q4f5.err)
grep "^q4p1 decode n=\(1908\|7632\)" $W/eb_q4f5.err | tail -4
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
MTP=/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf
MTPENV="IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128"
BASE1="IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192 PK1_SPEC=1"
(env $BASE1 $MTPENV IRONMULE_GGML_MTP_KS=1:3,4:1 PK1_LABEL=ks41 timeout 1500 $EB --widths 8,32 --repeats 2 \
   > $W/eb_ks41b.jsonl 2> $W/eb_ks41b.err)
/opt/im/bin/python -c "
import json,sys
for r in map(json.loads,open(sys.argv[1])):
    if 'width' in r: print(r['label'], r['repeat'], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), 'rows', r.get('decode_rows'), 'prefill_s', r.get('prefill_s'))
    elif 'summary' in r and r['summary'].get('draft_model'):
        d = r['summary']['draft_model']; print('drafts', {k: d.get(k) for k in ('drafted', 'accepted', 'acceptance', 'draft_ms_per_step')})
" $W/eb_ks41b.jsonl
grep -E "Traceback|Error" $W/eb_ks41b.err | head -3
ready() {
  local end=$(( $(date +%s) + 1500 ))
  until curl -sf $1/v1/models > /dev/null; do
    kill -0 $2 2>/dev/null || return 1; [ $(date +%s) -lt $end ] || { kill $2; return 1; }; sleep 5
  done
}
/opt/im/bin/python -c "from pathlib import Path; from ironmule_product.state import ProductStore; ProductStore(Path('$W/st')).setup('server')"
rm -f $W/trace_http.txt $W/timeline_http.jsonl
(unset IRONMULE_COMPARE_LOCAL_KEY; env IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_SEQ_CTX=4096 IRONMULE_GGML_PACK=1 \
   IRONMULE_GGML_UBATCH=8192 $MTPENV IRONMULE_GGML_MTP_KS=1:3,2:0 IRONMULE_GGML_TRACE=$W/trace_http.txt \
   /opt/im/bin/python -m ironmule_cli serve --gguf $G --state-dir $W/st --agent on --no-thinking \
   --api-key-env IRONMULE_COMPARE_LOCAL_KEY --host 127.0.0.1 --port 8002 > $W/serve_trace.log 2>&1) &
pid=$! t0=$(date +%s)
if ready http://127.0.0.1:8002 $pid; then
  stamp "up after $(( $(date +%s) - t0 )) s"
  timeout 900 /opt/im/bin/python lab/pk1/http_bench.py --url http://127.0.0.1:8002 --engine ironmule \
    --model gguf/Qwen4-35B-A3B-Q4_K_M --widths 1,8,32 --repeats 2 --label trace --timeline $W/timeline_http.jsonl \
    > $W/http_trace.jsonl 2> $W/http_trace.err
  /opt/im/bin/python -c "import json,sys;[print(r.get('repeat'),r.get('width'),r.get('tok_s'),r.get('ttft_p50_ms'),r.get('dispatch_to_first_ms'),r.get('first_to_end_ms')) for r in map(json.loads,open(sys.argv[1])) if 'width' in r]" $W/http_trace.jsonl
else
  stamp "did not start"; tail -20 $W/serve_trace.log
fi
pkill -f "[i]ronmule_cli serve"; sleep 5
grep "^# job" $W/trace_http.txt | tail -n 100 > $W/jobs_http.txt
grep "gather\|gathered" $W/trace_http.txt | tail -n 40 > $W/gather_http.txt
/opt/im/bin/python - $W/timeline_http.jsonl > $W/timeline_sum.txt <<'PY'
import json, sys, collections
waves = collections.defaultdict(list)
for r in map(json.loads, open(sys.argv[1])):
    waves[(r["repeat"], r["width"])].append(r)
for key, rows in sorted(waves.items()):
    s0 = min(r["t_send"] for r in rows)
    sends = sorted(r["t_send"] - s0 for r in rows)
    print(key, "send spread ms %.1f" % (1e3 * sends[-1]), "ttft ms min/med/max", [round(x, 1) for x in
          sorted(r["ttft_ms"] for r in rows)[::max(1, len(rows) // 2)]], "t_send0", round(s0, 6))
PY
cat $W/timeline_sum.txt
(cd $W && tar czf /work/s8b.tgz eb_q4f5.jsonl eb_ks41b.jsonl k32f5.txt tbo_DSV4*.log http_trace.jsonl jobs_http.txt \
   gather_http.txt timeline_sum.txt 2>/dev/null)
stamp "S8B-DONE"
