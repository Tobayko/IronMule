#!/usr/bin/env bash
# Q4 session 4, part 5 (same pod, after lab/q4/s4d.sh; llama.cpp with Q4U1, Q4F1, Q4F2 and kpool_pad 512 in place):
# IronMule over HTTP with GS1, MTP drafts on every step while at most 2 requests run and no MTP layer above
# (IRONMULE_GGML_MTP_ALWAYS=1, IRONMULE_GGML_MTP_ALWAYS_UPTO=2), packed prefill; 1/8/32 clients, 3 repeats, and the
# factual check at 8. vLLM on this host: http_vllm_mtp.jsonl (part 1, same session).
#   bash lab/q4/s4e.sh > /work/s4e.log 2>&1
set -uo pipefail
W=/work/s4
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
export PATH=$PATH:/opt/im/bin
G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
MTP=/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf
source $W/ggml.env
ST=$W/st
bench() {  # url engine model label
  local url=$1 eng=$2 model=$3 label=$4; shift 4
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url $url --engine $eng --model $model --widths 1,8,32 --repeats 3 \
    --label $label "$@" > $W/http_$label.jsonl 2> $W/http_$label.err
  /opt/im/bin/python -c "import json,sys;[print(r.get('label'),r.get('warmup_s') or (r['repeat'],r['width'],r['tok_s'],r['ttft_p50_ms'],r.get('quality'))) for r in map(json.loads,open(sys.argv[1]))]" $W/http_$label.jsonl
  tail -2 $W/http_$label.err
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url $url --engine $eng --model $model --widths 8 --repeats 1 --quality \
    --label ${label}_q > $W/http_${label}_q.jsonl 2>> $W/http_$label.err
  grep -o '"quality": "[0-9/]*"' $W/http_${label}_q.jsonl
}
ready() {
  local end=$(( $(date +%s) + 1500 ))
  until curl -sf $1/v1/models > /dev/null; do
    kill -0 $2 2>/dev/null || return 1; [ $(date +%s) -lt $end ] || { kill $2; return 1; }; sleep 5
  done
}
im_arm() {
  local label=$1; shift
  (unset IRONMULE_COMPARE_LOCAL_KEY; env IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_SEQ_CTX=4096 "$@" \
     /opt/im/bin/python -m ironmule_cli serve --gguf $G --state-dir $ST --agent on --no-thinking \
     --api-key-env IRONMULE_COMPARE_LOCAL_KEY --host 127.0.0.1 --port 8002 > $W/serve_$label.log 2>&1) &
  local pid=$! t0=$(date +%s)
  if ready http://127.0.0.1:8002 $pid; then
    stamp "IronMule $label up after $(( $(date +%s) - t0 )) s: $*"
    grep -E '"ggml_gate"|"ggml_sequences"' $W/serve_$label.log | cut -c1-300
    bench http://127.0.0.1:8002 ironmule gguf/Qwen4-35B-A3B-Q4_K_M $label
  else
    stamp "IronMule $label did not start"; grep -vE "llama_model_loader|print_info|create_tensor" $W/serve_$label.log | tail -20
  fi
  pkill -f "[i]ronmule_cli serve"; sleep 10
}
im_arm ironmule_gs1 IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128 IRONMULE_GGML_PACK=1 \
  IRONMULE_GGML_UBATCH=8192 IRONMULE_GGML_MTP_ALWAYS=1 IRONMULE_GGML_MTP_ALWAYS_UPTO=2
(cd $W && tar czf /work/s4e.tgz http_ironmule_gs1*.jsonl serve_ironmule_gs1.log 2>/dev/null)
stamp "S4E-DONE"
