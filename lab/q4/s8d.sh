#!/usr/bin/env bash
# Q4 session 8, part 4 (same pod, after lab/q4/s8c.sh): the same-host HTTP comparison on this host (US-KS-2, no vLLM
# data here yet). IronMule with Q4F5 + Q4F6 built in, GS2 "1:3,2:0", GA1 (IRONMULE_GGML_GATHER_ADAPT=3) and, if s8c's
# engine A/B won, Q4F7 (first argument: 1 or 0); then vLLM FP8 with MTP as in sessions 5-7. 1/8/32 clients, 3 repeats,
# factual check at 8.
#   bash lab/q4/s8d.sh 1 > /work/s8d.log 2>&1
set -uo pipefail
TILE=${1:-0}
W=/work/s8
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
export PATH=$PATH:/opt/im/bin
G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
MTP=/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf
source $W/ggml.env
stamp "IronMule $(git log --oneline -1), Q4F7 tiling $TILE"
( python3 -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], local_dir=sys.argv[2], max_workers=16))" \
    Qwen/Qwen4-35B-A3B-FP8 /models/fp8 > $W/dl_fp8.log 2>&1; echo "rc=$?" >> $W/dl_fp8.log ) &
pack() { (cd $W && tar czf /work/s8d.tgz http_ironmule_s8d*.jsonl http_vllm_mtp*.jsonl 2>/dev/null); }
pw() { echo "power $(nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader) $*"; }
bench() {  # url engine model label
  local url=$1 eng=$2 model=$3 label=$4; shift 4
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url $url --engine $eng --model $model --widths 1,8,32 --repeats 3 \
    --label $label "$@" > $W/http_$label.jsonl 2> $W/http_$label.err
  /opt/im/bin/python -c "import json,sys;[print(r.get('label'),r.get('warmup_s') or (r['repeat'],r['width'],r['tok_s'],r['ttft_p50_ms'])) for r in map(json.loads,open(sys.argv[1]))]" $W/http_$label.jsonl
  tail -2 $W/http_$label.err
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url $url --engine $eng --model $model --widths 8 --repeats 1 --quality \
    --label ${label}_q > $W/http_${label}_q.jsonl 2>> $W/http_$label.err
  grep -o '"quality": "[0-9/]*"' $W/http_${label}_q.jsonl
  pack
}
ready() {
  local end=$(( $(date +%s) + 1500 ))
  until curl -sf $1/v1/models > /dev/null; do
    kill -0 $2 2>/dev/null || return 1; [ $(date +%s) -lt $end ] || { kill $2; return 1; }; sleep 5
  done
}
pw
(unset IRONMULE_COMPARE_LOCAL_KEY; env IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_SEQ_CTX=4096 IRONMULE_GGML_PACK=1 \
   IRONMULE_GGML_UBATCH=8192 IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128 \
   IRONMULE_GGML_MTP_KS=1:3,2:0 IRONMULE_GGML_GATHER_ADAPT=3 GGML_CUDA_MMQ_MOE_TILING=$TILE \
   /opt/im/bin/python -m ironmule_cli serve --gguf $G --state-dir $W/st --agent on --no-thinking \
   --api-key-env IRONMULE_COMPARE_LOCAL_KEY --host 127.0.0.1 --port 8002 > $W/serve_s8d.log 2>&1) &
pid=$! t0=$(date +%s)
if ready http://127.0.0.1:8002 $pid; then
  stamp "IronMule up after $(( $(date +%s) - t0 )) s"
  bench http://127.0.0.1:8002 ironmule gguf/Qwen4-35B-A3B-Q4_K_M ironmule_s8d
else
  stamp "IronMule did not start"; tail -20 $W/serve_s8d.log
fi
pkill -f "[i]ronmule_cli serve"; sleep 10
pw
stamp "V: vLLM with MTP on this host"
wait
tail -n 1 $W/dl_fp8.log
SPEC='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
KV="--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8"
VLLM_USE_RUST_FRONTEND=1 vllm serve /models/fp8 --served-model-name compare --trust-remote-code \
  --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 4096 --max-num-seqs 32 \
  --gpu-memory-utilization 0.90 --language-model-only --disable-flashinfer-autotune --host 127.0.0.1 --port 8001 \
  $KV --speculative-config "$SPEC" > $W/serve_vllm_mtp.log 2>&1 &
VPID=$!
if ready http://127.0.0.1:8001 $VPID; then
  stamp "vLLM up"; pw; bench http://127.0.0.1:8001 vllm compare vllm_mtp
else
  stamp "vLLM did not start"; grep -iE "error" $W/serve_vllm_mtp.log | tail -3
fi
kill $VPID 2>/dev/null; wait $VPID 2>/dev/null
pw; pack
stamp "S8D-DONE"
