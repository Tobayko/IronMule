#!/usr/bin/env bash
# Q4 session 6 (RTX PRO 6000): where the server loses against the engine at 1 client with GS2 MTP drafts.
# Session 5 (same card, 450 W): GS2 with 3 drafts at 1 request ran 169-178 tok/s on the engine, 135.7 over HTTP
# (vLLM 145.7). The server took about 70 ms to the first token against 42 ms, and 5.3 ms a token against 4.6.
#   bash lab/q4/s6.sh > /work/s6.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#
#   B   downloads, the patched build (Q4U1 + Q4F1 off + Q4F2 + Q4F3)
#   E   engine at 1 request, 3 repeats: GS2 1:3,2:0 with the benchmark's 32 sequences of 1,024 tokens and with the
#       server's 64 of 4,096; plain with 64 of 4,096
#   I   HTTP, 1/8/32 clients, 3 repeats, factual check at 8, then 4 repeats at 1 client under py-spy (the worker,
#       raw stacks): GS2 1:3,2:0, and the same with DH2 (the tokens' delivery on an emitter thread)
#   V   vLLM with MTP (the recipe of sessions 2-5) on this host; the power limit is logged before each arm
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
PHASES=${PHASES:-BEIV}
W=${W:-/work/s6}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s6.tgz --exclude='st' --exclude='*.gguf' --exclude='*.err' * 2>/dev/null); }
trap pack EXIT
stamp "IronMule $(git log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,power.limit,driver_version --format=csv,noheader | tee $W/gpu.txt
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d .)
JOBS=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ "${JOBS:-0}" -gt 0 ] || JOBS=$(nproc)
echo "jobs $JOBS"; cat /proc/loadavg

G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
MTP=/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf
dl() {
  local repo=$1 dir=$2; shift 2
  python3 -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=sys.argv[3:] or None, max_workers=16))" "$repo" "$dir" "$@"
}
if [[ $PHASES == *B* ]]; then
  stamp "B: downloads, build"
  [[ $PHASES == *V* ]] && ( dl Qwen/Qwen4-35B-A3B-FP8 /models/fp8 > $W/dl_fp8.log 2>&1; echo "rc=$?" >> $W/dl_fp8.log ) &
  [ -f $G ] || ( dl ggml-org/Qwen4-35B-A3B-GGUF /models/gguf 'Qwen4-35B-A3B-Q4_K_M-*' 'mtp-Qwen4-35B-A3B-Q8_0.gguf' \
      > $W/dl_gguf.log 2>&1; echo "rc=$?" >> $W/dl_gguf.log ) &
  command -v git > /dev/null || (apt-get update -qq && apt-get install -y -qq git) > $W/apt.log 2>&1
  [ -f /usr/local/cuda/include/nvml.h ] || (apt-get update -qq &&
    apt-get install -y -qq cuda-nvml-dev-$(echo $CUDA_VERSION | cut -d. -f1-2 | tr . -)) >> $W/apt.log 2>&1
  python3 -m venv /opt/im && /opt/im/bin/pip install -q -e ".[cpu]" jinja2 diskcache cmake ninja > $W/pip.log 2>&1
  export PATH=$PATH:/opt/im/bin
  /opt/im/bin/python tools/build_ggml.py --cuda $CC --upstream $SHA --jobs $JOBS --env-file $W/ggml.env > $W/build.log 2>&1
  tail -3 $W/build.log
  source $W/ggml.env
  cmake --build $LLAMA_CPP_LIB_PATH/.. --target llama-gguf-split -j $JOBS >> $W/build.log 2>&1
  wait
  tail -n 1 $W/dl_gguf.log $W/dl_fp8.log 2>/dev/null
  if [ ! -f $G ]; then
    $LLAMA_CPP_LIB_PATH/llama-gguf-split --merge /models/gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf $G > $W/merge.log 2>&1
    tail -n 1 $W/merge.log; ls -la $G && rm -f /models/gguf/Qwen4-35B-A3B-Q4_K_M-0000*
  fi
fi
export PATH=$PATH:/opt/im/bin
source $W/ggml.env
EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
BASE="IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192"
MTPENV="IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128"
eb() {  # label widths repeats extra-env...
  local label=$1 widths=$2 reps=$3; shift 3
  (env $BASE "$@" PK1_LABEL=$label timeout 1500 $EB --widths $widths --repeats $reps > $W/eb_$label.jsonl 2> $W/eb_$label.err)
  /opt/im/bin/python -c "
import json,sys
for r in map(json.loads,open(sys.argv[1])):
    if 'width' in r: print(sys.argv[2], r['repeat'], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), 'rows', r.get('decode_rows'), 'prefill_s', r.get('prefill_s'), r['digest'])
    elif 'summary' in r and r['summary'].get('draft_model'):
        d = r['summary']['draft_model']; print(sys.argv[2], 'drafts', {k: d.get(k) for k in ('drafted', 'accepted', 'acceptance', 'draft_ms_per_step', 'skipped_calls')})
" $W/eb_$label.jsonl $label
  grep -E "Traceback|Error|error:" $W/eb_$label.err | head -3
}
bench() {  # url engine model label
  local url=$1 eng=$2 model=$3 label=$4; shift 4
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url $url --engine $eng --model $model --widths 1,8,32 --repeats 3 \
    --label $label "$@" > $W/http_$label.jsonl 2> $W/http_$label.err
  /opt/im/bin/python -c "import json,sys;[print(r.get('label'),r.get('warmup_s') or (r['repeat'],r['width'],r['tok_s'],r['ttft_p50_ms'],r.get('dispatch_to_first_ms'),r.get('first_to_end_ms'))) for r in map(json.loads,open(sys.argv[1]))]" $W/http_$label.jsonl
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
im_arm() {
  local label=$1; shift
  (unset IRONMULE_COMPARE_LOCAL_KEY; env IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_SEQ_CTX=4096 IRONMULE_GGML_PACK=1 \
     IRONMULE_GGML_UBATCH=8192 "$@" \
     /opt/im/bin/python -m ironmule_cli serve --gguf $G --state-dir $W/st --agent on --no-thinking \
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
KS1="PK1_SPEC=1 $MTPENV IRONMULE_GGML_MTP_KS=1:3,2:0"
pw() { echo "power $(nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader) $*"; }
if [[ $PHASES == *E* ]]; then
  stamp "E: engine at 1 request, the benchmark's sequences and context against the server's"
  pw
  eb ks1_32 1 3 $KS1
  EB="$EB --seqs 64 --seq-ctx 4096"
  eb ks1_64 1 3 $KS1
  eb plain_64 1 3 PK1_SPEC=0
  EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
  pack
fi
if [[ $PHASES == *I* ]]; then
  stamp "I: IronMule over HTTP at 1 client, with a py-spy profile of the worker"
  /opt/im/bin/pip install -q py-spy > $W/pyspy_install.log 2>&1
  /opt/im/bin/python -c "from pathlib import Path; from ironmule_product.state import ProductStore; ProductStore(Path('$W/st')).setup('server')"
  spy() {  # label: profile the worker for 25 s while 1-client waves run
    local wpid=$(pgrep -f 'ironmule_product/worker.py' | head -n 1)
    (timeout 60 /opt/im/bin/py-spy record --nonblocking -r 200 -d 25 -f raw -o $W/spy_$1.txt -p $wpid > $W/spy_$1.log 2>&1 &)
    timeout 600 /opt/im/bin/python lab/pk1/http_bench.py --url http://127.0.0.1:8002 --engine ironmule \
      --model gguf/Qwen4-35B-A3B-Q4_K_M --widths 1 --repeats 4 --label spy_$1 > $W/http_spy_$1.jsonl 2>> $W/http_spy_$1.err
    sleep 30; tail -n 2 $W/spy_$1.log
  }
  im_arm2() {  # label env...: the arm, then the profiled 1-client waves on the same server
    local label=$1; shift
    (unset IRONMULE_COMPARE_LOCAL_KEY; env IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_SEQ_CTX=4096 IRONMULE_GGML_PACK=1 \
       IRONMULE_GGML_UBATCH=8192 "$@" \
       /opt/im/bin/python -m ironmule_cli serve --gguf $G --state-dir $W/st --agent on --no-thinking \
       --api-key-env IRONMULE_COMPARE_LOCAL_KEY --host 127.0.0.1 --port 8002 > $W/serve_$label.log 2>&1) &
    local pid=$! t0=$(date +%s)
    if ready http://127.0.0.1:8002 $pid; then
      stamp "IronMule $label up after $(( $(date +%s) - t0 )) s: $*"; pw
      bench http://127.0.0.1:8002 ironmule gguf/Qwen4-35B-A3B-Q4_K_M $label
      spy $label
    else
      stamp "IronMule $label did not start"; tail -20 $W/serve_$label.log
    fi
    pkill -f "[i]ronmule_cli serve"; sleep 10
  }
  im_arm2 ironmule_ks1 $KS1
  im_arm2 ironmule_ks1_dh2 $KS1 IRONMULE_GGML_DH2=1
fi
if [[ $PHASES == *V* ]]; then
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
fi
pack
stamp "S6-DONE"
