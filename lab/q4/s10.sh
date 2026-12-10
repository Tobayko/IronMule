#!/usr/bin/env bash
# Q4 session 9 (RTX PRO 6000): MF1, the MTP catch-up merged into the next draft call (IRONMULE_GGML_MTP_MERGE=1).
# Session 8 (US-KS-2, 600 W): IronMule 1.05 / 0.88 / 0.69x vLLM at 1 / 8 / 32 clients. At 1 request a drafted step ran
# the verify call, the catch-up call and three draft calls of about 1 ms each; MF1 drops the catch-up call.
#   bash lab/q4/s9.sh > /work/s9.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#
#   B   downloads (GGUF and FP8), the patched build (Q4U1, Q4F1 off, Q4F2-Q4F6)
#   E   engine at 1 request, 3 repeats each, alternating: GS2 1:3 without MF1, with MF1; 1:4 with MF1
#   H   HTTP, IronMule (Q4F5+Q4F6, GS2 band 1 as E's best, 2:0, GA1, MF1 if it won) and vLLM FP8 with MTP on this host,
#       1/8/32 clients, 3 repeats, factual check at 8
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
PHASES=${PHASES:-BEH}
W=${W:-/work/s10}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s10.tgz --exclude=st --exclude="*.gguf" --exclude="*.err" --exclude="serve_*.log" * 2>/dev/null); }
trap pack EXIT
pw() { echo "power $(nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader) $*"; }
stamp "IronMule $(git log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,power.limit,driver_version --format=csv,noheader | tee $W/gpu.txt
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d .)
JOBS=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ "${JOBS:-0}" -gt 0 ] || JOBS=$(nproc)
[ "$JOBS" -gt 32 ] && JOBS=32
echo "jobs $JOBS"; cat /proc/loadavg
G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
MTP=/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf
dl() {  # retried: a data center's shared IP can hit Hugging Face's rate limit (429), as EUR-IS-2 did
  local repo=$1 dir=$2; shift 2
  for try in $(seq 1 20); do
    python3 -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=sys.argv[3:] or None, max_workers=8))" "$repo" "$dir" "$@" && return 0
    echo "download try $try failed"; sleep 60
  done
  return 1
}
if [[ $PHASES == *B* ]]; then
  stamp "B: downloads, build"
  ( dl Qwen/Qwen4-35B-A3B-FP8 /models/fp8 > $W/dl_fp8.log 2>&1; echo "rc=$?" >> $W/dl_fp8.log ) &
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
    if 'width' in r: print(sys.argv[2], r['repeat'], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), 'steps', r.get('decode_steps'), 'rows', r.get('decode_rows'), 'prefill_s', r.get('prefill_s'), r['digest'])
    elif 'summary' in r and r['summary'].get('draft_model'):
        d = r['summary']['draft_model']; print(sys.argv[2], 'drafts', {k: d.get(k) for k in ('drafted', 'accepted', 'acceptance', 'calls', 'draft_ms_per_step')})
" $W/eb_$label.jsonl $label
  grep -E "Traceback|Error|error:" $W/eb_$label.err | head -3
}
ARM="IRONMULE_GGML_MTP_KS=1:3,2:0"
if [[ $PHASES == *E* ]]; then
  stamp "E: MTP at 8 and 32 requests"; pw
  M41="PK1_SPEC=1 $MTPENV IRONMULE_GGML_MTP_KS=1:3,4:1"
  for r in a b; do
    eb plain_$r 8,32 1 PK1_SPEC=0
    eb k41_$r 8,32 1 $M41
    eb lp1_$r 8,32 1 $M41 IRONMULE_GGML_PAD_LAST=1
    eb lp1mf_$r 8,32 1 $M41 IRONMULE_GGML_PAD_LAST=1 IRONMULE_GGML_MTP_MERGE=1
  done
  ARM=$(/opt/im/bin/python -c "
import json, statistics
def rate(arm, w):
    return statistics.median([x['tok_s'] for s in 'ab' for x in map(json.loads, open('$W/eb_%s_%s.jsonl' % (arm, s)))
                              if x.get('width') == w])
env = {'k41': '', 'lp1': 'IRONMULE_GGML_PAD_LAST=1', 'lp1mf': 'IRONMULE_GGML_PAD_LAST=1 IRONMULE_GGML_MTP_MERGE=1'}
best = {w: max(['plain', 'k41', 'lp1', 'lp1mf'], key=lambda a: rate(a, w)) for w in (8, 32)}
for w in (8, 32):
    print('# width', w, {a: rate(a, w) for a in ['plain', 'k41', 'lp1', 'lp1mf']}, 'best', best[w], file=__import__('sys').stderr)
ks = '1:3,2:0,4:%d,16:%d' % (int(best[8] != 'plain'), int(best[32] != 'plain'))
extra = sorted({env[a] for a in best.values() if a != 'plain' and env[a]}, key=len)
print('IRONMULE_GGML_MTP_KS=' + ks + (' ' + extra[-1] if extra else ''))
")
  echo "arm $ARM"; pw; pack
fi
ready() {
  local end=$(( $(date +%s) + 1500 ))
  until curl -sf $1/v1/models > /dev/null; do
    kill -0 $2 2>/dev/null || return 1; [ $(date +%s) -lt $end ] || { kill $2; return 1; }; sleep 5
  done
}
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
if [[ $PHASES == *H* ]]; then
  stamp "H: IronMule ($ARM) and vLLM over HTTP"; pw
  /opt/im/bin/python -c "from pathlib import Path; from ironmule_product.state import ProductStore; ProductStore(Path('$W/st')).setup('server')"
  (unset IRONMULE_COMPARE_LOCAL_KEY; env IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_SEQ_CTX=4096 IRONMULE_GGML_PACK=1 \
     IRONMULE_GGML_UBATCH=8192 $MTPENV $ARM IRONMULE_GGML_GATHER_ADAPT=3 \
     /opt/im/bin/python -m ironmule_cli serve --gguf $G --state-dir $W/st --agent on --no-thinking \
     --api-key-env IRONMULE_COMPARE_LOCAL_KEY --host 127.0.0.1 --port 8002 > $W/serve_im.log 2>&1) &
  pid=$! t0=$(date +%s)
  if ready http://127.0.0.1:8002 $pid; then
    stamp "IronMule up after $(( $(date +%s) - t0 )) s: $ARM"
    bench http://127.0.0.1:8002 ironmule gguf/Qwen4-35B-A3B-Q4_K_M ironmule_best
  else
    stamp "IronMule did not start"; tail -20 $W/serve_im.log
  fi
  pkill -f "[i]ronmule_cli serve"; sleep 10
  pw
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
  pw
fi
pack
stamp "S10-DONE"
# a pod left running costs while nobody fetches it (session 9: two idle hours): 40 minutes to fetch the results, then
# the pod removes itself where RunPod's pod-scoped runpodctl is there
# (touch /work/keep to keep it; killing the wait instead removes the pod at once)
if command -v runpodctl > /dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
  for i in $(seq 1 240); do [ -f /work/keep ] && exit 0; sleep 10; done
  runpodctl remove pod "$RUNPOD_POD_ID"
fi
