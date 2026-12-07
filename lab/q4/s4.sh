#!/usr/bin/env bash
# Q4 session 4 (2026-12-07): the Q4U1/Q4F1 patch sets (tools/build_ggml.py, UPSTREAM_PATCHES) on an RTX PRO 6000.
# Session 3 found decode steps launch-bound (2,423 kernels for a 1-row step) and prefill slowed by the
# hyper-connection chain; Q4U1 brings three open upstream pull requests, Q4F1 IronMule's fused hyper-connection mix.
#   bash lab/q4/s4.sh > /work/s4.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#
#   B   build llama.cpp 0c602eb twice (stock, and with Q4U1 + Q4F1), test-backend-ops on the card for the fused ops
#   E   engine A/B (lab/pk1/engine_bench.py, no HTTP, plain steps, 1/8/32 requests, 2 repeats): stock, patched with
#       the hyper-connection fusion off (GGML_CUDA_HC_MIX=0), patched; then patched with MTP drafts
#   K   nsys of a 1-request plain run on stock and on patched: kernels per decode step, and the fusion's misses
#   I   IronMule over HTTP on the patched build, packed prefill with and without MTP (as in session 3)
#   V   vLLM with MTP on this host (a new host: session 3's numbers came from another one)
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
PHASES=${PHASES:-BEKIV}
W=${W:-/work/s4}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s4.tgz --exclude='st' --exclude='*.gguf' --exclude='*.nsys-rep' --exclude='*.sqlite' * 2>/dev/null); }
trap pack EXIT
stamp "IronMule $(git log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,power.limit,driver_version --format=csv,noheader | tee $W/gpu.txt
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d .)
JOBS=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ "${JOBS:-0}" -gt 0 ] || JOBS=$(nproc)
echo "jobs $JOBS"; free -g | head -2

G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
MTP=/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf
dl() {
  local repo=$1 dir=$2; shift 2
  python3 -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=sys.argv[3:] or None, max_workers=16))" "$repo" "$dir" "$@"
}
if [[ $PHASES == *B* ]]; then
  stamp "B: downloads, builds, op tests"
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
  /opt/im/bin/python tools/build_ggml.py --cuda $CC --upstream $SHA --no-patches --jobs $JOBS --env-file $W/ggml_stock.env \
    > $W/build_stock.log 2>&1
  tail -2 $W/build_stock.log
  source $W/ggml.env
  cmake --build $LLAMA_CPP_LIB_PATH/.. --target test-backend-ops llama-gguf-split -j $JOBS >> $W/build.log 2>&1
  for op in HC_MIX SSM_CONV_STATE GDN_PROLOGUE TOP_K; do
    timeout 900 $LLAMA_CPP_LIB_PATH/test-backend-ops -b CUDA0 -o $op > $W/tbo_$op.log 2>&1
    echo "test-backend-ops $op: $(grep -cE '\bOK\b' $W/tbo_$op.log) OK, $(grep -c FAIL $W/tbo_$op.log) FAIL"
    grep FAIL $W/tbo_$op.log | head -5
  done
  wait
  tail -n 1 $W/dl_gguf.log $W/dl_fp8.log 2>/dev/null
  if [ ! -f $G ]; then
    $LLAMA_CPP_LIB_PATH/llama-gguf-split --merge /models/gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf $G > $W/merge.log 2>&1
    tail -n 1 $W/merge.log; ls -la $G && rm -f /models/gguf/Qwen4-35B-A3B-Q4_K_M-0000*
  fi
fi
export PATH=$PATH:/opt/im/bin
EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
PLAIN="PK1_SPEC=0 IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192"
eb() {  # label envfile widths repeats extra-env...
  local label=$1 envf=$2 widths=$3 reps=$4; shift 4
  (source $envf; env $PLAIN "$@" PK1_LABEL=$label timeout 1500 $EB --widths $widths --repeats $reps \
     > $W/eb_$label.jsonl 2> $W/eb_$label.err)
  /opt/im/bin/python -c "
import json,sys
for r in map(json.loads,open(sys.argv[1])):
    if 'width' in r: print(sys.argv[2], r['repeat'], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), 'rows', r.get('decode_rows'), 'prefill_s', r.get('prefill_s'), r['digest'])
" $W/eb_$label.jsonl $label
  grep -E "Traceback|Error|error:" $W/eb_$label.err | head -3
}
if [[ $PHASES == *E* ]]; then
  stamp "E: engine A/B"
  eb stock $W/ggml_stock.env 1,8,32 2
  eb nohc $W/ggml.env 1,8,32 2 GGML_CUDA_HC_MIX=0
  eb q4f1 $W/ggml.env 1,8,32 2
  eb q4f1_mtp $W/ggml.env 1,8,32 2 PK1_SPEC=1 IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128
  tail -n 1 $W/eb_q4f1_mtp.jsonl | grep -o '"draft_model": {.*' | cut -c1-700
  pack
fi
# the HTTP arms keep the hyper-connection fusion only where the engine A/B found it faster (summed tok/s, 1/8/32)
HCMIX=$(/opt/im/bin/python -c "
import json, statistics, sys
def rate(label):
    try:
        rows = [r for r in map(json.loads, open(f'$W/eb_{label}.jsonl')) if 'width' in r]
    except OSError:
        return None
    return sum(statistics.median(r['tok_s'] for r in rows if r['width'] == w) for w in {r['width'] for r in rows})
on, off = rate('q4f1'), rate('nohc')
print(1 if on is None or off is None or on > off else 0)
")
echo "hyper-connection fusion for HTTP: GGML_CUDA_HC_MIX=$HCMIX"
export GGML_CUDA_HC_MIX=$HCMIX
if [[ $PHASES == *K* ]]; then
  stamp "K: kernels per decode step"
  command -v nsys > /dev/null || (apt-get install -y -qq cuda-nsight-systems-$(echo $CUDA_VERSION | cut -d. -f1-2 | tr . -)) \
    > $W/nsys_install.log 2>&1
  for arm in stock q4f1; do
    envf=$W/ggml.env; [ $arm = stock ] && envf=$W/ggml_stock.env
    (source $envf; env $PLAIN GGML_CUDA_HC_MIX=1 GGML_CUDA_HC_MIX_DEBUG=1 PK1_LABEL=k_$arm timeout 900 nsys profile -t cuda --cuda-graph-trace=node \
       -f true -o $W/k_$arm $EB --widths 1 --repeats 1 --limit 16 > $W/k_$arm.jsonl 2> $W/k_$arm.err)
    nsys export -t sqlite -f true -o $W/k_$arm.sqlite $W/k_$arm.nsys-rep > /dev/null 2>&1
    /opt/im/bin/python lab/q4/step_kernels.py $W/k_$arm.sqlite | tee $W/k_$arm.txt | head -30
    grep -h "not fused" $W/k_$arm.err | sed 's/at node [0-9]*/at node N/' | sort | uniq -c | head -10
  done
  # 32 requests: the steps of the widest load
  (source $W/ggml.env; env $PLAIN PK1_LABEL=k32 timeout 900 nsys profile -t cuda --cuda-graph-trace=node -f true -o $W/k32 \
     $EB --widths 32 --repeats 1 --limit 12 > $W/k32.jsonl 2> $W/k32.err)
  nsys export -t sqlite -f true -o $W/k32.sqlite $W/k32.nsys-rep > /dev/null 2>&1
  /opt/im/bin/python lab/q4/step_kernels.py $W/k32.sqlite | tee $W/k32.txt | head -40
  pack
fi
if [[ $PHASES == *I* ]]; then
  stamp "I: IronMule over HTTP (patched)"
  source $W/ggml.env
  ST=$W/st
  /opt/im/bin/python -c "from pathlib import Path; from ironmule_product.state import ProductStore; ProductStore(Path('$ST')).setup('server')"
fi
bench() {  # url engine model label [extra]
  local url=$1 eng=$2 model=$3 label=$4; shift 4
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url $url --engine $eng --model $model --widths 1,8,32 --repeats 3 \
    --label $label "$@" > $W/http_$label.jsonl 2> $W/http_$label.err
  /opt/im/bin/python -c "import json,sys;[print(r.get('label'),r.get('warmup_s') or (r['repeat'],r['width'],r['tok_s'],r['ttft_p50_ms'],r.get('quality'))) for r in map(json.loads,open(sys.argv[1]))]" $W/http_$label.jsonl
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
if [[ $PHASES == *I* ]]; then
  im_arm ironmule_pack IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192
  im_arm ironmule_mtp_pack IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128 IRONMULE_GGML_PACK=1 \
    IRONMULE_GGML_UBATCH=8192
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
    stamp "vLLM up"; bench http://127.0.0.1:8001 vllm compare vllm_mtp
  else
    stamp "vLLM did not start"; grep -iE "error" $W/serve_vllm_mtp.log | tail -3
  fi
  kill $VPID 2>/dev/null; wait $VPID 2>/dev/null
fi
pack
stamp "S4-DONE"
