#!/usr/bin/env bash
# Q4 session 7 (RTX PRO 6000): profiles that point the kernel work. Session 6 (450 W): 8 clients 1.03x vLLM,
# 32 clients 0.64x; the engine's 8-request decode step takes 10.7 ms, its 32-request prompt passes 0.55 s.
#   bash lab/q4/s7.sh > /work/s7.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#
#   B   downloads (GGUF only), the patched build (Q4U1 + Q4F1 off + Q4F2 + Q4F3)
#   K   nsys (CUDA graph nodes traced): 8 requests, plain steps; 32 requests; per run the steady decode step by
#       kernel, the host gap before each step (lab/q4/graph_steps.py) and the longest prompt pass by kernel
#       (lab/q4/step_kernels.py); the engine's own step profile at 8 requests (DH1, IRONMULE_GGML_STEPPROF)
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
PHASES=${PHASES:-BK}
W=${W:-/work/s7}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s7.tgz --exclude=st --exclude="*.gguf" --exclude="*.err" --exclude="*.sqlite" --exclude="*.nsys-rep" * 2>/dev/null); }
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
pw() { echo "power $(nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader) $*"; }
if [[ $PHASES == *K* ]]; then
  stamp "K: profiles"; pw
  command -v nsys > /dev/null || (apt-get install -y -qq cuda-nsight-systems-$(echo $CUDA_VERSION | cut -d. -f1-2 | tr . -)) \
    > $W/nsys_install.log 2>&1
  for w in 8 32; do
    (env $BASE PK1_SPEC=0 PK1_LABEL=k$w timeout 900 nsys profile -t cuda --cuda-graph-trace=node -f true -o $W/k$w \
       $EB --widths $w --repeats 1 --limit 24 > $W/k$w.jsonl 2> $W/k$w.err)
    nsys export -t sqlite -f true -o $W/k$w.sqlite $W/k$w.nsys-rep > /dev/null 2>&1
    /opt/im/bin/python lab/q4/step_kernels.py $W/k$w.sqlite > $W/k$w.txt 2>&1; head -60 $W/k$w.txt
    grep -h '"width"' $W/k$w.jsonl | cut -c1-300
    (env $BASE PK1_SPEC=0 PK1_LABEL=g$w timeout 900 nsys profile -t cuda -f true -o $W/g$w \
       $EB --widths $w --repeats 1 --limit 24 > $W/g$w.jsonl 2> $W/g$w.err)
    nsys export -t sqlite -f true -o $W/g$w.sqlite $W/g$w.nsys-rep > /dev/null 2>&1
    /opt/im/bin/python lab/q4/graph_steps.py $W/g$w.sqlite 26 > $W/g$w.txt 2>&1; cat $W/g$w.txt
  done
  rm -f $W/trace8.txt
  (env $BASE PK1_SPEC=0 PK1_LABEL=dh1 IRONMULE_GGML_TRACE=$W/trace8.txt IRONMULE_GGML_STEPPROF=1 timeout 900 \
     $EB --widths 8 --repeats 2 > $W/dh1.jsonl 2> $W/dh1.err)
  grep stepprof $W/trace8.txt | tail -3
  grep -h '"width"' $W/dh1.jsonl | cut -c1-300
  pack
fi
stamp "S7-DONE"
