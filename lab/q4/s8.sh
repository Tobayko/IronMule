#!/usr/bin/env bash
# Q4 session 8 (RTX PRO 6000): where the prompt call's host time goes, and MTP at 8 and 32 requests with Q4F4.
# Session 7: the first token comes 190 ms (8 clients) and 556 ms (32) after the burst against vLLM's 85 and 230; the
# engine's prompt call takes 150 ms for a 99 ms GPU pass (8) and 504 ms for 390 ms (32). Session 5's one-draft MTP
# lost at 8 and 32 while every output row paid a 45 us single-block argmax, which Q4F4 removed.
#   bash lab/q4/s8.sh > /work/s8.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#
#   B   downloads (GGUF only), the patched build (Q4U1, Q4F1 off, Q4F2, Q4F3, Q4F4), then lab/q4/q4p1_decode_prof.diff
#       (diagnostic timers, off unless LLAMA_DECODE_PROF / GGML_SCHED_PROF are set) and a rebuild
#   P   the engine's prompt calls at 8 and 32 requests with the timers; nsys of the same (lab/q4/pass_api.py)
#   M   engine, 2 repeats at 8 and 32: plain against GS2 "1:3,4:1" (one draft a request from 4 requests on)
#   H   HTTP server (GS2 1:3,2:0, as session 7) with the engine trace and the timers, 8 and 32 clients, 2 repeats
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
PHASES=${PHASES:-BPMH}
W=${W:-/work/s8}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s8.tgz --exclude=st --exclude="*.gguf" --exclude="*.err" --exclude="*.sqlite" --exclude="*.nsys-rep" --exclude=trace_http.txt --exclude=timeline_http.jsonl --exclude="serve_*.log" * 2>/dev/null); }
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
  (cd $LLAMA_CPP_LIB_PATH/../.. && git apply /work/IronMule/lab/q4/q4p1_decode_prof.diff && echo "q4p1 applied") 2>&1
  cmake --build $LLAMA_CPP_LIB_PATH/.. --target llama -j $JOBS > $W/rebuild_q4p1.log 2>&1; echo "rebuild rc=$?"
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
PROF="LLAMA_DECODE_PROF=256 GGML_SCHED_PROF=300"
if [[ $PHASES == *P* ]]; then
  stamp "P: prompt-call timers"; pw
  eb prof 8,32 1 PK1_SPEC=0 $PROF
  grep -E "^q4p1 (decode|input|split)" $W/eb_prof.err | grep -vE " n=(1|8|32) " | sort | uniq -c | sort -rn | head -40
  grep -E "^q4p1 decode n=(19|76)" $W/eb_prof.err | head -6
  command -v nsys > /dev/null || (apt-get install -y -qq cuda-nsight-systems-$(echo $CUDA_VERSION | cut -d. -f1-2 | tr . -)) \
    > $W/nsys_install.log 2>&1
  for w in 8 32; do
    (env $BASE PK1_SPEC=0 PK1_LABEL=g$w timeout 900 nsys profile -t cuda -f true -o $W/g$w \
       $EB --widths $w --repeats 1 --limit 24 > $W/g$w.jsonl 2> $W/g$w.err)
    nsys export -t sqlite -f true -o $W/g$w.sqlite $W/g$w.nsys-rep > /dev/null 2>&1
    /opt/im/bin/python lab/q4/pass_api.py $W/g$w.sqlite 2>&1 | tee $W/pass$w.txt
  done
  pack
fi
if [[ $PHASES == *M* ]]; then
  stamp "M: MTP with Q4F4"; pw
  eb plain 8,32 2 PK1_SPEC=0
  eb ks41 8,32 2 PK1_SPEC=0 $MTPENV IRONMULE_GGML_MTP_KS=1:3,4:1
  pw; pack
fi
if [[ $PHASES == *H* ]]; then
  stamp "H: traced HTTP server"; pw
  rm -f $W/trace_http.txt $W/timeline_http.jsonl
  (unset IRONMULE_COMPARE_LOCAL_KEY; env IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_SEQ_CTX=4096 IRONMULE_GGML_PACK=1 \
     IRONMULE_GGML_UBATCH=8192 $MTPENV IRONMULE_GGML_MTP_KS=1:3,2:0 IRONMULE_GGML_TRACE=$W/trace_http.txt $PROF \
     /opt/im/bin/python -m ironmule_cli serve --gguf $G --state-dir $W/st --agent on --no-thinking \
     --api-key-env IRONMULE_COMPARE_LOCAL_KEY --host 127.0.0.1 --port 8002 > $W/serve_trace.log 2>&1) &
  pid=$! t0=$(date +%s)
  if ready http://127.0.0.1:8002 $pid; then
    stamp "up after $(( $(date +%s) - t0 )) s"
    : > $W/serve_mark.txt; wc -l < $W/serve_trace.log > $W/serve_mark.txt
    timeout 900 /opt/im/bin/python lab/pk1/http_bench.py --url http://127.0.0.1:8002 --engine ironmule \
      --model gguf/Qwen4-35B-A3B-Q4_K_M --widths 8,32 --repeats 2 --label trace --timeline $W/timeline_http.jsonl \
      > $W/http_trace.jsonl 2> $W/http_trace.err
    /opt/im/bin/python -c "import json,sys;[print(r.get('repeat'),r.get('width'),r.get('tok_s'),r.get('ttft_p50_ms'),r.get('dispatch_to_first_ms'),r.get('first_to_end_ms')) for r in map(json.loads,open(sys.argv[1])) if 'width' in r]" $W/http_trace.jsonl
    tail -n +$(cat $W/serve_mark.txt) $W/serve_trace.log | grep -E "^q4p1 decode n=([0-9]{3,})" | head -12
  else
    stamp "did not start"; tail -20 $W/serve_trace.log
  fi
  pkill -f "[i]ronmule_cli serve"; sleep 5
  grep "^# job" $W/trace_http.txt | tail -n 80 > $W/jobs_http.txt
  tail -n 400 $W/trace_http.txt | grep -v "^#" | awk '$3 >= 64' > $W/trace_prompts.txt
  pack
fi
stamp "S8-DONE"
