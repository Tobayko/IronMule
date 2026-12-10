#!/usr/bin/env bash
# Q4 session 21 (RTX PRO 6000): MXFP4_MOE weights on Blackwell's FP4 tensor cores. llama.cpp 0c602eb runs MXFP4 and
# NVFP4 matmuls with mma ... kind::mxf4 block_scale on Blackwell, W4A4 by default (mmq.cu); IronMule's Q4_K_M runs
# int8 MMQ at about 30 % of the int8 peak (s13: mul_mat_q 144 + quantize_mmq 20 ms of a 369 ms 32-request pass).
# lab/q4/sim_budget.py (L7, L7b; estimate): 1.07x vLLM at 8 clients, 0.89x at 32.
#   bash lab/q4/s21.sh > /work/s21.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#   B   downloads (Q4_K_M, ggml-org's Q8_0), the patched build (+ llama-quantize); Q8_0 -> MXFP4_MOE (experts MXFP4,
#       the rest Q8_0) with --allow-requantize
#   E   engine, 2 alternating rounds, 8 and 32 requests: q4km against mxfp4 (tok/s, prompt pass, decode step)
#   H   HTTP (QS1 default server), 3 alternating rounds, 1/8/32 clients, facts at 8 for both
# Output-changing (other weights, W4A4). Rule, fixed before the data: MXFP4_MOE becomes the recommended Blackwell
# artifact for QS1 if facts are 18/18 and its HTTP tok/s medians are at least 1.03x q4km's at 8 and 32, 0.99x at 1.
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
PHASES=${PHASES:-BEH}
VLLM=${VLLM:-0}
W=${W:-/work/s21}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s21.tgz --exclude=st --exclude="*.gguf" --exclude="*.err" --exclude="serve_*.log" \
                  --exclude="*.nsys-rep" --exclude="*.sqlite" * 2>/dev/null); }
trap pack EXIT
pw() { echo "power $(nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader) $*"; }
stamp "IronMule $(git log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,power.limit,driver_version --format=csv,noheader | tee $W/gpu.txt
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d .)
JOBS=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ "${JOBS:-0}" -gt 0 ] || JOBS=$(nproc)
[ "$JOBS" -gt 32 ] && JOBS=32
echo "jobs $JOBS vllm $VLLM"; cat /proc/loadavg
G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
MTP=/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf
FP4=/models/Qwen4-35B-A3B-MXFP4_MOE.gguf
dl() {
  local repo=$1 dir=$2; shift 2
  for try in $(seq 1 20); do
    python3 -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=sys.argv[3:] or None, max_workers=8))" "$repo" "$dir" "$@" && return 0
    echo "download try $try failed"; sleep 60
  done
  return 1
}
if [[ $PHASES == *B* ]]; then
  stamp "B: downloads, build"
  [ "$VLLM" = 1 ] && ( dl Qwen/Qwen4-35B-A3B-FP8 /models/fp8 > $W/dl_fp8.log 2>&1; echo "rc=$?" >> $W/dl_fp8.log ) &
  [ -f $FP4 ] || ( dl ggml-org/Qwen4-35B-A3B-GGUF /models/q8 'Qwen4-35B-A3B-Q8_0-*' > $W/dl_q8.log 2>&1; echo "rc=$?" >> $W/dl_q8.log ) &
  [ -f $G ] || ( dl ggml-org/Qwen4-35B-A3B-GGUF /models/gguf 'Qwen4-35B-A3B-Q4_K_M-*' 'mtp-Qwen4-35B-A3B-Q8_0.gguf' \
      > $W/dl_gguf.log 2>&1; echo "rc=$?" >> $W/dl_gguf.log ) &
  # apt one after the other: a parallel install loses the dpkg lock (s13's first run built without nvml.h)
  command -v git > /dev/null || (apt-get update -qq && apt-get install -y -qq git) > $W/apt.log 2>&1
  [ -f /usr/local/cuda/include/nvml.h ] || (apt-get update -qq &&
    apt-get install -y -qq cuda-nvml-dev-$(echo $CUDA_VERSION | cut -d. -f1-2 | tr . -)) >> $W/apt.log 2>&1
  ( command -v nsys > /dev/null || (apt-get install -y -qq nsight-systems-cli ||
      apt-get install -y -qq "$(apt-cache search --names-only '^cuda-nsight-systems-[0-9-]*$' | sort | tail -n 1 | cut -d' ' -f1)")
    > $W/nsys_install.log 2>&1; echo "nsys: $(command -v nsys || ls /opt/nvidia/nsight-systems*/bin/nsys 2>/dev/null)" >> $W/nsys_install.log )
  python3 -m venv /opt/im && /opt/im/bin/pip install -q -e ".[cpu]" jinja2 diskcache cmake ninja > $W/pip.log 2>&1
  export PATH=$PATH:/opt/im/bin
  /opt/im/bin/python tools/build_ggml.py --cuda $CC --upstream $SHA --jobs $JOBS --env-file $W/ggml.env > $W/build.log 2>&1
  tail -3 $W/build.log
  source $W/ggml.env
  cmake --build $LLAMA_CPP_LIB_PATH/.. --target llama-gguf-split llama-quantize test-backend-ops -j $JOBS >> $W/build.log 2>&1
  echo "extra targets rc=$?"
  wait
  tail -n 1 $W/dl_gguf.log $W/nsys_install.log 2>/dev/null
  if [ ! -f $G ]; then
    $LLAMA_CPP_LIB_PATH/llama-gguf-split --merge /models/gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf $G > $W/merge.log 2>&1
    tail -n 1 $W/merge.log; ls -la $G && rm -f /models/gguf/Qwen4-35B-A3B-Q4_K_M-0000*
  fi
  tail -n 1 $W/dl_q8.log
  if [ ! -f $FP4 ]; then
    stamp "Q8_0 -> MXFP4_MOE"
    $LLAMA_CPP_LIB_PATH/llama-quantize --allow-requantize /models/q8/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf $FP4 MXFP4_MOE \
      $JOBS > $W/quantize.log 2>&1
    echo "quantize rc=$?"; tail -n 3 $W/quantize.log; ls -la $FP4 $G && rm -rf /models/q8
  fi
fi
export PATH=$PATH:/opt/im/bin:$(dirname "$(ls /opt/nvidia/nsight-systems*/bin/nsys 2>/dev/null | head -n 1)" 2>/dev/null)
source $W/ggml.env
strip() { sed 's/\x1b\[[0-9;]*m//g'; }
if [[ $PHASES == *T* ]]; then
  stamp "T: test-backend-ops"
  for op in MUL_MAT_ID GET_ROWS; do
    timeout 1500 $LLAMA_CPP_LIB_PATH/test-backend-ops -o $op -b CUDA0 2>&1 | strip > $W/tbo_$op.log
    echo "$op: $(grep -c ': OK' $W/tbo_$op.log) OK, $(grep -c 'FAIL' $W/tbo_$op.log) FAIL; $(grep -E 'tests passed' $W/tbo_$op.log)"
  done
  pack
fi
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
" $W/eb_$label.jsonl $label
  grep -E "Traceback|Error|error:" $W/eb_$label.err | head -3
}
if [[ $PHASES == *E* ]]; then
  stamp "E: engine, q4km against mxfp4"; pw
  if [[ $PHASES == *T* ]] || true; then
    timeout 900 $LLAMA_CPP_LIB_PATH/test-backend-ops -o MUL_MAT -b CUDA0 -p "type_a=mxfp4" 2>&1 | strip > $W/tbo_mxfp4.log
    echo "MUL_MAT mxfp4: $(grep -c ': OK' $W/tbo_mxfp4.log) OK, $(grep -c 'FAIL' $W/tbo_mxfp4.log) FAIL"
  fi
  for r in a b; do
    eb q4km_$r 8,32 1 PK1_SPEC=0
    (env $BASE PK1_SPEC=0 PK1_LABEL=mxfp4_$r timeout 1500 /opt/im/bin/python lab/pk1/engine_bench.py --gguf $FP4 \
       --seq-ctx 1024 --widths 8,32 --repeats 1 > $W/eb_mxfp4_$r.jsonl 2> $W/eb_mxfp4_$r.err)
    /opt/im/bin/python -c "
import json,sys
for r in map(json.loads,open(sys.argv[1])):
    if 'width' in r: print(sys.argv[2], r['repeat'], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), 'prefill_s', r.get('prefill_s'), r['digest'])
" $W/eb_mxfp4_$r.jsonl mxfp4_$r
    grep -E "Traceback|Error|error:" $W/eb_mxfp4_$r.err | head -3
  done
  pw; pack
fi
ready() {
  local end=$(( $(date +%s) + 1500 ))
  until curl -sf $1/v1/models > /dev/null; do
    kill -0 $2 2>/dev/null || return 1; [ $(date +%s) -lt $end ] || { kill $2; return 1; }; sleep 5
  done
}
bench() {  # label widths repeats extra-args...
  local label=$1 widths=$2 reps=$3; shift 3
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url http://127.0.0.1:8002 --engine ironmule \
    --model gguf/Qwen4-35B-A3B-Q4_K_M --widths $widths --repeats $reps --label $label "$@" > $W/http_$label.jsonl 2> $W/http_$label.err
  /opt/im/bin/python -c "import json,sys;[print(r.get('label'),r.get('warmup_s') or (r['repeat'],r['width'],r['tok_s'],r['ttft_p50_ms'],r['first_to_end_ms'])) for r in map(json.loads,open(sys.argv[1]))]" $W/http_$label.jsonl
}
quality() {
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url http://127.0.0.1:8002 --engine ironmule \
    --model gguf/Qwen4-35B-A3B-Q4_K_M --widths 8 --repeats 1 --quality --label ${1}_q > $W/http_${1}_q.jsonl 2>> $W/http_$1.err
  grep -o '"quality": "[0-9/]*"' $W/http_${1}_q.jsonl
}
serve() {  # label gguf extra-env...
  local label=$1 gguf=$2; shift 2
  [ -d $W/st ] || /opt/im/bin/python -c "from pathlib import Path; from ironmule_product.state import ProductStore; ProductStore(Path('$W/st')).setup('server')"
  (unset IRONMULE_COMPARE_LOCAL_KEY IRONMULE_KG IRONMULE_W4 IRONMULE_GGML_PACK IRONMULE_GGML_UBATCH IRONMULE_GGML_MTP_KS \
         IRONMULE_GGML_MAX_ROWS IRONMULE_GGML_GATHER_ADAPT;
   env IRONMULE_GGML_SEQ_CTX=4096 IRONMULE_GGML_MTP=$MTP "$@" \
     /opt/im/bin/python -m ironmule_cli serve --gguf $gguf --state-dir $W/st --agent on --no-thinking \
     --api-key-env IRONMULE_COMPARE_LOCAL_KEY --host 127.0.0.1 --port 8002 > $W/serve_$label.log 2>&1) &
  SPID=$!
  local t0=$(date +%s)
  if ready http://127.0.0.1:8002 $SPID; then
    stamp "$label up after $(( $(date +%s) - t0 )) s"; grep -h '"serving_stack"' $W/serve_$label.log | head -1
    curl -s http://127.0.0.1:8002/health > $W/health_$label.json; echo "health $(wc -c < $W/health_$label.json) bytes"
    return 0
  fi
  stamp "$label did not start"; tail -20 $W/serve_$label.log; return 1
}
stop() { pkill -f "[i]ronmule_cli serve"; sleep 8; }
calls() {
  /opt/im/bin/python - $1 <<'PY'
import collections, statistics, sys
rows = []
for line in open(sys.argv[1]):
    if line.startswith("#") or "seqs=" not in line:
        continue
    f = line.split()
    marks = dict(x.split("=", 1) for x in f[8:] if x[:2] in ("b=", "l=", "r="))
    rows.append((float(f[0]), float(f[1]), int(f[2]), int(f[3]), int(f[5]), {k: float(v) for k, v in marks.items()}))
by = collections.defaultdict(list)
for prev, cur in zip(rows, rows[1:]):
    if cur[4] == 0 and cur[3] in (8, 32) and prev[3] == cur[3]:
        by[cur[3]].append(((cur[0] - prev[0] - prev[1]) * 1e3, cur[1] * 1e3, cur[5].get("l", 0), cur[5].get("r", 0)))
for seqs, xs in sorted(by.items()):
    med = lambda i: statistics.median(x[i] for x in xs)
    print(f"  seqs {seqs}: {len(xs)} calls, host gap {med(0):.3f} ms, call {med(1):.3f} (llama_decode {med(2):.3f}, readback {med(3):.3f})")
PY
}
if [[ $PHASES == *H* ]]; then
  stamp "H: q4km against mxfp4 over HTTP"; pw
  serve warm $G && stop  # the agent's start-up probes run here, for each model
  serve warm_fp4 $FP4 && stop
  for r in 1 2 3; do
    for arm in q4km mxfp4; do
      m=$G; [ $arm = mxfp4 ] && m=$FP4
      if serve u_${arm}_$r $m; then
        bench u_${arm}_$r 1,8,32 1 --seed $((7 + r))
        [ $r = 1 ] && quality u_${arm}_1
      fi
      stop
    done
  done
  /opt/im/bin/python - $W <<'PY' | tee $W/summary.txt
import glob, json, statistics, sys
W = sys.argv[1]
for arm in ("q4km", "mxfp4"):
    for w in (1, 8, 32):
        xs = [r for f in sorted(glob.glob(f"{W}/http_u_{arm}_[0-9].jsonl")) for r in map(json.loads, open(f)) if r.get("width") == w]
        if xs:
            print(arm, w, "tok/s", [r["tok_s"] for r in xs], "median", statistics.median(r["tok_s"] for r in xs),
                  "first p50", statistics.median(r["ttft_p50_ms"] for r in xs))
PY
  pw; pack
fi
pack
stamp "S21-DONE"
