#!/usr/bin/env bash
# Q4 session 13 (RTX PRO 6000): the levers lab/q4/sim_budget.py ranked, measured.
#   L1  Q4U2 (unsloth PR #264): the MoE ids counting sort; the model expects about -9 ms of a 32-request prompt pass
#   L3  why a decode step costs 1 ms more GPU time and 0.6 ms more host time in the server than in the engine
#   MTP at 32: where the time of a 56-row verify step goes (the lever that 32 clients need, sim_budget.py)
#   bash lab/q4/s13.sh > /work/s13.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#
#   B   downloads (GGUF, MTP sidecar; FP8 with VLLM=1), the patched build (Q4U1, Q4F2-Q4F8, Q4U2), test-backend-ops
#   T   test-backend-ops -o MUL_MAT_ID and -o GET_ROWS on CUDA0
#   E   engine, 3 rounds alternating, plain at 8 and 32 requests: GGML_CUDA_MM_IDS_SORT=0 (the old kernel) against
#       the default; equal digests mean equal tokens
#   P   nsys where it installs: the 32-request prompt pass (Q4U2) and the 56-row verify steps of LP1 at 32 requests
#   D   the server on a warm state directory: its /health (the agent's configuration), traced at 8 and 32 clients, then
#       the same with IRONMULE_GGML_AGENT=0; the engine traced with the server's width
#   H   HTTP, the default server (QS1, Q4U2, Q4F8, PK8), untraced, 1/8/32 clients, 3 repeats, facts at 8
#   V   with VLLM=1: vLLM FP8 with MTP on this host, 3 repeats, facts at 8
# Rule, fixed before the data: Q4U2 stays on (as built) if its engine medians over 3 rounds are at least 0.99x the old
# kernel's at 8 and 32 requests with equal digests and test-backend-ops passes; otherwise it is reverted.
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
PHASES=${PHASES:-BTEPDHV}
VLLM=${VLLM:-0}
W=${W:-/work/s13}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s13.tgz --exclude=st --exclude="*.gguf" --exclude="*.err" --exclude="serve_*.log" \
                  --exclude="trace_*.txt" --exclude="*.nsys-rep" --exclude="*.sqlite" * 2>/dev/null); }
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
  cmake --build $LLAMA_CPP_LIB_PATH/.. --target llama-gguf-split test-backend-ops -j $JOBS >> $W/build.log 2>&1
  echo "extra targets rc=$?"
  wait
  tail -n 1 $W/dl_gguf.log $W/nsys_install.log 2>/dev/null
  if [ ! -f $G ]; then
    $LLAMA_CPP_LIB_PATH/llama-gguf-split --merge /models/gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf $G > $W/merge.log 2>&1
    tail -n 1 $W/merge.log; ls -la $G && rm -f /models/gguf/Qwen4-35B-A3B-Q4_K_M-0000*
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
  stamp "E: Q4U2 against the old MoE ids kernel"; pw
  for r in a b c; do
    eb old_$r 8,32 1 PK1_SPEC=0 GGML_CUDA_MM_IDS_SORT=0
    eb new_$r 8,32 1 PK1_SPEC=0
  done
  /opt/im/bin/python - $W > $W/engine_q4u2.txt <<'PY'
import json, statistics, sys
W = sys.argv[1]
def rows(arm, w):
    return [x for s in "abc" for x in map(json.loads, open(f"{W}/eb_{arm}_{s}.jsonl")) if x.get("width") == w]
keep = True
for w in (8, 32):
    old, new = rows("old", w), rows("new", w)
    ro, rn = statistics.median(x["tok_s"] for x in old), statistics.median(x["tok_s"] for x in new)
    po, pn = statistics.median(x["prefill_s"] for x in old), statistics.median(x["prefill_s"] for x in new)
    same = sorted({x["digest"] for x in old}) == sorted({x["digest"] for x in new})
    keep = keep and same and rn >= 0.99 * ro
    print(f"width {w}: old {ro} new {rn} x{rn / ro:.3f}; prefill_s old {po} new {pn}; digests {'equal' if same else 'DIFFER'}")
print("Q4U2", "kept" if keep else "REVERT")
PY
  cat $W/engine_q4u2.txt; pw; pack
fi
if [[ $PHASES == *P* ]] && command -v nsys > /dev/null; then
  stamp "P: nsys"
  (env $BASE PK1_SPEC=0 PK1_LABEL=k32 timeout 900 nsys profile -t cuda -f true -o $W/k32 $EB --widths 32 --repeats 1 \
     --limit 24 > $W/k32.jsonl 2> $W/k32.err)
  nsys export -t sqlite -f true -o $W/k32.sqlite $W/k32.nsys-rep > /dev/null 2>&1
  /opt/im/bin/python lab/q4/step_kernels.py $W/k32.sqlite 2>&1 | head -60 | tee $W/k32.txt
  (env $BASE PK1_SPEC=1 $MTPENV IRONMULE_GGML_MTP_KS=1:3,4:1 IRONMULE_GGML_PAD_LAST=1 PK1_LABEL=v32 timeout 900 \
     nsys profile -t cuda -f true -o $W/v32 $EB --widths 32 --repeats 1 --limit 24 > $W/v32.jsonl 2> $W/v32.err)
  nsys export -t sqlite -f true -o $W/v32.sqlite $W/v32.nsys-rep > /dev/null 2>&1
  /opt/im/bin/python lab/q4/step_kernels.py $W/v32.sqlite 2>&1 | head -60 | tee $W/v32.txt
  pack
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
serve() {  # label extra-env...
  local label=$1; shift
  [ -d $W/st ] || /opt/im/bin/python -c "from pathlib import Path; from ironmule_product.state import ProductStore; ProductStore(Path('$W/st')).setup('server')"
  (unset IRONMULE_COMPARE_LOCAL_KEY IRONMULE_KG IRONMULE_W4 IRONMULE_GGML_PACK IRONMULE_GGML_UBATCH IRONMULE_GGML_MTP_KS \
         IRONMULE_GGML_MAX_ROWS IRONMULE_GGML_GATHER_ADAPT;
   env IRONMULE_GGML_SEQ_CTX=4096 IRONMULE_GGML_MTP=$MTP "$@" \
     /opt/im/bin/python -m ironmule_cli serve --gguf $G --state-dir $W/st --agent on --no-thinking \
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
if [[ $PHASES == *D* ]]; then
  stamp "D: server against engine"
  serve warm && stop  # the agent's start-up probes run here, not in a traced server
  for a in agent noagent; do
    rm -f $W/trace_$a.txt
    extra=""; [ $a = noagent ] && extra="IRONMULE_GGML_AGENT=0"
    if serve $a $extra IRONMULE_GGML_TRACE=$W/trace_$a.txt; then
      bench d_$a 8,32 3
    fi
    stop; calls $W/trace_$a.txt | tee $W/calls_$a.txt
  done
  /opt/im/bin/python - $W <<'PY' | tee $W/server_config.txt
import json, sys
h = json.load(open(f"{sys.argv[1]}/health_agent.json"))
def find(obj, keys, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            if any(s in k for s in keys):
                print(p, "=", json.dumps(v)[:300])
            find(v, keys, p)
find(h, ("seqs", "sequences", "settings", "incumbent", "current", "threads", "kernel_profile"))
PY
  SEQS=$(/opt/im/bin/python -c "
import json,sys
h=json.load(open('$W/health_agent.json'))
def walk(o):
    if isinstance(o,dict):
        for k,v in o.items():
            if k=='sequences' and isinstance(v,int): print(v); raise SystemExit
            walk(v)
walk(h)" 2>/dev/null | head -n 1)
  echo "server sequences: ${SEQS:-unknown}"
  rm -f $W/trace_eb.txt
  (env $BASE PK1_SPEC=0 IRONMULE_GGML_TRACE=$W/trace_eb.txt PK1_LABEL=eb_trace timeout 900 $EB --widths 8,32 --repeats 3 \
     --seqs ${SEQS:-32} > $W/eb_trace.jsonl 2> $W/eb_trace.err)
  echo "-- engine, seqs ${SEQS:-32}"; calls $W/trace_eb.txt | tee $W/calls_eb.txt
  pack
fi
if [[ $PHASES == *H* ]]; then
  stamp "H: default server, untraced"; pw
  if serve final; then
    bench final 1,8,32 3
    quality final
  fi
  stop; pw; pack
fi
if [[ $PHASES == *V* ]] && [ "$VLLM" = 1 ]; then
  stamp "V: vLLM on this host"; pw; tail -n 1 $W/dl_fp8.log
  SPEC='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
  KV="--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8"
  VLLM_USE_RUST_FRONTEND=1 vllm serve /models/fp8 --served-model-name compare --trust-remote-code \
    --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 4096 --max-num-seqs 32 \
    --gpu-memory-utilization 0.90 --language-model-only --disable-flashinfer-autotune --host 127.0.0.1 --port 8001 \
    $KV --speculative-config "$SPEC" > $W/serve_vllm_mtp.log 2>&1 &
  VPID=$!
  if ready http://127.0.0.1:8001 $VPID; then
    stamp "vLLM up"; pw
    timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url http://127.0.0.1:8001 --engine vllm --model compare \
      --widths 1,8,32 --repeats 3 --label vllm_mtp > $W/http_vllm_mtp.jsonl 2> $W/http_vllm_mtp.err
    /opt/im/bin/python -c "import json,sys;[print(r.get('label'),r.get('warmup_s') or (r['repeat'],r['width'],r['tok_s'],r['ttft_p50_ms'])) for r in map(json.loads,open(sys.argv[1]))]" $W/http_vllm_mtp.jsonl
    timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url http://127.0.0.1:8001 --engine vllm --model compare \
      --widths 8 --repeats 1 --quality --label vllm_mtp_q > $W/http_vllm_mtp_q.jsonl 2>> $W/http_vllm_mtp.err
    grep -o '"quality": "[0-9/]*"' $W/http_vllm_mtp_q.jsonl
  else
    stamp "vLLM did not start"; grep -iE "error" $W/serve_vllm_mtp.log | tail -3
  fi
  kill $VPID 2>/dev/null; wait $VPID 2>/dev/null; pw
fi
pack
stamp "S13-DONE"
