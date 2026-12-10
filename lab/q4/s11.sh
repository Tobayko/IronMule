#!/usr/bin/env bash
# Q4 session 11 (RTX PRO 6000): Q4F8, qwen4exp's hc_combine and the next hyper-connection mix's RMS norm as one kernel
# (GGML_CUDA_HC_POST_NORM=1), and where IronMule's HTTP path loses against its engine at 8 and 32 clients.
# Written while Q4F8 was opt-in; it is on by default since this session, so a rerun's "off" arms need
# GGML_CUDA_HC_POST_NORM=0. s11b (the same pod, after PK8) ran PHASES=HD with Q4F8=1.
# Reference: session 9 (US-NE-1, 600 W), IronMule 1.15 / 1.08 / 0.74x vLLM at 1 / 8 / 32 clients. Session 8's 32-request
# prompt pass spent 37.8 ms of 380 ms in rms_norm_f32, most of it the 80 hyper-connection norms re-reading hc_post's rows.
#   bash lab/q4/s11.sh > /work/s11.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#
#   B   downloads (GGUF; FP8 only with VLLM=1), the patched build (Q4U1, Q4F1 off, Q4F2-Q4F6, Q4F8 off unless set)
#   T   test-backend-ops -o DSV4_HC_POST on CUDA0 with and without Q4F8 (the fused chain against the CPU backend)
#   E   engine, 2 rounds alternating: plain at 8 and 32 requests, GS2 1:3 at 1 request, each without and with Q4F8;
#       equal digests mean equal tokens
#   P   nsys of 32 requests with Q4F8 (the prompt pass and the steady step by kernel)
#   H   HTTP: IronMule (Q4F5+Q4F6, GS2 1:3,2:0, GA1, Q4F8 where E found it no slower), 1/8/32 clients, 3 repeats,
#       factual check at 8; vLLM FP8 with MTP on this host only with VLLM=1 (a data center without vLLM numbers)
#   D   the same IronMule server traced (IRONMULE_GGML_TRACE), 8 and 32 clients, 2 repeats: per call build / launch /
#       readback and the host gaps between calls, against the engine's own trace at 32 requests
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
PHASES=${PHASES:-BTEPHD}
VLLM=${VLLM:-0}
W=${W:-/work/s11}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s11.tgz --exclude=st --exclude="*.gguf" --exclude="*.err" --exclude="serve_*.log" \
                  --exclude="*.nsys-rep" --exclude="*.sqlite" --exclude="trace_*.txt" * 2>/dev/null); }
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
  [ "$VLLM" = 1 ] && ( dl Qwen/Qwen4-35B-A3B-FP8 /models/fp8 > $W/dl_fp8.log 2>&1; echo "rc=$?" >> $W/dl_fp8.log ) &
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
  cmake --build $LLAMA_CPP_LIB_PATH/.. --target llama-gguf-split test-backend-ops -j $JOBS >> $W/build.log 2>&1
  echo "extra targets rc=$?"
  wait
  tail -n 1 $W/dl_gguf.log $W/dl_fp8.log 2>/dev/null
  if [ ! -f $G ]; then
    $LLAMA_CPP_LIB_PATH/llama-gguf-split --merge /models/gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf $G > $W/merge.log 2>&1
    tail -n 1 $W/merge.log; ls -la $G && rm -f /models/gguf/Qwen4-35B-A3B-Q4_K_M-0000*
  fi
fi
export PATH=$PATH:/opt/im/bin
source $W/ggml.env
if [[ $PHASES == *T* ]]; then
  stamp "T: test-backend-ops DSV4_HC_POST"
  for on in 0 1; do
    GGML_CUDA_HC_POST_NORM=$on timeout 900 $LLAMA_CPP_LIB_PATH/test-backend-ops -o DSV4_HC_POST -b CUDA0 > $W/tbo_hcpn$on.log 2>&1
    echo "Q4F8=$on: $(grep -c ' OK' $W/tbo_hcpn$on.log) OK $(grep -c FAIL $W/tbo_hcpn$on.log) FAIL" \
         "$(grep -c 'Q4F8 fuses' $W/tbo_hcpn$on.log) fused-log"
    grep FAIL $W/tbo_hcpn$on.log | head -5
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
    if 'width' in r: print(sys.argv[2], r['repeat'], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), 'steps', r.get('decode_steps'), 'prefill_s', r.get('prefill_s'), r['digest'])
" $W/eb_$label.jsonl $label
  grep -c "Q4F8 fuses" $W/eb_$label.err | sed "s/^/$label fused-log /"
  grep -E "Traceback|Error|error:" $W/eb_$label.err | head -3
}
Q4F8=0
if [[ $PHASES == *E* ]]; then
  stamp "E: Q4F8 off/on, engine"; pw
  for r in a b; do
    eb plain_$r 8,32 1 PK1_SPEC=0
    eb hcpn_$r 8,32 1 PK1_SPEC=0 GGML_CUDA_HC_POST_NORM=1
    eb ks1_$r 1 2 PK1_SPEC=1 $MTPENV IRONMULE_GGML_MTP_KS=1:3,2:0
    eb ks1hcpn_$r 1 2 PK1_SPEC=1 $MTPENV IRONMULE_GGML_MTP_KS=1:3,2:0 GGML_CUDA_HC_POST_NORM=1
  done
  Q4F8=$(/opt/im/bin/python -c "
import json, statistics, sys
def rows(arm, w):
    return [x for s in 'ab' for x in map(json.loads, open('$W/eb_%s_%s.jsonl' % (arm, s))) if x.get('width') == w]
out = {}
for off, on, w in (('plain', 'hcpn', 8), ('plain', 'hcpn', 32), ('ks1', 'ks1hcpn', 1)):
    a, b = rows(off, w), rows(on, w)
    ra, rb = statistics.median(x['tok_s'] for x in a), statistics.median(x['tok_s'] for x in b)
    same = sorted({x['digest'] for x in a}) == sorted({x['digest'] for x in b})
    out[w] = (ra, rb, same)
    print('# width', w, 'off', ra, 'on', rb, 'x%.3f' % (rb / ra), 'digests equal' if same else 'DIGESTS DIFFER', file=sys.stderr)
print(int(all(rb >= 0.99 * ra for ra, rb, _ in out.values())))
")
  echo "Q4F8 for H: $Q4F8"; pw; pack
fi
if [[ $PHASES == *P* ]] && command -v nsys > /dev/null; then
  stamp "P: nsys, 32 requests, Q4F8"
  (env $BASE PK1_SPEC=0 GGML_CUDA_HC_POST_NORM=1 PK1_LABEL=k32 timeout 900 nsys profile -t cuda -f true -o $W/k32h \
     $EB --widths 32 --repeats 1 --limit 24 > $W/k32h.jsonl 2> $W/k32h.err)
  nsys export -t sqlite -f true -o $W/k32h.sqlite $W/k32h.nsys-rep > /dev/null 2>&1
  /opt/im/bin/python lab/q4/step_kernels.py $W/k32h.sqlite 2>&1 | head -40 | tee $W/k32h.txt
  pack
fi
ready() {
  local end=$(( $(date +%s) + 1500 ))
  until curl -sf $1/v1/models > /dev/null; do
    kill -0 $2 2>/dev/null || return 1; [ $(date +%s) -lt $end ] || { kill $2; return 1; }; sleep 5
  done
}
bench() {  # url engine model label widths repeats
  local url=$1 eng=$2 model=$3 label=$4 widths=$5 reps=$6; shift 6
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url $url --engine $eng --model $model --widths $widths \
    --repeats $reps --label $label "$@" > $W/http_$label.jsonl 2> $W/http_$label.err
  /opt/im/bin/python -c "import json,sys;[print(r.get('label'),r.get('warmup_s') or (r['repeat'],r['width'],r['tok_s'],r['ttft_p50_ms'],r['first_to_end_ms'])) for r in map(json.loads,open(sys.argv[1]))]" $W/http_$label.jsonl
  tail -2 $W/http_$label.err
}
quality() {  # url engine model label
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url $1 --engine $2 --model $3 --widths 8 --repeats 1 --quality \
    --label ${4}_q > $W/http_${4}_q.jsonl 2>> $W/http_$4.err
  grep -o '"quality": "[0-9/]*"' $W/http_${4}_q.jsonl
}
serve() {  # log extra-env...
  local log=$1; shift
  /opt/im/bin/python -c "from pathlib import Path; from ironmule_product.state import ProductStore; ProductStore(Path('$W/st')).setup('server')"
  (unset IRONMULE_COMPARE_LOCAL_KEY; env IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_SEQ_CTX=4096 IRONMULE_GGML_PACK=1 \
     IRONMULE_GGML_UBATCH=8192 $MTPENV IRONMULE_GGML_MTP_KS=1:3,2:0 IRONMULE_GGML_GATHER_ADAPT=3 "$@" \
     /opt/im/bin/python -m ironmule_cli serve --gguf $G --state-dir $W/st --agent on --no-thinking \
     --api-key-env IRONMULE_COMPARE_LOCAL_KEY --host 127.0.0.1 --port 8002 > $W/$log 2>&1) &
  SPID=$!
}
HC="GGML_CUDA_HC_POST_NORM=$Q4F8"
if [[ $PHASES == *H* ]]; then
  stamp "H: IronMule ($HC) over HTTP"; pw
  serve serve_im.log $HC
  t0=$(date +%s)
  if ready http://127.0.0.1:8002 $SPID; then
    stamp "IronMule up after $(( $(date +%s) - t0 )) s"
    bench http://127.0.0.1:8002 ironmule gguf/Qwen4-35B-A3B-Q4_K_M ironmule_best 1,8,32 3
    quality http://127.0.0.1:8002 ironmule gguf/Qwen4-35B-A3B-Q4_K_M ironmule_best
  else
    stamp "IronMule did not start"; tail -20 $W/serve_im.log
  fi
  pkill -f "[i]ronmule_cli serve"; sleep 10; pack
  if [ "$VLLM" = 1 ]; then
    pw
    SPEC='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
    KV="--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8"
    VLLM_USE_RUST_FRONTEND=1 vllm serve /models/fp8 --served-model-name compare --trust-remote-code \
      --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 4096 --max-num-seqs 32 \
      --gpu-memory-utilization 0.90 --language-model-only --disable-flashinfer-autotune --host 127.0.0.1 --port 8001 \
      $KV --speculative-config "$SPEC" > $W/serve_vllm_mtp.log 2>&1 &
    VPID=$!
    if ready http://127.0.0.1:8001 $VPID; then
      stamp "vLLM up"; pw
      bench http://127.0.0.1:8001 vllm compare vllm_mtp 1,8,32 3
      quality http://127.0.0.1:8001 vllm compare vllm_mtp
    else
      stamp "vLLM did not start"; grep -iE "error" $W/serve_vllm_mtp.log | tail -3
    fi
    kill $VPID 2>/dev/null; wait $VPID 2>/dev/null
    pw; pack
  fi
fi
if [[ $PHASES == *D* ]]; then
  stamp "D: traced server and engine at 8 and 32"
  rm -f $W/trace_http.txt $W/trace_eb.txt
  (env $BASE PK1_SPEC=0 $HC IRONMULE_GGML_TRACE=$W/trace_eb.txt PK1_LABEL=eb_trace timeout 900 $EB --widths 8,32 \
     --repeats 1 > $W/eb_trace.jsonl 2> $W/eb_trace.err)
  serve serve_trace.log $HC IRONMULE_GGML_TRACE=$W/trace_http.txt
  t0=$(date +%s)
  if ready http://127.0.0.1:8002 $SPID; then
    stamp "traced server up after $(( $(date +%s) - t0 )) s"
    bench http://127.0.0.1:8002 ironmule gguf/Qwen4-35B-A3B-Q4_K_M trace 8,32 2 --timeline $W/timeline_http.jsonl
  else
    stamp "traced server did not start"; tail -20 $W/serve_trace.log
  fi
  pkill -f "[i]ronmule_cli serve"; sleep 5
  for t in http eb; do
    /opt/im/bin/python - $W/trace_$t.txt > $W/calls_$t.txt <<'PY'
import collections, statistics, sys
rows = []
for line in open(sys.argv[1]):
    if line.startswith("#") or "seqs=" not in line:
        continue
    f = line.split()
    marks = dict(x.split("=", 1) for x in f[8:] if x[:2] in ("b=", "l=", "r="))
    rows.append((float(f[0]), float(f[1]), int(f[2]), int(f[3]), int(f[5]), {k: float(v) for k, v in marks.items()}))
# decode calls of 8 or 32 sequences with no prompt rows, and the host time before each (since the previous call ended)
by = collections.defaultdict(list)
for prev, cur in zip(rows, rows[1:]):
    if cur[4] == 0 and cur[3] in (8, 32) and prev[3] == cur[3]:
        by[cur[3]].append(((cur[0] - prev[0] - prev[1]) * 1e3, cur[1] * 1e3, cur[5].get("b", 0), cur[5].get("l", 0),
                           cur[5].get("r", 0)))
for seqs, xs in sorted(by.items()):
    med = lambda i: statistics.median(x[i] for x in xs)
    print(f"seqs {seqs}: {len(xs)} decode calls, host gap before {med(0):.3f} ms, call {med(1):.3f} ms "
          f"(build {med(2):.3f}, llama_decode {med(3):.3f}, readback {med(4):.3f})")
prompts = [r for r in rows if r[4] > 0]
for r in prompts[-6:]:
    print(f"prompt call rows {r[2]} seqs {r[3]} prompt rows {r[4]}: {r[1] * 1e3:.1f} ms {r[5]}")
PY
    echo "-- $t"; cat $W/calls_$t.txt
  done
  grep "^# job" $W/trace_http.txt | tail -n 80 > $W/jobs_http.txt
  grep "gather\|gathered" $W/trace_http.txt | tail -n 20 > $W/gather_http.txt
  pack
fi
pack
stamp "S11-DONE"
# a pod left running costs while nobody fetches it (session 9: two idle hours): 40 minutes to fetch the results, then
# the pod removes itself where RunPod's pod-scoped runpodctl is there
# (touch /work/keep to keep it; killing the wait instead removes the pod at once)
if command -v runpodctl > /dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
  for i in $(seq 1 240); do [ -f /work/keep ] && exit 0; sleep 10; done
  runpodctl remove pod "$RUNPOD_POD_ID"
fi
