#!/usr/bin/env bash
# Q4 session 12 (RTX PRO 6000): QS1, the measured stack as the default of `ironmule serve` (no tuning variables set by
# this script), and the CPU threads beside a GPU engine. The engine runs one CPU thread per usable core that busy-waits
# (poll 50) between a graph's operations; each step has a small CPU part (token and PLE embeddings), after which the
# threads spin while the server's own threads need the CPU. Session 11: a 32-client decode step took 0.6 ms more host
# time and 1.1 ms more until the readback over HTTP than in the engine alone.
#   bash lab/q4/s12.sh > /work/s12.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#
#   B   downloads (GGUF and MTP sidecar), the patched build (Q4U1, Q4F2-Q4F6, Q4F8)
#   E   engine, 2 rounds alternating, plain at 8 and 32 requests, GS2 1:3 at 1: default threads, IRONMULE_GGML_POLL=0,
#       IRONMULE_GGML_THREADS=4; equal digests mean equal tokens, prefill_s shows the prompt pass's CPU part
#   H   HTTP, traced (IRONMULE_GGML_TRACE, the same in every arm), 1/8/32 clients, 2 repeats, facts at 8:
#       qs1 (only the MTP sidecar and the context set, QS1 fills in the rest), qs1 + POLL=0, qs1 + THREADS=4
#   F   the arm the rule below picks, untraced, 3 repeats, facts at 8
#   V   with VLLM=1 (a data center without vLLM numbers): vLLM FP8 with MTP on this host, 3 repeats, facts at 8
# Rule, fixed before the data: an arm replaces qs1 only if its HTTP medians are at least 0.99x qs1's at 8 and 32 clients
# and 0.98x at 1, at least 1.02x at 8 or 32, facts 18/18, equal engine digests and an engine prefill at most 2 % slower.
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
PHASES=${PHASES:-BEHFV}
VLLM=${VLLM:-0}
W=${W:-/work/s12}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s12.tgz --exclude=st --exclude="*.gguf" --exclude="*.err" --exclude="serve_*.log" \
                  --exclude="trace_*.txt" * 2>/dev/null); }
trap pack EXIT
pw() { echo "power $(nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader) $*"; }
stamp "IronMule $(git log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,power.limit,driver_version --format=csv,noheader | tee $W/gpu.txt
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d .)
JOBS=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ "${JOBS:-0}" -gt 0 ] || JOBS=$(nproc)
[ "$JOBS" -gt 32 ] && JOBS=32
echo "jobs $JOBS"; cat /proc/loadavg; ls /dev/nvidiactl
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
  tail -n 1 $W/dl_gguf.log 2>/dev/null
  if [ ! -f $G ]; then
    $LLAMA_CPP_LIB_PATH/llama-gguf-split --merge /models/gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf $G > $W/merge.log 2>&1
    tail -n 1 $W/merge.log; ls -la $G && rm -f /models/gguf/Qwen4-35B-A3B-Q4_K_M-0000*
  fi
fi
export PATH=$PATH:/opt/im/bin
source $W/ggml.env
EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
BASE="IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192"
MTPENV="IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128 IRONMULE_GGML_MTP_KS=1:3,2:0"
eb() {  # label widths repeats extra-env...
  local label=$1 widths=$2 reps=$3; shift 3
  (env $BASE "$@" PK1_LABEL=$label timeout 1500 $EB --widths $widths --repeats $reps > $W/eb_$label.jsonl 2> $W/eb_$label.err)
  /opt/im/bin/python -c "
import json,sys
for r in map(json.loads,open(sys.argv[1])):
    if 'width' in r: print(sys.argv[2], r['repeat'], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), 'prefill_s', r.get('prefill_s'), r['digest'])
" $W/eb_$label.jsonl $label
  grep -E "Traceback|Error|error:" $W/eb_$label.err | head -3
}
ARMS="base poll0 t4"
armenv() { case $1 in base) echo "";; poll0) echo "IRONMULE_GGML_POLL=0";; t4) echo "IRONMULE_GGML_THREADS=4";; esac; }
if [[ $PHASES == *E* ]]; then
  stamp "E: engine, CPU threads"; pw
  for r in a b; do
    for a in $ARMS; do
      eb ${a}_$r 8,32 1 PK1_SPEC=0 $(armenv $a)
      eb ${a}ks1_$r 1 2 PK1_SPEC=1 $MTPENV $(armenv $a)
    done
  done
  /opt/im/bin/python - $W > $W/engine_summary.txt <<'PY'
import json, statistics, sys
W = sys.argv[1]
def rows(arm, w):
    out = []
    for s in "ab":
        name = f"{W}/eb_{arm}{'ks1' if w == 1 else ''}_{s}.jsonl"
        out += [x for x in map(json.loads, open(name)) if x.get("width") == w]
    return out
for w in (1, 8, 32):
    base = rows("base", w)
    for arm in ("base", "poll0", "t4"):
        r = rows(arm, w)
        print(w, arm, "tok/s", statistics.median(x["tok_s"] for x in r), "prefill_s",
              statistics.median(x["prefill_s"] for x in r), "digests equal",
              sorted({x["digest"] for x in r}) == sorted({x["digest"] for x in base}))
PY
  cat $W/engine_summary.txt; pw; pack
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
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url http://127.0.0.1:8002 --engine ironmule \
    --model gguf/Qwen4-35B-A3B-Q4_K_M --widths 8 --repeats 1 --quality --label ${label}_q > $W/http_${label}_q.jsonl 2>> $W/http_$label.err
  grep -o '"quality": "[0-9/]*"' $W/http_${label}_q.jsonl
}
serve() {  # label extra-env...
  local label=$1; shift
  [ -d $W/st ] || /opt/im/bin/python -c "from pathlib import Path; from ironmule_product.state import ProductStore; ProductStore(Path('$W/st')).setup('server')"
  # only the MTP sidecar and the context: QS1 must fill in PK1, UBATCH, GA1, GS2, MAX_ROWS, KG=0 and W4=0 itself
  (unset IRONMULE_COMPARE_LOCAL_KEY IRONMULE_KG IRONMULE_W4 IRONMULE_GGML_PACK IRONMULE_GGML_UBATCH IRONMULE_GGML_MTP_KS \
         IRONMULE_GGML_MAX_ROWS IRONMULE_GGML_GATHER_ADAPT;
   env IRONMULE_GGML_SEQ_CTX=4096 IRONMULE_GGML_MTP=$MTP "$@" \
     /opt/im/bin/python -m ironmule_cli serve --gguf $G --state-dir $W/st --agent on --no-thinking \
     --api-key-env IRONMULE_COMPARE_LOCAL_KEY --host 127.0.0.1 --port 8002 > $W/serve_$label.log 2>&1) &
  SPID=$!
  local t0=$(date +%s)
  if ready http://127.0.0.1:8002 $SPID; then
    stamp "$label up after $(( $(date +%s) - t0 )) s"; grep -h '"serving_stack"' $W/serve_$label.log | head -1
    return 0
  fi
  stamp "$label did not start"; tail -20 $W/serve_$label.log; return 1
}
stop() { pkill -f "[i]ronmule_cli serve"; sleep 8; }
calls() {  # trace file -> per-call medians of the 8- and 32-sequence decode calls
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
  for a in $ARMS; do
    stamp "H: $a over HTTP, traced"; pw
    rm -f $W/trace_$a.txt
    if serve $a $(armenv $a) IRONMULE_GGML_TRACE=$W/trace_$a.txt; then
      bench h_$a 1,8,32 2
    fi
    stop; calls $W/trace_$a.txt | tee $W/calls_$a.txt; pack
  done
  WIN=$(/opt/im/bin/python - $W <<'PY'
import json, statistics, sys
W = sys.argv[1]
def med(arm, w):
    xs = [r["tok_s"] for r in map(json.loads, open(f"{W}/http_h_{arm}.jsonl")) if r.get("width") == w]
    return statistics.median(xs) if xs else 0.0
def facts(arm):
    return any(r.get("quality") == "18/18" for r in map(json.loads, open(f"{W}/http_h_{arm}_q.jsonl")))
def engine_ok(arm):
    lines = [l.split() for l in open(f"{W}/engine_summary.txt")]
    get = {(int(l[0]), l[1]): (float(l[5]), l[-1] == "True") for l in lines}
    return all(get[(w, arm)][1] and get[(w, arm)][0] <= 1.02 * get[(w, "base")][0] for w in (8, 32))
best, gain = "base", 0.0
for arm in ("poll0", "t4"):
    try:
        r = {w: med(arm, w) / med("base", w) for w in (1, 8, 32)}
        ok = (r[8] >= 0.99 and r[32] >= 0.99 and r[1] >= 0.98 and max(r[8], r[32]) >= 1.02 and facts(arm)
              and engine_ok(arm))
        print("#", arm, {w: round(v, 3) for w, v in r.items()}, "adopt" if ok else "keep base", file=sys.stderr)
        if ok and max(r[8], r[32]) > gain:
            best, gain = arm, max(r[8], r[32])
    except (OSError, KeyError, ZeroDivisionError, ValueError) as exc:
        print("#", arm, "not comparable:", exc, file=sys.stderr)
print(best)
PY
)
  echo "winner $WIN" | tee $W/winner.txt
fi
if [[ $PHASES == *F* ]]; then
  WIN=$(cat $W/winner.txt 2>/dev/null | awk '{print $2}'); WIN=${WIN:-base}
  stamp "F: $WIN untraced, 3 repeats"; pw
  if serve final_$WIN $(armenv $WIN); then
    bench final_$WIN 1,8,32 3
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
stamp "S12-DONE"
if command -v runpodctl > /dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
  for i in $(seq 1 240); do [ -f /work/keep ] && exit 0; sleep 10; done
  runpodctl remove pod "$RUNPOD_POD_ID"
fi
