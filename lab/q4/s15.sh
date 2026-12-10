#!/usr/bin/env bash
# Q4 session 15 (RTX PRO 6000): can settings chosen per load make vLLM 10 % faster than vLLM as sessions 9-14 ran it?
# The question behind it: would IronMule's controller steering vLLM's CUDA path (as its NVIDIA backend) reach +10 %
# where IronMule's own GGUF path cannot (docs/LAB.md, sessions 13-14).
#   bash lab/q4/s15.sh > /work/s15.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#
# Every arm: vLLM FP8 (Qwen/Qwen4-35B-A3B-FP8) on this host, the reference flags of sessions 9-14, then the arm's change;
# HTTP 1/8/32 clients, 3 repeats, facts at 8. Arms:
#   ref      MTP, 3 drafts (sessions 9-14)
#   s0       no speculation
#   s1/s2/s4 MTP, 1 / 2 / 4 drafts
#   av3/av7  MTP, adaptive verification on, 3 / 7 drafts at most (if this vLLM build takes it for MTP)
#   b16k     ref with --max-num-batched-tokens 16384 (a 32-client burst of about 8,000 prompt tokens in one step)
# Rule, fixed before the data: per width, the best arm's median tok/s against ref's median. "Settings per load reach
# +10 %" only if, with one arm chosen per width, every width is at least 1.10x ref, with facts 18/18 for those arms and
# the first token p50 no worse than ref's by more than 10 %. Every number is reported either way.
set -uo pipefail
ARMS=${ARMS:-"ref s0 s1 s2 s4 av3 av7 b16k"}
W=${W:-/work/s15}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s15.tgz --exclude="serve_*.log" *.txt *.jsonl 2>/dev/null); }
trap pack EXIT
pw() { echo "power $(nvidia-smi --query-gpu=enforced.power.limit --format=csv,noheader) $*"; }
stamp "IronMule $(git log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,power.limit,driver_version --format=csv,noheader | tee $W/gpu.txt
vllm --version 2>/dev/null | tee $W/vllm_version.txt
cat /proc/loadavg
dl() {
  local repo=$1 dir=$2; shift 2
  for try in $(seq 1 20); do
    python3 -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=sys.argv[3:] or None, max_workers=8))" "$repo" "$dir" "$@" && return 0
    echo "download try $try failed"; sleep 60
  done
  return 1
}
stamp "B: download, client venv"
dl Qwen/Qwen4-35B-A3B-FP8 /models/fp8 > $W/dl_fp8.log 2>&1; echo "download rc=$?"
python3 -m venv /opt/im && /opt/im/bin/pip install -q -e ".[cpu]" > $W/pip.log 2>&1; echo "pip rc=$?"
ready() {
  local end=$(( $(date +%s) + 1500 ))
  until curl -sf $1/v1/models > /dev/null; do
    kill -0 $2 2>/dev/null || return 1; [ $(date +%s) -lt $end ] || { kill $2; return 1; }; sleep 5
  done
}
KV="--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8"
for arm in $ARMS; do
  extra=""
  case $arm in
    ref)  SPEC='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' ;;
    s0)   SPEC="" ;;
    s1)   SPEC='{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}' ;;
    s2)   SPEC='{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}' ;;
    s4)   SPEC='{"method":"mtp","num_speculative_tokens":4,"index_share_for_mtp_iteration":true}' ;;
    av3)  SPEC='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"enable_adaptive_verification":true}' ;;
    av7)  SPEC='{"method":"mtp","num_speculative_tokens":7,"index_share_for_mtp_iteration":true,"enable_adaptive_verification":true}' ;;
    b16k) SPEC='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'; extra="--max-num-batched-tokens 16384" ;;
  esac
  stamp "arm $arm"; pw
  VLLM_USE_RUST_FRONTEND=1 vllm serve /models/fp8 --served-model-name compare --trust-remote-code \
    --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 4096 --max-num-seqs 32 \
    --gpu-memory-utilization 0.90 --language-model-only --disable-flashinfer-autotune --host 127.0.0.1 --port 8001 \
    $KV ${SPEC:+--speculative-config "$SPEC"} $extra > $W/serve_$arm.log 2>&1 &
  VPID=$!
  t0=$(date +%s)
  if ready http://127.0.0.1:8001 $VPID; then
    stamp "$arm up after $(( $(date +%s) - t0 )) s"
    grep -iE "max_num_batched_tokens|adaptive" $W/serve_$arm.log | head -3 | cut -c1-220
    timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url http://127.0.0.1:8001 --engine vllm --model compare \
      --widths 1,8,32 --repeats 3 --label $arm > $W/http_$arm.jsonl 2> $W/http_$arm.err
    timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url http://127.0.0.1:8001 --engine vllm --model compare \
      --widths 8 --repeats 1 --quality --label ${arm}_q > $W/http_${arm}_q.jsonl 2>> $W/http_$arm.err
    grep -o '"quality": "[0-9/]*"' $W/http_${arm}_q.jsonl
  else
    stamp "$arm did not start"; grep -iE "error|unrecognized|not supported" $W/serve_$arm.log | tail -3 | cut -c1-300
  fi
  kill $VPID 2>/dev/null; wait $VPID 2>/dev/null; sleep 5
  pack
done
/opt/im/bin/python - $W $ARMS <<'PY' | tee $W/sweep.txt
import json, os, statistics, sys
W, arms = sys.argv[1], sys.argv[2:]
res = {}
for arm in arms:
    p = f"{W}/http_{arm}.jsonl"
    if not os.path.exists(p):
        continue
    rows = [r for r in map(json.loads, open(p)) if "width" in r]
    q = [json.loads(l).get("quality") for l in open(f"{W}/http_{arm}_q.jsonl")] if os.path.exists(f"{W}/http_{arm}_q.jsonl") else []
    q = next((x for x in q if x), None)
    res[arm] = {w: (statistics.median(r["tok_s"] for r in rows if r["width"] == w),
                    statistics.median(r["ttft_p50_ms"] for r in rows if r["width"] == w)) for w in (1, 8, 32)
                if any(r["width"] == w for r in rows)}
    print(arm, "facts", q, " ".join(f"{w}: {v[0]:.1f} tok/s, {v[1]:.0f} ms" for w, v in res[arm].items()))
if "ref" in res:
    for w in (1, 8, 32):
        best = max((a for a in res if w in res[a]), key=lambda a: res[a][w][0])
        print(f"width {w}: best {best} {res[best][w][0] / res['ref'][w][0]:.3f}x ref tok/s, first token "
              f"{res[best][w][1]:.0f} against ref {res['ref'][w][1]:.0f} ms")
PY
pack
stamp "S15-DONE"
