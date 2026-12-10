#!/usr/bin/env bash
# Q4 session 17b (same pod, after s17): where an MTP verify step's cost comes from at 8 and 32 requests.
# Session 10 measured a 56-row verify step at 24 ms against 17.75 ms for 32 plain rows, so MTP lost from 8 requests
# on; session 13's nsys of the MTP run found its most frequent target step at the plain step's GPU time (15.4 ms).
# If the GPU verifies 2x the rows at about the cost of one plain step, the loss is elsewhere (draft calls, the MTP
# layer's prompt catch-up, verify shapes without a CUDA graph) and can be removed.
#   bash lab/q4/s17b.sh > /work/s17b.log 2>&1      (after s17.sh, on its build)
#
# Engine, traced, 2 rounds alternating, 8 and 32 requests: drafts 0 / 1 / 2 / 3 from 2 requests on (GS2 bands
# 1:3,2:k), MTP sidecar loaded in every arm. Per arm: tok/s, steps, rows a step, digest; per target call from the
# trace: rows, llama_decode and readback time. No decision rule: a diagnosis.
set -uo pipefail
W=${W:-/work/s17}
cd /work/IronMule
source $W/ggml.env
export PATH=$PATH:/opt/im/bin
G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
MTP=/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf
stamp() { echo "== $(date +%H:%M:%S) $*"; }
EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
BASE="IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192 IRONMULE_GGML_GATHER_ADAPT=3"
MTPENV="IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128 ${EXTRA:-}"
T=${TAG:-}  # a suffix for this variant's files (s18: TAG=_lp1 EXTRA=IRONMULE_GGML_PAD_LAST=1)
stamp "s17b: MTP verify cost"
for r in a b; do
  for k in 0 1 2 3; do
    rm -f $W/trace_v${T}_${k}_$r.txt
    (env $BASE $MTPENV IRONMULE_GGML_MTP_KS=1:3,2:$k PK1_SPEC=1 IRONMULE_GGML_TRACE=$W/trace_v${T}_${k}_$r.txt \
       PK1_LABEL=v${T}${k}_$r timeout 1500 $EB --widths 8,32 --repeats 1 > $W/eb_v${T}${k}_$r.jsonl 2> $W/eb_v${T}${k}_$r.err)
    /opt/im/bin/python -c "
import json,sys
for r in map(json.loads,open(sys.argv[1])):
    if 'width' in r: print(sys.argv[2], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), 'rows', r.get('decode_rows'), 'steps', r.get('decode_steps'), 'prefill_s', r.get('prefill_s'), r['digest'], {k: v for k, v in r.items() if 'mtp' in k or 'draft' in k or 'accept' in k})
" $W/eb_v${T}${k}_$r.jsonl v${T}${k}_$r
    grep -E "Traceback|Error" $W/eb_v${T}${k}_$r.err | head -2
  done
done
/opt/im/bin/python - $W "$T" <<'PY' | tee $W/verify_calls$T.txt
import collections, statistics, sys
W, T = sys.argv[1], sys.argv[2]
for k in (0, 1, 2, 3):
    by = collections.defaultdict(list)
    for r in "ab":
        for line in open(f"{W}/trace_v{T}_{k}_{r}.txt"):
            if line.startswith("#") or "seqs=" not in line:
                continue
            f = line.split()
            marks = dict(x.split("=", 1) for x in f[8:] if x[:2] in ("l=", "r="))
            rows, seqs, prompt = int(f[2]), int(f[3]), int(f[5])
            if prompt == 0 and seqs in (8, 32):
                by[(seqs, rows)].append((float(f[1]) * 1e3, float(marks.get("l", 0)), float(marks.get("r", 0))))
    for (seqs, rows), xs in sorted(by.items()):
        if len(xs) >= 10:
            med = lambda i: statistics.median(x[i] for x in xs)
            print(f"k={k} seqs {seqs} rows {rows}: {len(xs)} calls, call {med(0):.2f} ms (llama_decode {med(1):.2f}, "
                  f"readback {med(2):.2f})")
PY
stamp "S17B-DONE"
