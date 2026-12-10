#!/usr/bin/env bash
# Q4 session 4, part 4 (same pod, after lab/q4/s4c.sh, kpool_pad 512 built in place): MTP verify steps of 4 rows cost
# 10.2-10.8 ms against 6.0 ms for a 1-row step (s4b), as if they ran without llama.cpp's CUDA graph. DraftChoice mixes
# 1-row plain steps into the drafted ones, and every change of the target's row count rebuilds the graph.
#   M   MTP with drafts on every step (GS1, IRONMULE_GGML_MTP_ALWAYS=1) against DraftChoice, 1 and 8 requests,
#       2 repeats; plain at 1 request on this build
#   bash lab/q4/s4d.sh > /work/s4d.log 2>&1
set -uo pipefail
W=/work/s4
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
export PATH=$PATH:/opt/im/bin
G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
MTP=/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf
source $W/ggml.env
EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
PLAIN="PK1_SPEC=0 IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192"
SPEC="PK1_SPEC=1 IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192 IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128"
eb() {  # label widths repeats mode extra-env...
  local label=$1 widths=$2 reps=$3 mode=$4; shift 4
  (env $mode "$@" PK1_LABEL=$label timeout 1500 $EB --widths $widths --repeats $reps \
     > $W/eb_$label.jsonl 2> $W/eb_$label.err)
  /opt/im/bin/python -c "
import json,sys
for r in map(json.loads,open(sys.argv[1])):
    if 'width' in r: print(sys.argv[2], r['repeat'], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), 'rows', r.get('decode_rows'), 'prefill_s', r.get('prefill_s'), r['digest'])
    elif 'summary' in r and r['summary'].get('draft_model'):
        d = r['summary']['draft_model']; print(sys.argv[2], 'drafts', {k: d.get(k) for k in ('drafted', 'accepted', 'acceptance', 'draft_ms_per_step', 'skipped_calls', 'ms_per_token')})
" $W/eb_$label.jsonl $label
  grep -E "Traceback|Error|error:" $W/eb_$label.err | head -3
}
stamp "M: MTP drafts on every step against DraftChoice"
eb mtp_always 1,8 2 "$SPEC" IRONMULE_GGML_MTP_ALWAYS=1
eb mtp_choice 1,8 2 "$SPEC"
eb plain_kp 1 2 "$PLAIN"
(cd $W && tar czf /work/s4d.tgz eb_mtp_always.jsonl eb_mtp_choice.jsonl eb_plain_kp.jsonl 2>/dev/null)
stamp "S4D-DONE"
