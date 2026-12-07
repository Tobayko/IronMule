#!/usr/bin/env bash
# Q4 session 4, part 2 (same pod, after lab/q4/s4.sh): the patched llama.cpp rebuilt in place with Q4F1's reworked
# kernels and Q4F2 (the fused conv state for prompts), then
#   T   test-backend-ops: HC_MIX with the fusion on, SSM_CONV_STATE
#   E   engine A/B, plain steps, 1/8/32 requests, 2 repeats: the rebuilt tree with the hyper-connection fusion off and on
#   M   MTP drafts on the engine, 1 and 8 requests: stock llama.cpp, patched with PAD5, patched without PAD5
#   bash lab/q4/s4b.sh > /work/s4b.log 2>&1
set -uo pipefail
W=/work/s4
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
export PATH=$PATH:/opt/im/bin
JOBS=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ "${JOBS:-0}" -gt 0 ] || JOBS=$(nproc)
G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
MTP=/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf
source $W/ggml.env
T=$LLAMA_CPP_LIB_PATH/../..
OLD=$(cat $W/patched_at 2>/dev/null || echo 73cea68)

stamp "rebuild: Q4F1 from $OLD to $(git log --oneline -1 | cut -c1-60), then Q4F2"
for f in ggml/src/ggml-cuda/fusion.cu tests/test-backend-ops.cpp; do
  git show $OLD:native/ggml_patches/q4f1/$(basename $f).diff > /tmp/old_q4f1.diff
  patch -s -R $T/$f /tmp/old_q4f1.diff && patch -s $T/$f native/ggml_patches/q4f1/$(basename $f).diff || echo "PATCH FAILED $f"
done
cp native/ggml_patches/q4f1/hc-mix.cu native/ggml_patches/q4f1/hc-mix.cuh $T/ggml/src/ggml-cuda/
for f in ggml/src/ggml-cuda/fusion.cu ggml/src/ggml-cuda/ssm-conv.cu ggml/src/ggml-cuda/ssm-conv.cuh tests/test-backend-ops.cpp; do
  patch -s $T/$f native/ggml_patches/q4f2/$(basename $f).diff || echo "PATCH FAILED q4f2 $f"
done
touch $T/.ironmule-q4f2
git log -1 --format=%h > $W/patched_at
cmake --build $T/build --target llama llama-server test-backend-ops -j $JOBS > $W/rebuild.log 2>&1; echo "rebuild rc=$?"
tail -n 2 $W/rebuild.log

stamp "T: op tests"
GGML_CUDA_HC_MIX=1 timeout 900 $LLAMA_CPP_LIB_PATH/test-backend-ops -b CUDA0 -o HC_MIX > $W/tbo2_HC_MIX.log 2>&1
timeout 900 $LLAMA_CPP_LIB_PATH/test-backend-ops -b CUDA0 -o SSM_CONV_STATE > $W/tbo2_SSM_CONV_STATE.log 2>&1
for op in HC_MIX SSM_CONV_STATE; do
  echo "test-backend-ops $op: $(grep -c 'OK' $W/tbo2_$op.log) OK, $(grep -c 'FAIL' $W/tbo2_$op.log) FAIL"; grep 'ERR\|FAIL' $W/tbo2_$op.log | head -4
done

EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
PLAIN="PK1_SPEC=0 IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192"
SPEC="PK1_SPEC=1 IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192 IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128"
eb() {  # label envfile widths repeats mode extra-env...
  local label=$1 envf=$2 widths=$3 reps=$4 mode=$5; shift 5
  (source $envf; env $mode "$@" PK1_LABEL=$label timeout 1500 $EB --widths $widths --repeats $reps \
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
stamp "E: engine A/B on the rebuilt tree"
eb q4f2 $W/ggml.env 1,8,32 2 "$PLAIN"
eb q4f2_hc $W/ggml.env 1,8,32 2 "$PLAIN" GGML_CUDA_HC_MIX=1

stamp "M: MTP on the engine"
eb mtp_stock $W/ggml_stock.env 1,8 2 "$SPEC"
eb mtp_q4f2 $W/ggml.env 1,8 2 "$SPEC"
eb mtp_q4f2_nopad5 $W/ggml.env 1,8 2 "$SPEC" IRONMULE_GGML_PAD5=0
(cd $W && tar czf /work/s4.tgz --exclude='st' --exclude='*.gguf' --exclude='*.nsys-rep' --exclude='*.sqlite' * 2>/dev/null)
stamp "S4B-DONE"
