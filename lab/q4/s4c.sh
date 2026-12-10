#!/usr/bin/env bash
# Q4 session 4, part 3 (same pod, after lab/q4/s4b.sh): decode steps at 32 requests lose their CUDA graph.
# k32.sqlite (part 1) shows the 2,890-kernel steps alternating between graph replays (about 17 ms of kernels, 3 ms
# host gap) and direct launches (19-22 ms, 8-13 ms gap) or captures. The k-pool input of the QSA layers pads its pool
# count to 64 (kpool_pad); at 32 requests about 8 pools complete a step, so the padded count, the graph's shape and the
# CUDA graph's node properties change every few steps.
#   G   GGML_CUDA_GRAPH_OPT=1 (llama.cpp's opt-in concurrent streams), engine 1/8/32, 2 repeats
#   P   kpool_pad to 512 instead of 64, rebuilt in place: engine 8/32, 2 repeats (digests against eb_q4f2), and one
#       nsys run at 32 for the graph launches per step
#   bash lab/q4/s4c.sh > /work/s4c.log 2>&1
set -uo pipefail
W=/work/s4
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
export PATH=$PATH:/opt/im/bin
JOBS=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ "${JOBS:-0}" -gt 0 ] || JOBS=$(nproc)
G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
source $W/ggml.env
T=$LLAMA_CPP_LIB_PATH/../..
EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
PLAIN="PK1_SPEC=0 IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192"
eb() {  # label widths repeats extra-env...
  local label=$1 widths=$2 reps=$3; shift 3
  (env $PLAIN "$@" PK1_LABEL=$label timeout 1500 $EB --widths $widths --repeats $reps \
     > $W/eb_$label.jsonl 2> $W/eb_$label.err)
  /opt/im/bin/python -c "
import json,sys
for r in map(json.loads,open(sys.argv[1])):
    if 'width' in r: print(sys.argv[2], r['repeat'], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), 'prefill_s', r.get('prefill_s'), r['digest'])
" $W/eb_$label.jsonl $label
  grep -E "Traceback|Error|error:" $W/eb_$label.err | head -3
}
stamp "G: concurrent graph streams"
eb graphopt 1,8,32 2 GGML_CUDA_GRAPH_OPT=1

stamp "P: kpool_pad 64 -> 512"
sed -i 's/return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));/return std::max<uint32_t>(512u, GGML_PAD(n_pool + 1, 512u));/' \
  $T/src/llama-memory-hybrid-idx.cpp
grep -n "uint32_t kpool_pad" -A 2 $T/src/llama-memory-hybrid-idx.cpp
cmake --build $T/build --target llama -j $JOBS > $W/rebuild_kp.log 2>&1; echo "rebuild rc=$?"
eb kp512 8,32 2
grep -h '"width"' $W/eb_q4f2.jsonl | /opt/im/bin/python -c "
import json,sys
print('eb_q4f2 digests', [(r['repeat'], r['width'], r['digest']) for r in map(json.loads, sys.stdin) if r['width'] > 1])"
(env $PLAIN PK1_LABEL=k32p timeout 900 nsys profile -t cuda -f true -o $W/k32p \
   $EB --widths 32 --repeats 1 --limit 24 > $W/k32p.jsonl 2> $W/k32p.err)
nsys export -t sqlite -f true -o $W/k32p.sqlite $W/k32p.nsys-rep > /dev/null 2>&1
/opt/im/bin/python lab/q4/graph_steps.py $W/k32p.sqlite 26 | tee $W/k32p_steps.txt
(cd $W && tar czf /work/s4c.tgz eb_graphopt.jsonl eb_kp512.jsonl k32p_steps.txt k32p.jsonl rebuild_kp.log 2>/dev/null)
stamp "S4C-DONE"
