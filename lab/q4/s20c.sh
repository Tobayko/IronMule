#!/usr/bin/env bash
# Q4 session 20c (same pod, after s20b): Q4G2 on top of Q4G1 (lab/q4/q4g2_apply.py): a kept graph is allocated again
# instead of built again. s20b: Q4G1 alone removed the uncaptured steps in nsys but no time (+0.2 % / +0.1 %); the
# 4-5 ms host gap of the rebuild stayed. Arms: LLAMA_GRAPH_SLOTS=2 against 4 with LLAMA_GRAPH_KEEP=1.
# Rule, fixed before the data: as s20b's (equal digests, tok/s not lower at 8 or 32, at least 1 % more at one).
#
# Q4 session 20b (same pod, after s20): Q4G1, graph arenas per shape (lab/q4/q4g1_apply.py). s20's node-traced nsys:
# the first decode step of a wave and the step after the KV-256 crossing run uncaptured (span 16-18 ms against 9 at 8
# requests) after a 4-5 ms host gap, because the graph is rebuilt in the arena of the previous shape.
#   bash lab/q4/s20b.sh > /work/s20b.log 2>&1
# Engine, traced, 3 alternating rounds at 8 and 32 requests: LLAMA_GRAPH_SLOTS=2 (llama.cpp's two arenas) against 4.
# Rule, fixed before the data: Q4G1 goes into the patch sets if its digests equal the 2-arena digests and its tok/s
# median is not lower at 8 or 32 requests (a gain of at least 1 % at one of them).
set -uo pipefail
W=${W:-/work/s20}
cd /work/IronMule
source $W/ggml.env
export PATH=$PATH:/opt/im/bin
stamp() { echo "== $(date +%H:%M:%S) $*"; }
G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
SRC=$LLAMA_CPP_LIB_PATH/../../src
stamp "s20c: Q4G2"
# from the unpatched files each time, then Q4G1, Q4G2 and its source fix
[ -f $W/llama-context.cpp.orig ] || { cp $SRC/llama-context.cpp $W/llama-context.cpp.orig; cp $SRC/llama-context.h $W/llama-context.h.orig; }
cp $W/llama-context.cpp.orig $SRC/llama-context.cpp; cp $W/llama-context.h.orig $SRC/llama-context.h
for p in q4g1_apply q4g2_apply q4g2_srcs; do /opt/im/bin/python lab/q4/$p.py $SRC || exit 1; done
diff $W/llama-context.cpp.orig $SRC/llama-context.cpp > $W/llama-context.cpp.diff
diff $W/llama-context.h.orig $SRC/llama-context.h > $W/llama-context.h.diff
cmake --build $LLAMA_CPP_LIB_PATH/.. --target llama -j 13 > $W/build_q4g1.log 2>&1
echo "build rc=$? $(tail -n 1 $W/build_q4g1.log)"
ls -la $LLAMA_CPP_LIB_PATH/libllama.so*
EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
BASE="IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192 PK1_SPEC=0"
for r in a b c; do
  for s in 2 4; do
    rm -f $W/trace_k${s}_$r.txt
    (env $BASE LLAMA_GRAPH_SLOTS=$s LLAMA_GRAPH_KEEP=1 IRONMULE_GGML_TRACE=$W/trace_k${s}_$r.txt PK1_LABEL=k${s}_$r timeout 900 $EB \
       --widths 8,32 --repeats 2 > $W/eb_k${s}_$r.jsonl 2> $W/eb_k${s}_$r.err)
    /opt/im/bin/python -c "
import json,sys
for r in map(json.loads,open(sys.argv[1])):
    if 'width' in r: print(sys.argv[2], r['repeat'], r['width'], r['tok_s'], 'ttft', r['ttft_p50_ms'], 'step_ms', r.get('decode_ms'), r['digest'])
" $W/eb_k${s}_$r.jsonl k${s}_$r
    grep -E "Traceback|Error|error:" $W/eb_k${s}_$r.err | head -3
  done
done
/opt/im/bin/python - $W <<'PY' | tee $W/q4g2_summary.txt
import collections, glob, json, statistics, sys
W = sys.argv[1]
for w in (8, 32):
    for s in (2, 4):
        xs = [r for f in sorted(glob.glob(f"{W}/eb_k{s}_?.jsonl")) for r in map(json.loads, open(f)) if r.get("width") == w]
        if not xs:
            print(f"slots {s} width {w}: no results"); continue
        print(f"slots {s} width {w}: tok/s {[r['tok_s'] for r in xs]} median {statistics.median(r['tok_s'] for r in xs)} "
              f"step {statistics.median(r['decode_ms'] for r in xs) if xs else None} digests {sorted({r['digest'] for r in xs})}")
# decode calls of each wave from the traces: step index -> median call ms, to see the wave start and the crossing
for s in (2, 4):
    for w in (8, 32):
        waves = []
        for f in sorted(glob.glob(f"{W}/trace_k{s}_?.txt")):
            cur = []
            for line in open(f):
                if line.startswith("#") or "seqs=" not in line:
                    continue
                x = line.split()
                if int(x[5]) > 0:
                    if len(cur) > 10:
                        waves.append(cur)
                    cur = []
                elif int(x[3]) == w:
                    cur.append(float(x[1]) * 1e3)
            if len(cur) > 10:
                waves.append(cur)
        if waves:
            n = min(len(v) for v in waves)
            med = [round(statistics.median(v[i] for v in waves), 2) for i in range(n)]
            print(f"slots {s} width {w}: {len(waves)} waves, call ms by step {med}, sum {sum(med):.1f}")
PY
stamp "S20C-DONE"
