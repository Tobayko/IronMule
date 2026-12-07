#!/usr/bin/env bash
# Q4 session 4, part 6 (same pod, after lab/q4/s4e.sh): where the HTTP path loses against the engine. At 8 clients
# the engine runs 498-504 tok/s and the server 421-433; at 1 client the server's first token takes about 70 ms against
# 40-46 ms in the engine. One packed plain server with the engine's trace (native calls, gather marks) and DH1's step
# profile, 1 and 8 clients, 2 repeats, with the clients' token timelines.
#   bash lab/q4/s4f.sh > /work/s4f.log 2>&1
set -uo pipefail
W=/work/s4
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
export PATH=$PATH:/opt/im/bin
G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
source $W/ggml.env
ST=$W/st
ready() {
  local end=$(( $(date +%s) + 1500 ))
  until curl -sf $1/v1/models > /dev/null; do
    kill -0 $2 2>/dev/null || return 1; [ $(date +%s) -lt $end ] || { kill $2; return 1; }; sleep 5
  done
}
rm -f $W/trace_http.txt $W/timeline_http.jsonl
(unset IRONMULE_COMPARE_LOCAL_KEY; env IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_SEQ_CTX=4096 IRONMULE_GGML_PACK=1 \
   IRONMULE_GGML_UBATCH=8192 IRONMULE_GGML_TRACE=$W/trace_http.txt IRONMULE_GGML_STEPPROF=1 \
   /opt/im/bin/python -m ironmule_cli serve --gguf $G --state-dir $ST --agent on --no-thinking \
   --api-key-env IRONMULE_COMPARE_LOCAL_KEY --host 127.0.0.1 --port 8002 > $W/serve_trace.log 2>&1) &
pid=$! t0=$(date +%s)
if ready http://127.0.0.1:8002 $pid; then
  stamp "up after $(( $(date +%s) - t0 )) s"
  timeout 900 /opt/im/bin/python lab/pk1/http_bench.py --url http://127.0.0.1:8002 --engine ironmule \
    --model gguf/Qwen4-35B-A3B-Q4_K_M --widths 1,8 --repeats 2 --label trace --timeline $W/timeline_http.jsonl \
    > $W/http_trace.jsonl 2> $W/http_trace.err
  /opt/im/bin/python -c "import json,sys;[print(r.get('repeat'),r.get('width'),r.get('tok_s'),r.get('ttft_p50_ms'),r.get('dispatch_to_first_ms'),r.get('first_to_end_ms')) for r in map(json.loads,open(sys.argv[1])) if 'width' in r]" $W/http_trace.jsonl
else
  stamp "did not start"; tail -20 $W/serve_trace.log
fi
pkill -f "[i]ronmule_cli serve"; sleep 5
grep -c . $W/trace_http.txt; grep '^#' $W/trace_http.txt | cut -d' ' -f2- | sed 's/ [0-9.]*$//' | sort | uniq -c | sort -rn | head -20
(cd $W && tar czf /work/s4f.tgz trace_http.txt timeline_http.jsonl http_trace.jsonl 2>/dev/null)
stamp "S4F-DONE"
