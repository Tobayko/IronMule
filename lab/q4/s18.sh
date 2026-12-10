#!/usr/bin/env bash
# Q4 session 18 (RTX PRO 6000): MTP at 8 and 32 requests with LP1 (IRONMULE_GGML_PAD_LAST=1: a request at its length
# limit keeps carrying guess rows, so drafting goes on to the wave's end at one row count). s17b without LP1: the
# tail (once the first request ends, drafting stopped and every call rebuilt the graph) cost 74-99 ms at 8 requests
# and 144-254 ms at 32. Expected: 2 drafts at 8 requests about 250 ms of decode against 310 plain (+14 % engine tok/s),
# 1 draft at 32 about break-even to +5 %.
#   bash lab/q4/s18.sh > /work/s18.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
# The build of s17.sh (PHASES=B), then s17b.sh twice: without LP1 (the control on this host) and with it.
# Rule, fixed before the data: an MTP band (8 or 32 requests) whose engine tok/s median over both rounds beats plain
# by 3 % or more with equal digests goes into s19's HTTP check; no default changes here.
set -uo pipefail
cd /work/IronMule
W=/work/s17 PHASES=B VLLM=0 bash lab/q4/s17.sh > /work/s18_build.log 2>&1
tail -3 /work/s18_build.log
W=/work/s17 bash lab/q4/s17b.sh
W=/work/s17 TAG=_lp1 EXTRA=IRONMULE_GGML_PAD_LAST=1 bash lab/q4/s17b.sh
echo "== S18-DONE"
