#!/usr/bin/env bash
# Q4 session 20 (RTX PRO 6000): what a decode step pays after the longest KV length crosses 256 cells. Session 13:
# +5-7 ms at the crossing (graph rebuild) and +0.5-1.3 ms on every later step, about 3-4 % of a wave; the step also
# grows before the crossing (16.5 -> 17.5 ms at 32 requests) while the padded KV length stays 256.
#   bash lab/q4/s20.sh > /work/s20.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#   B   downloads, the patched build (unchanged since s13)
#   P   nsys of the engine, plain decoding, 32 and 8 requests; lab/q4/kv_cross.py per wave: kernels early, just before
#       and after the crossing
# A diagnosis, no decision rule.
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
PHASES=${PHASES:-BP}
VLLM=${VLLM:-0}
W=${W:-/work/s20}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s20.tgz --exclude=st --exclude="*.gguf" --exclude="*.err" --exclude="serve_*.log" \
                  --exclude="*.nsys-rep" --exclude="*.sqlite" * 2>/dev/null); }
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
  # apt one after the other: a parallel install loses the dpkg lock (s13's first run built without nvml.h)
  command -v git > /dev/null || (apt-get update -qq && apt-get install -y -qq git) > $W/apt.log 2>&1
  [ -f /usr/local/cuda/include/nvml.h ] || (apt-get update -qq &&
    apt-get install -y -qq cuda-nvml-dev-$(echo $CUDA_VERSION | cut -d. -f1-2 | tr . -)) >> $W/apt.log 2>&1
  ( command -v nsys > /dev/null || (apt-get install -y -qq nsight-systems-cli ||
      apt-get install -y -qq "$(apt-cache search --names-only '^cuda-nsight-systems-[0-9-]*$' | sort | tail -n 1 | cut -d' ' -f1)")
    > $W/nsys_install.log 2>&1; echo "nsys: $(command -v nsys || ls /opt/nvidia/nsight-systems*/bin/nsys 2>/dev/null)" >> $W/nsys_install.log )
  python3 -m venv /opt/im && /opt/im/bin/pip install -q -e ".[cpu]" jinja2 diskcache cmake ninja > $W/pip.log 2>&1
  export PATH=$PATH:/opt/im/bin
  /opt/im/bin/python tools/build_ggml.py --cuda $CC --upstream $SHA --jobs $JOBS --env-file $W/ggml.env > $W/build.log 2>&1
  tail -3 $W/build.log
  source $W/ggml.env
  cmake --build $LLAMA_CPP_LIB_PATH/.. --target llama-gguf-split test-backend-ops -j $JOBS >> $W/build.log 2>&1
  echo "extra targets rc=$?"
  wait
  tail -n 1 $W/dl_gguf.log $W/nsys_install.log 2>/dev/null
  if [ ! -f $G ]; then
    $LLAMA_CPP_LIB_PATH/llama-gguf-split --merge /models/gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf $G > $W/merge.log 2>&1
    tail -n 1 $W/merge.log; ls -la $G && rm -f /models/gguf/Qwen4-35B-A3B-Q4_K_M-0000*
  fi
fi
export PATH=$PATH:/opt/im/bin:$(dirname "$(ls /opt/nvidia/nsight-systems*/bin/nsys 2>/dev/null | head -n 1)" 2>/dev/null)
source $W/ggml.env
strip() { sed 's/\x1b\[[0-9;]*m//g'; }
EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
BASE="IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192"
if [[ $PHASES == *P* ]] && command -v nsys > /dev/null; then
  stamp "P: nsys, plain decoding"; pw
  for w in 32 8; do
    (env $BASE PK1_SPEC=0 PK1_LABEL=k$w timeout 900 nsys profile -t cuda --cuda-graph-trace=node -f true -o $W/k$w $EB --widths $w --repeats 2 \
       > $W/k$w.jsonl 2> $W/k$w.err)
    grep -E "Traceback|Error" $W/k$w.err | head -3
    nsys export -t sqlite -f true -o $W/k$w.sqlite $W/k$w.nsys-rep > /dev/null 2>&1
    /opt/im/bin/python lab/q4/kv_cross.py $W/k$w.sqlite > $W/kv_cross_$w.txt 2>&1
    echo "-- $w requests"; cut -c1-400 $W/kv_cross_$w.txt
    /opt/im/bin/python lab/q4/graph_steps.py $W/k$w.sqlite 45 > $W/graph_steps_$w.txt 2>&1
  done
  pw; pack
fi
pack
stamp "S20-DONE"
