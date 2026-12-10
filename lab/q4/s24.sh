#!/usr/bin/env bash
# Q4 session 24 (RTX PRO 6000): what an MTP verify step costs against a plain step at 32 requests, per kernel.
# A 32-row decode step is mostly expert weight reads (32 x 8 assignments touch nearly all 256 experts); a verify
# step with 2x the rows should read about the same weights, yet s17b measured 1.35-1.96x a plain step. If the excess
# is in kernels that scale with rows for no reason, MTP at 32 can pay (playbook lever 5).
#   bash lab/q4/s24.sh > /work/s24.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#   B   downloads (Q4_K_M + MTP sidecar), the patched build
#   P   nsys --cuda-graph-trace=node, engine, 32 requests: plain (MTP_KS 1:3,2:0) and 1 draft (1:3,2:1, LP1);
#       lab/q4/step_cost.py per kernel
# A diagnosis, no decision rule.
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
PHASES=${PHASES:-BP}
VLLM=${VLLM:-0}
W=${W:-/work/s24}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s24.tgz --exclude=st --exclude="*.gguf" --exclude="*.err" --exclude="serve_*.log" \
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
MTP=/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf
MTPENV="IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128"
if [[ $PHASES == *P* ]] && command -v nsys > /dev/null; then
  stamp "P: nsys, plain against 1 draft at 32 requests"; pw
  for arm in plain d1; do
    ks="1:3,2:0"; extra=""; [ $arm = d1 ] && { ks="1:3,2:1"; extra="IRONMULE_GGML_PAD_LAST=1"; }
    (env $BASE $MTPENV IRONMULE_GGML_MTP_KS=$ks $extra PK1_SPEC=1 PK1_LABEL=$arm timeout 900 \
       nsys profile -t cuda --cuda-graph-trace=node -f true -o $W/$arm $EB --widths 32 --repeats 2 > $W/$arm.jsonl 2> $W/$arm.err)
    grep -E "Traceback|Error" $W/$arm.err | head -3
    /opt/im/bin/python -c "import json,sys;[print(sys.argv[2], r['width'], r['tok_s'], 'step', r.get('decode_ms'), 'steps', r.get('decode_steps'), r['digest']) for r in map(json.loads,open(sys.argv[1])) if 'width' in r]" $W/$arm.jsonl $arm
    nsys export -t sqlite -f true -o $W/$arm.sqlite $W/$arm.nsys-rep > /dev/null 2>&1
  done
  /opt/im/bin/python lab/q4/step_cost.py $W/plain.sqlite $W/d1.sqlite 2>&1 | tee $W/step_cost.txt
  pw; pack
fi
pack
stamp "S24-DONE"
