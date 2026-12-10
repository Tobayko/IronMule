#!/usr/bin/env bash
# Q4 session 27 (RTX PRO 6000): MT5 (MTP prompt catch-up limited to each prompt's last 64 rows) and MT6 (a catch-up's
# rows into the MTP batch in one native call, native/ggml_patches/mt6). s25: 31,128 add_token calls with three more
# each at about 1 us; a 7,632-row prompt catch-up spent some 30 ms building its batch (MT6 prepares it in 1.3 ms).
#   bash lab/q4/s27.sh > /work/s27.log 2>&1        (pod image vllm/vllm-openai:qwen4, repository at /work/IronMule)
#   B   downloads, the patched build (with mt6)
#   E   engine, 3 alternating rounds, 8 and 32 requests: plain, 1 draft without MT6 (IRONMULE_GGML_MTP_BULK=0),
#       1 draft (MT6), 1 draft + MT5 (tail 64); acceptance and digests
# Rules, fixed before the data: MT6 stays if 1 draft and 1 draft without MT6 have equal digests and MT6 is not slower;
# MT5 is worth an HTTP check if 1 draft + MT5 is at least 2 % faster than 1 draft at 32 requests and not slower at 8.
set -uo pipefail
SHA=0c602eb629d974b6aa6642bb83a98a49a2a172c3
PHASES=${PHASES:-BE}
VLLM=${VLLM:-0}
W=${W:-/work/s27}
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/s27.tgz --exclude=st --exclude="*.gguf" --exclude="*.err" --exclude="serve_*.log" \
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
if [[ $PHASES == *E* ]]; then
  stamp "E: plain, 1 draft without MT6, 1 draft, 1 draft + MT5"; pw
  for r in a b c; do
    for arm in plain d1n d1 d1t; do
      ks=1:3,2:1; x="IRONMULE_GGML_PAD_LAST=1"
      [ $arm = plain ] && { ks=1:3,2:0; x=""; }
      [ $arm = d1n ] && x="IRONMULE_GGML_PAD_LAST=1 IRONMULE_GGML_MTP_BULK=0"
      [ $arm = d1t ] && x="IRONMULE_GGML_PAD_LAST=1 IRONMULE_GGML_MTP_TAIL=64"
      (env $BASE $MTPENV IRONMULE_GGML_MTP_KS=$ks $x PK1_SPEC=1 PK1_LABEL=${arm}_$r timeout 900 $EB --widths 8,32 --repeats 1 \
         > $W/eb_${arm}_$r.jsonl 2> $W/eb_${arm}_$r.err)
      /opt/im/bin/python - $W/eb_${arm}_$r.jsonl ${arm}_$r <<'PY'
import json, re, sys
acc = None
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if "width" in r:
        print(sys.argv[2], r["width"], r["tok_s"], "ttft", r["ttft_p50_ms"], "step", r.get("decode_ms"), "steps",
              r.get("decode_steps"), "prefill", r.get("prefill_s"), r["digest"])
    m = re.search(r'"acceptance": ([0-9.]+)', line)
    if m:
        acc = m.group(1)
print(sys.argv[2], "acceptance", acc)
PY
      grep -E "Traceback|Error" $W/eb_${arm}_$r.err | head -2
    done
  done
  pw; pack
fi
pack
stamp "S27-DONE"
