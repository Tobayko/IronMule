#!/usr/bin/env bash
# Q4 session 1 (2026-12-06, owner: Qwen4 35B against vLLM on a RunPod A100 80GB, Q4_K_M against vLLM's FP8): the
# first measurements of Qwen4-35B-A3B. Pod image vllm/vllm-openai:qwen4 (vLLM with Qwen4, nvcc and cuBLAS headers).
#   bash lab/q4/a100_s1.sh SHA > /work/q4.log 2>&1      (SHA: the llama.cpp commit, tools/build_ggml.py --upstream)
#
#   V   vLLM, once (no earlier data for this model): Qwen/Qwen4-35B-A3B-FP8 as the vLLM recipe serves it (MTP with 3
#       drafts) with the KV cache it accepts on the card (NVFP4 on Blackwell, then FP8, then auto); then the
#       same without speculation. lab/pk1/http_bench.py at 1, 8 and 32 clients, 3 repeats, 32 new tokens, thinking off,
#       the factual check at 8 clients. The server's own version and flags are logged.
#   I   IronMule: ggml-org's Qwen4-35B-A3B Q4_K_M (shards merged into one file) through `ironmule serve --agent on`
#       on llama.cpp SHA with the ported engine (quality gate, width measurement), the same benchmark, both with
#       packed prefill (PK1): plain, and with the MTP head's drafts (ironmule/mtp.py, the Q8_0 sidecar, 3 drafts,
#       DraftChoice). Cost cut (owner, 2026-12-06: "as cheap as possible"): no llama-server arm, no NVFP4 attempt.
# Result: tok/s per width (median of the repeats) and first-token p50, IronMule against each vLLM configuration.
set -uo pipefail
SHA=$1
PHASES=${PHASES:-VI}  # V: vLLM, I: IronMule, P: profiles (a second run on the same pod: nothing downloaded again)
W=${W:-/work/q4}  # results; a later run on the same pod names its own directory
mkdir -p $W /models
cd /work/IronMule
stamp() { echo "== $(date +%H:%M:%S) $*"; }
pack() { (cd $W && tar czf /work/q4.tgz --exclude='st' --exclude='*.gguf' --exclude='*.nsys-rep' * 2>/dev/null); }
trap pack EXIT
stamp "IronMule $(git log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,power.limit,driver_version --format=csv,noheader | tee $W/gpu.txt
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d .)  # 80 on an A100, 120 on an RTX PRO 6000
nproc; free -g | head -2; df -h /work | tail -1
python3 -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)" | tee $W/vllm_version.txt

stamp "setup: IronMule venv, llama.cpp build, downloads (in parallel)"
dl() {  # repo dir patterns...
  local repo=$1 dir=$2; shift 2
  python3 -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=sys.argv[3:] or None, max_workers=16))" "$repo" "$dir" "$@"
}
G=/models/Qwen4-35B-A3B-Q4_K_M.gguf
[[ $PHASES == *V* ]] && ( dl Qwen/Qwen4-35B-A3B-FP8 /models/fp8 > $W/dl_fp8.log 2>&1; echo "rc=$?" >> $W/dl_fp8.log ) &
[ -f $G ] || ( dl ggml-org/Qwen4-35B-A3B-GGUF /models/gguf 'Qwen4-35B-A3B-Q4_K_M-*' 'mtp-Qwen4-35B-A3B-Q8_0.gguf' \
    > $W/dl_gguf.log 2>&1; echo "rc=$?" >> $W/dl_gguf.log ) &
command -v git > /dev/null || (apt-get update -qq && apt-get install -y -qq git) > $W/apt.log 2>&1
# current llama.cpp includes nvml.h for CUDA; the vLLM image has the runtime only (pod of 2026-12-06)
[ -f /usr/local/cuda/include/nvml.h ] || (apt-get update -qq &&
  apt-get install -y -qq cuda-nvml-dev-$(echo $CUDA_VERSION | cut -d. -f1-2 | tr . -)) >> $W/apt.log 2>&1
# nproc shows the host's cores (112 on that pod), the container's quota was 11.9: as many jobs as the quota
JOBS=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ "${JOBS:-0}" -gt 0 ] || JOBS=$(nproc)
python3 -m venv /opt/im && /opt/im/bin/pip install -q -e ".[cpu]" jinja2 diskcache cmake ninja > $W/pip.log 2>&1
export PATH=$PATH:/opt/im/bin  # cmake and ninja for the build, after the image's own tools
/opt/im/bin/python tools/build_ggml.py --cuda $CC --upstream $SHA --jobs $JOBS --env-file $W/ggml.env > $W/build.log 2>&1
tail -3 $W/build.log
source $W/ggml.env
cmake --build $LLAMA_CPP_LIB_PATH/.. --target llama-gguf-split -j $JOBS >> $W/build.log 2>&1
wait
tail -n 1 $W/dl_fp8.log $W/dl_gguf.log
if [ ! -f $G ]; then
  $LLAMA_CPP_LIB_PATH/llama-gguf-split --merge /models/gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf $G > $W/merge.log 2>&1
  tail -n 1 $W/merge.log; ls -la $G && rm -f /models/gguf/Qwen4-35B-A3B-Q4_K_M-0000*
fi
MTP=/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf

bench() {  # url engine model label [extra]
  local url=$1 eng=$2 model=$3 label=$4; shift 4
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url $url --engine $eng --model $model --widths 1,8,32 --repeats 3 \
    --label $label "$@" > $W/http_$label.jsonl 2> $W/http_$label.err
  /opt/im/bin/python -c "import json,sys;[print(r.get('label'),r.get('warmup_s') or (r['repeat'],r['width'],r['tok_s'],r['ttft_p50_ms'],r.get('quality'))) for r in map(json.loads,open(sys.argv[1]))]" $W/http_$label.jsonl
  tail -2 $W/http_$label.err
  timeout 1500 /opt/im/bin/python lab/pk1/http_bench.py --url $url --engine $eng --model $model --widths 8 --repeats 1 --quality \
    --label ${label}_q > $W/http_${label}_q.jsonl 2>> $W/http_$label.err
  grep -o '"quality": "[0-9/]*"' $W/http_${label}_q.jsonl
  pack
}
ready() {  # url pid -> 0 once the server lists its models, 1 when the process ended first or after 25 minutes
  local end=$(( $(date +%s) + 1500 ))
  until curl -sf $1/v1/models > /dev/null; do
    kill -0 $2 2>/dev/null || return 1; [ $(date +%s) -lt $end ] || { kill $2; return 1; }; sleep 5
  done
}

[[ $PHASES == *V* ]] && stamp "V: vLLM"
vllm_up() {  # label, extra flags...
  local label=$1; shift
  VLLM_USE_RUST_FRONTEND=1 vllm serve /models/fp8 --served-model-name compare --trust-remote-code \
    --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 4096 --max-num-seqs 32 \
    --gpu-memory-utilization 0.90 --language-model-only --disable-flashinfer-autotune --host 127.0.0.1 --port 8001 \
    "$@" > $W/serve_$label.log 2>&1 &
  VPID=$!
  local t0=$(date +%s)
  if ready http://127.0.0.1:8001 $VPID; then
    stamp "vLLM $label up after $(( $(date +%s) - t0 )) s: $*"; return 0
  fi
  stamp "vLLM $label failed: $*"; grep -iE "error|not supported|unsupported" $W/serve_$label.log | tail -3; return 1
}
vllm_down() { kill $VPID 2>/dev/null; wait $VPID 2>/dev/null; sleep 5; }
if [[ $PHASES == *V* ]]; then
SPEC='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
VCFG=""
KVS=("--kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8" "--kv-cache-dtype auto")
# the recipe's NVFP4 KV cache needs Blackwell; Ampere has no FP8 KV in Triton either (A100 pod of 2026-12-06)
[ $CC -ge 100 ] && KVS=("--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8" "${KVS[@]}")
for kv in "${KVS[@]}"; do
  if vllm_up vllm_mtp $kv --speculative-config "$SPEC"; then VCFG=$kv; break; fi
  vllm_down
done
if [ -n "$VCFG" ]; then
  echo "$VCFG" > $W/vllm_kv.txt
  bench http://127.0.0.1:8001 vllm compare vllm_mtp
  vllm_down
  if vllm_up vllm_plain $VCFG; then bench http://127.0.0.1:8001 vllm compare vllm_plain; fi
  vllm_down
fi
fi

[[ $PHASES == *I* ]] || { pack; stamp "S1-DONE"; exit 0; }
stamp "I: IronMule"
ST=$W/st
/opt/im/bin/python -c "from pathlib import Path; from ironmule_product.state import ProductStore; ProductStore(Path('$ST')).setup('server')"
im_arm() {  # label, extra env... (IronMule's own kernel library is not built for this llama.cpp: KG off)
  local label=$1; shift
  (unset IRONMULE_COMPARE_LOCAL_KEY; env IRONMULE_KG=0 IRONMULE_W4=0 IRONMULE_GGML_SEQ_CTX=4096 "$@" \
     /opt/im/bin/python -m ironmule_cli serve --gguf $G --state-dir $ST --agent on --no-thinking \
     --api-key-env IRONMULE_COMPARE_LOCAL_KEY --host 127.0.0.1 --port 8002 > $W/serve_$label.log 2>&1) &
  local pid=$! t0=$(date +%s)
  if ready http://127.0.0.1:8002 $pid; then
    stamp "IronMule $label up after $(( $(date +%s) - t0 )) s: $*"
    grep -E '"ggml_gate"|"ggml_sequences"|"agent"|"harnessing"|"ggml_kernel' $W/serve_$label.log | cut -c1-400
    bench http://127.0.0.1:8002 ironmule gguf/Qwen4-35B-A3B-Q4_K_M $label
  else
    stamp "IronMule $label did not start"; grep -vE "llama_model_loader|print_info|create_tensor" $W/serve_$label.log | tail -20
  fi
  pkill -f "[i]ronmule_cli serve"; sleep 10
}
im_arm ironmule_pack IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192
# MTP (ironmule/mtp.py): the model's own draft head, 3 drafts, steps of up to 32 x 4 rows
im_arm ironmule_mtp_pack IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128 IRONMULE_GGML_PACK=1 \
  IRONMULE_GGML_UBATCH=8192

if [[ $PHASES == *P* ]]; then  # profiles for the next step (no HTTP): the drafter's choices, a 1-client MTP step, prefill
  stamp "P: profiles"
  command -v nsys > /dev/null || (apt-get install -y -qq cuda-nsight-systems-$(echo $CUDA_VERSION | cut -d. -f1-2 | tr . -)) \
    > $W/nsys_install.log 2>&1
  EB="/opt/im/bin/python lab/pk1/engine_bench.py --gguf $G --seq-ctx 1024"
  MTPENV="PK1_SPEC=1 IRONMULE_GGML_MTP=$MTP IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192"
  env $MTPENV PK1_LABEL=eb_mtp timeout 1200 $EB --widths 1,8,32 --repeats 2 > $W/eb_mtp.jsonl 2> $W/eb_mtp.err
  tail -n 1 $W/eb_mtp.jsonl | cut -c1-1500
  NS="nsys profile -t cuda --cuda-graph-trace=node -f true"
  env $MTPENV PK1_LABEL=pw1 timeout 900 $NS -o $W/pw1 $EB --widths 1 --repeats 1 > $W/pw1.jsonl 2> $W/pw1.err
  env PK1_SPEC=0 IRONMULE_GGML_PACK=1 IRONMULE_GGML_UBATCH=8192 PK1_LABEL=ppf timeout 900 $NS -o $W/ppf $EB --widths 32 \
    --repeats 1 --limit 1 > $W/ppf.jsonl 2> $W/ppf.err
  for r in pw1 ppf; do nsys stats -r cuda_gpu_kern_sum,cuda_api_sum --format csv -o $W/$r $W/$r.nsys-rep > /dev/null 2>&1; done
  ls $W/*.csv
fi

pack
stamp "S1-DONE"
