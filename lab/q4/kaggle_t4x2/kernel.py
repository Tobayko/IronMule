# Kaggle script kernel (GPU T4 x2): Q4's ported engine on CUDA before the A100 session, with the closest relative of
# Qwen4 that fits two T4s: unsloth's Qwen3.6-35B-A3B UD-Q4_K_M (35B MoE, 3B active, Gated DeltaNet hybrid, its MTP
# layer in the file), split by layer over both cards, on llama.cpp __LLAMA__ (tools/build_ggml.py --upstream).
# lab/pk1/engine_bench.py at 1, 8 and 32 requests, 32 new tokens, greedy, two repeats:
#   plain   no speculation
#   ngram   IronMule's n-gram speculation
#   mtp     the model's own MTP layer drafts (ironmule/mtp.py, IRONMULE_GGML_MTP=self, 3 drafts, 128-row steps)
# Every arm's token digests must equal plain's (greedy verification). Turing numbers for correctness and the MTP
# layer's cost on a MoE hybrid, not an A100 figure and not against vLLM. Pinned to a commit.
import os
import subprocess

SHA = "__SHA__"
LLAMA = "__LLAMA__"
W = "/kaggle/working"
R = "/tmp/IronMule"
M = "/tmp/m"


def sh(cmd, check=True):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)


sh(f"git clone -q https://github.com/Tobayko/IronMule.git {R} && cd {R} && git checkout -q {SHA} && git log --oneline -1")
os.chdir(R)
sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; nproc; free -g | head -2; df -h /tmp | tail -1")
sh("pip install -q cmake ninja numpy jinja2 diskcache 'mlx[cpu]>=0.32,<0.33' huggingface_hub 2>&1 | tail -1")
sh("pip install -q -e . --no-deps 2>&1 | tail -1")
dl = subprocess.Popen(f"python -c \"from huggingface_hub import hf_hub_download as d; "
                      f"print(d('unsloth/Qwen3.6-35B-A3B-MTP-GGUF', 'Qwen3.6-35B-A3B-UD-Q4_K_M.gguf', local_dir='{M}'))\" "
                      f"> {W}/download.log 2>&1", shell=True)
sh(f"python tools/build_ggml.py --cuda 75 --upstream {LLAMA} --jobs 4 --env-file {W}/ggml.env > {W}/build.log 2>&1; "
   f"tail -3 {W}/build.log")
dl.wait()
sh(f"tail -1 {W}/download.log; ls -la {M}")
env = dict(line.split(" ", 1)[1].split("=", 1) for line in open(f"{W}/ggml.env").read().splitlines())
os.environ.update({k: v.strip("'") for k, v in env.items()})
os.environ["PYTHONPATH"] = R
G = f"{M}/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
bench = f"python lab/pk1/engine_bench.py --gguf {G} --widths 1,8,32 --repeats 2 --seq-ctx 1024"
for label, extra in (("plain", "PK1_SPEC=0"), ("ngram", "PK1_SPEC=1"),
                     ("mtp", "PK1_SPEC=1 IRONMULE_GGML_MTP=self IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128")):
    sh(f"CUDA_VISIBLE_DEVICES=0,1 {extra} PK1_LABEL={label} timeout 2400 {bench} > {W}/{label}.jsonl 2> {W}/{label}.err; "
       f"cat {W}/{label}.jsonl; grep -E 'Error|error:|Traceback|GGML_ASSERT|out of memory' {W}/{label}.err | tail -8",
       check=False)
print("ALL-DONE", flush=True)
