# Kaggle script kernel (GPU T4 x2): Qwen4-35B-A3B itself on the ported engine before the paid A100 session. ggml-org's
# Q4_K_M (three shards, loaded as they are: about 21 GB on the cards, the 11.5 GB PLE n-gram table read lazily from
# disk by llama.cpp) split by layer over both T4s, on llama.cpp __LLAMA__ (tools/build_ggml.py --upstream).
# lab/pk1/engine_bench.py at 1, 8 and 32 requests, 32 new tokens, greedy, two repeats:
#   plain   no speculation
#   mtp     the Q8_0 MTP sidecar drafts (ironmule/mtp.py: 3 drafts, 128-row steps, hidden rows on the device where
#           llama.cpp allows it, drafting only in load bands where it measured cheaper)
# Checks that the model loads and runs on CUDA, that MTP's device rows work there, and what each arm costs on Turing.
# Not an A100 figure and not against vLLM. Pinned to a commit.
import os
import subprocess

SHA = "__SHA__"
LLAMA = "__LLAMA__"
ARMS = "__ARMS__".split(",")  # e.g. plain,mtp
W = "/kaggle/working"
R = "/tmp/IronMule"
M = "/tmp/m"


def sh(cmd, check=True):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)


sh(f"git clone -q https://github.com/Tobayko/IronMule.git {R} && cd {R} && git checkout -q {SHA} && git log --oneline -1")
os.chdir(R)
sh("nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader; nproc; free -g | head -2; "
   "df -h /tmp | tail -1")
sh("pip install -q cmake ninja numpy jinja2 diskcache 'mlx[cpu]>=0.32,<0.33' huggingface_hub 2>&1 | tail -1")
sh("pip install -q -e . --no-deps 2>&1 | tail -1")
dl = subprocess.Popen(f"python -c \"from huggingface_hub import snapshot_download as s; "
                      f"print(s('ggml-org/Qwen4-35B-A3B-GGUF', local_dir='{M}', max_workers=8, "
                      f"allow_patterns=['Qwen4-35B-A3B-Q4_K_M-*', 'mtp-Qwen4-35B-A3B-Q8_0.gguf']))\" "
                      f"> {W}/download.log 2>&1", shell=True)
sh(f"python tools/build_ggml.py --cuda 75 --upstream {LLAMA} --jobs 4 --env-file {W}/ggml.env > {W}/build.log 2>&1; "
   f"tail -3 {W}/build.log")
dl.wait()
sh(f"tail -1 {W}/download.log; ls -la {M}")
env = dict(line.split(" ", 1)[1].split("=", 1) for line in open(f"{W}/ggml.env").read().splitlines())
os.environ.update({k: v.strip("'") for k, v in env.items()})
os.environ["PYTHONPATH"] = R
G = f"{M}/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
MTP = f"{M}/mtp-Qwen4-35B-A3B-Q8_0.gguf"
bench = f"python lab/pk1/engine_bench.py --gguf {G} --widths 1,8,32 --repeats 2 --seq-ctx 1024"
for label, extra in (("plain", "PK1_SPEC=0"),
                     ("mtp", f"PK1_SPEC=1 IRONMULE_GGML_MTP={MTP} IRONMULE_GGML_MTP_K=3 IRONMULE_GGML_MAX_ROWS=128")):
    if label not in ARMS:
        continue
    sh(f"CUDA_VISIBLE_DEVICES=0,1 {extra} PK1_LABEL={label} timeout 2700 {bench} > {W}/{label}.jsonl 2> {W}/{label}.err; "
       f"cat {W}/{label}.jsonl; grep -E 'Error|error:|Traceback|GGML_ASSERT|out of memory|h_nextn|buffer size' "
       f"{W}/{label}.err | tail -12; echo reserves $(grep -c 'sched_reserve: .*compute buffer size' {W}/{label}.err); "
       f"grep -E 'model buffer size|RS buffer size|KV buffer size|h_nextn buffer' {W}/{label}.err | sort | uniq -c; "
       f"gzip -f {W}/{label}.err", check=False)
print("ALL-DONE", flush=True)
