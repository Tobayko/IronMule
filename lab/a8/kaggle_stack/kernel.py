# Kaggle script kernel (GPU T4): the HX1 stack on Qwen3-4B Q4_K_M through lab/pk1/engine_bench.py (no HTTP), widths 1, 8
# and 32, 32 new tokens, greedy. IP1 in place with PS1, PK6, PK7 and PK2 from 33 rows in every arm:
#   ip        no speculation
#   ip_a8t    + A8 where the W4R tuner measured it faster than dequantise + cuBLAS (IRONMULE_A8=1 at tuning: its own
#             library and table; A8T lines on stderr would mean a shape the table lacks)
#   ip_ngram  + IronMule's n-gram speculation (the engine default)
#   ip_draft  + the Qwen3-0.6B Q8_0 drafter (SD1)
# Turing numbers for correctness and relative cost, not an L40S figure. Pinned to a commit.
import os
import subprocess

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
SHA = "__SHA__"
W = "/kaggle/working"
R = "/tmp/IronMule"


def sh(cmd, check=True):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)


sh(f"git clone -q https://github.com/Tobayko/IronMule.git {R} && cd {R} && git checkout -q {SHA} && git log --oneline -1")
os.chdir(R)
sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader")
sh("pip install -q cmake ninja numpy jinja2 diskcache 'mlx[cpu]>=0.32,<0.33' huggingface_hub 2>&1 | tail -1")
sh("pip install -q -e . --no-deps 2>&1 | tail -1")
sh(f"python tools/build_ggml.py --cuda 75 --jobs 4 --env-file {W}/ggml.env > {W}/build.log 2>&1; tail -2 {W}/build.log")
env = dict(line.split(" ", 1)[1].split("=", 1) for line in open(f"{W}/ggml.env").read().splitlines())
os.environ.update({k: v.strip("'") for k, v in env.items()})
os.environ["PYTHONPATH"] = R
for repo, name in (("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"), ("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf")):
    sh(f"python -c \"from huggingface_hub import hf_hub_download as d; print(d('{repo}', '{name}', local_dir='{W}/m'))\"")
G, D = f"{W}/m/Qwen3-4B-Q4_K_M.gguf", f"{W}/m/Qwen3-0.6B-Q8_0.gguf"
os.environ["IRONMULE_W4_TURING"] = "1"
os.environ["IRONMULE_KG"] = "0"


def tune(a8):
    log = f"{W}/w4_tune{'_a8' if a8 else ''}.log"
    sh(f"IRONMULE_A8={int(a8)} python -m ironmule.w4_kernels --gguf {G} --out {W}/w4 > {log} 2>&1; tail -1 {log}")
    text = open(log).read().splitlines()
    for line in text:
        if line.startswith('{"a8_tuned"'):
            print(line, flush=True)
    lib = [l for l in text if l.startswith("export IRONMULE_KG_LIB")]
    if not lib:
        raise SystemExit("no W4R library")
    return lib[0][len("export "):]


plain, with_a8 = tune(False), tune(True)
base = ("IRONMULE_GGML_PACK=1 IRONMULE_PS1=1 IRONMULE_PK6=1 IRONMULE_PK7=1 IRONMULE_GGML_UBATCH=8192 "
        "IRONMULE_CUBLAS_MIN_ROWS=33 IRONMULE_W4_INPLACE=1 IRONMULE_CUDA_GRAPHS_ROWS=32")
bench = f"python lab/pk1/engine_bench.py --gguf {G} --widths 1,8,32 --repeats 2 --seq-ctx 1024"
for label, extra in (("ip", f"{plain} PK1_SPEC=0"), ("ip_a8t", f"{with_a8} PK1_SPEC=0 IRONMULE_A8=1 IRONMULE_A8_LOG=1"),
                     ("ip_ngram", f"{plain} PK1_SPEC=1"), ("ip_draft", f"{plain} PK1_SPEC=1 PK1_DRAFT={D}")):
    sh(f"{base} {extra} PK1_LABEL={label} {bench} > {W}/{label}.jsonl 2> {W}/{label}.err; "
       f"cat {W}/{label}.jsonl; grep -E 'A8T|Error|error|Traceback' {W}/{label}.err | tail -40", check=False)
print("ALL-DONE", flush=True)
