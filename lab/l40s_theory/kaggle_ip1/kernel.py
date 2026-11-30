# Kaggle script kernel (GPU T4): correctness of IP1 (in-place W4R for Q4_K and Q6_K, the ip1 ggml patch, tile-order
# dequantisation) on Qwen3-4B Q4_K_M through T4W (Turing fallbacks). Pinned to a commit. Not a performance run.
import os
import subprocess

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Kaggle's "T4 x2": W4R tunes and serves on exactly one visible device

SHA = "__SHA__"
W = "/kaggle/working"
R = "/tmp/IronMule"  # outside /kaggle/working: the output listing stays a handful of files


def sh(cmd, check=True):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)


import atexit


def dump():
    for name in ("build.log", "w4_tune.log", "decode.jsonl", "gate_inplace.json", "gate_inplace.log", "gate_ipgemm.json",
                 "gate_ipgemm.log"):
        path = f"{W}/{name}"
        if os.path.exists(path):
            print(f"===== {name} (tail)", flush=True)
            print(open(path, errors="replace").read()[-4000:], flush=True)


atexit.register(dump)
sh(f"git clone -q https://github.com/Tobayko/IronMule.git {R} && cd {R} && git checkout -q {SHA} && git log --oneline -1")
os.chdir(R)
sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; nproc; nvcc --version | tail -1")
sh("pip install -q cmake ninja numpy jinja2 diskcache 'mlx[cpu]>=0.32,<0.33' huggingface_hub 2>&1 | tail -1")
sh("pip install -q -e . --no-deps 2>&1 | tail -1")
sh(f"python tools/build_ggml.py --cuda 75 --jobs 4 --env-file {W}/ggml.env > {W}/build.log 2>&1; tail -3 {W}/build.log")
env = dict(line.split(" ", 1)[1].split("=", 1) for line in open(f"{W}/ggml.env").read().splitlines())
env = {k: v.strip("'") for k, v in env.items()}
os.environ.update(env)
os.environ["PYTHONPATH"] = R
sh(f"python -c \"from huggingface_hub import hf_hub_download as d; print(d('Qwen/Qwen3-4B-GGUF', 'Qwen3-4B-Q4_K_M.gguf', local_dir='{W}/m'))\"")
G = f"{W}/m/Qwen3-4B-Q4_K_M.gguf"
os.environ["IRONMULE_W4_TURING"] = "1"
os.environ["IRONMULE_KG"] = "0"
sh(f"python -m ironmule.w4_kernels --gguf {G} --out {W}/w4 > {W}/w4_tune.log 2>&1; tail -2 {W}/w4_tune.log")
lib = [l for l in open(f"{W}/w4_tune.log").read().splitlines() if l.startswith("export IRONMULE_KG_LIB")]
if not lib:
    raise SystemExit("no W4R library")
for part in lib[0][len("export "):].split():
    k, v = part.split("=", 1)
    os.environ[k] = v
kg = os.environ["IRONMULE_KG_LIB"]
base = "IRONMULE_GGML_PACK=1 IRONMULE_PS1=1 IRONMULE_PK6=1 IRONMULE_GGML_UBATCH=8192 IRONMULE_CUBLAS_MIN_ROWS=33"
sh(f"IRONMULE_KG_LIB= {base} python lab/l40s_theory/decode_step.py {G} stock {W}/decode.jsonl 2>&1 | grep '^{{' | tail -1", check=False)
sh(f"IRONMULE_W4_INPLACE=1 {base} python lab/l40s_theory/decode_step.py {G} inplace {W}/decode.jsonl 2>&1 | grep -v '^llama\\|^print_info\\|^load' | tail -5", check=False)
sh(f"IRONMULE_W4_INPLACE=1 IRONMULE_IP1_GEMM=1 {base} python lab/l40s_theory/decode_step.py {G} inplace_ipgemm {W}/decode.jsonl 2>&1 | grep -v '^llama\\|^print_info\\|^load' | tail -5", check=False)
sh(f"python lab/l40s_theory/compare_tokens.py {W}/decode.jsonl", check=False)
gate = ("import json,sys; from pathlib import Path; from ironmule.ggml_engine import gate; "
        "r = gate(sys.argv[1], sys.argv[1], cache=Path(sys.argv[2])); "
        "print(json.dumps({k: r.get(k) for k in ('passes', 'ratio', 'interval', 'chunks', 'streams', 'shared', 'diagnostic')}, default=str))")
for label, extra in (("gate_inplace", f"IRONMULE_W4_INPLACE=1 {base}"), ("gate_ipgemm", f"IRONMULE_W4_INPLACE=1 IRONMULE_IP1_GEMM=1 {base}")):
    sh(f"{extra} IRONMULE_GATE_STDERR_DIR={W}/{label}-stderr python -c \"{gate}\" {G} {W}/{label}-cache > {W}/{label}.json 2> {W}/{label}.log; "
       f"tail -c 3000 {W}/{label}.json; ls {W}/{label}-stderr 2>/dev/null && tail -n 30 {W}/{label}-stderr/* ", check=False)
print("ALL-DONE", flush=True)
