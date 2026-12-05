# Kaggle script kernel (GPU T4): A8 in the engine on Qwen3-4B Q4_K_M. IP1 in place with PS1, PK6, PK7 and PK2 from 33
# rows, without and with IRONMULE_A8=1 (prompt rows of in-place Q4_K on the int8 kernel): packed-prefill time, greedy
# tokens after the prefill and over 16 decode steps, and the 48-chunk quality gate with A8. Turing numbers, not an
# L40S figure. Pinned to a commit.
import atexit
import json
import os
import subprocess

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
SHA = "__SHA__"
W = "/kaggle/working"
R = "/tmp/IronMule"


def sh(cmd, check=True):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)


def dump():
    for name in ("build.log", "w4_tune.log", "gate_a8.json", "gate_a8.log"):
        path = f"{W}/{name}"
        if os.path.exists(path):
            print(f"===== {name} (tail)", flush=True)
            print(open(path, errors="replace").read()[-3000:], flush=True)


atexit.register(dump)
sh(f"git clone -q https://github.com/Tobayko/IronMule.git {R} && cd {R} && git checkout -q {SHA} && git log --oneline -1")
os.chdir(R)
sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; nvcc --version | tail -1")
sh("pip install -q cmake ninja numpy jinja2 diskcache 'mlx[cpu]>=0.32,<0.33' huggingface_hub 2>&1 | tail -1")
sh("pip install -q -e . --no-deps 2>&1 | tail -1")
sh(f"python tools/build_ggml.py --cuda 75 --jobs 4 --env-file {W}/ggml.env > {W}/build.log 2>&1; tail -3 {W}/build.log")
env = dict(line.split(" ", 1)[1].split("=", 1) for line in open(f"{W}/ggml.env").read().splitlines())
os.environ.update({k: v.strip("'") for k, v in env.items()})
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
base = ("IRONMULE_GGML_PACK=1 IRONMULE_PS1=1 IRONMULE_PK6=1 IRONMULE_PK7=1 IRONMULE_GGML_UBATCH=16384 "
        "IRONMULE_CUBLAS_MIN_ROWS=33 IRONMULE_W4_INPLACE=1")
out = f"{W}/prefill.jsonl"
for label, extra in (("inplace", ""), ("inplace_a8", "IRONMULE_A8=1"), ("inplace_again", ""), ("inplace_a8_again", "IRONMULE_A8=1")):
    sh(f"{base} {extra} python lab/a8/prefill_step.py {G} {label} {out} 2>&1 | grep '^{{' | tail -1", check=False)
recs = {}
for line in open(out):
    r = json.loads(line)
    recs[r["label"]] = r
ref = recs.get("inplace")
for label, r in recs.items():
    if ref is None:
        break
    same = sum(a == b for x, y in zip(ref["tokens"], r["tokens"]) for a, b in zip(x, y))
    total = sum(len(x) for x in ref["tokens"])
    first = sum(a == b for a, b in zip(ref["tokens"][0], r["tokens"][0]))
    print(f"{label}: prefill {r['prefill_ms']} ms, first tokens {first}/32, all tokens {same}/{total}, {r['counts']}", flush=True)
gate = ("import json,sys; from pathlib import Path; from ironmule.ggml_engine import gate; "
        "r = gate(sys.argv[1], sys.argv[1], cache=Path(sys.argv[2])); "
        "print(json.dumps({k: r.get(k) for k in ('passes', 'ratio', 'interval', 'chunks', 'streams', 'shared', 'diagnostic')}, default=str))")
sh(f"{base} IRONMULE_A8=1 IRONMULE_GATE_STDERR_DIR={W}/gate-stderr python -c \"{gate}\" {G} {W}/gate-cache > {W}/gate_a8.json "
   f"2> {W}/gate_a8.log; tail -c 3000 {W}/gate_a8.json; ls {W}/gate-stderr 2>/dev/null && tail -n 30 {W}/gate-stderr/*", check=False)
print("ALL-DONE", flush=True)
