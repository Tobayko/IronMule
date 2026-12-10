# Kaggle script kernel (GPU T4): H2, Harness²'s loop on IronMule's execution harness (ironmule/harnessing.py), on
# Qwen3-4B Q4_K_M with the Qwen3-0.6B Q8_0 drafter. Three workload classes in turn, one shared library, so the later
# ones are proposed from the earlier ones' lessons: burst32 (32 requests at once), chat8 (8), single (one at a time).
# Probe: lab/pk1/engine_bench.py at that width (32 new tokens, greedy); gate: the 48-chunk quality gate with QG1.
# The base is the IP1 stack without PK7, A8, graphs, a prompt budget or speculation. Turing numbers for the loop's
# behaviour and relative cost, not an L40S figure. Pinned to a commit.
import json
import os
import shlex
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
# the W4R library the harness asks for: A8's own table where IRONMULE_A8 is set
pick = f'if [ "$IRONMULE_A8" = 1 ]; then export {with_a8}; else export {plain}; fi'
space = [
    {"name": "IRONMULE_PK7", "values": ["", "1"], "numeric": True},
    {"name": "IRONMULE_A8", "values": ["", "1"], "numeric": True, "requires": [["IRONMULE_W4_INPLACE", "1"]]},
    {"name": "IRONMULE_CUDA_GRAPHS_ROWS", "values": ["", "32"]},
    {"name": "IRONMULE_GGML_PROMPT_BUDGET", "values": ["", "2048"]},
    {"name": "PK1_SPEC", "values": ["0", "1"]},
    {"name": "PK1_DRAFT", "values": ["", D], "requires": [["PK1_SPEC", "1"]]},
]
open(f"{W}/space.json", "w").write(json.dumps(space))
base = {"IRONMULE_GGML_PACK": "1", "IRONMULE_PS1": "1", "IRONMULE_PK6": "1", "IRONMULE_GGML_UBATCH": "8192",
        "IRONMULE_CUBLAS_MIN_ROWS": "33", "IRONMULE_W4_INPLACE": "1", "PK1_SPEC": "0"}
gate = ("import json,sys; from pathlib import Path; from ironmule.ggml_engine import gate; "
        "r = gate(sys.argv[1], sys.argv[1], cache=Path(sys.argv[2])); "
        "print(json.dumps({'passes': r.get('passes') is True, 'ratio': r.get('ratio'), 'interval': r.get('interval')}))")
with open(f"{W}/gate.py", "w") as fh:
    fh.write(gate.replace("; ", "\n"))
for workload, width in (("burst32", 32), ("chat8", 8), ("single", 1)):
    probe = (f"{pick}; python lab/pk1/engine_bench.py --gguf {G} --widths {width} --repeats 1 --seq-ctx 1024 "
             f"2>> {W}/{workload}.err")
    gate_cmd = f"{pick}; python {W}/gate.py {G} {W}/gate-cache 2>> {W}/gate.err | tail -1"
    sh(f"python -m ironmule.harnessing --gguf {G} --workload {workload} --k 3 --max-probes 16 "
       f"--space {W}/space.json --base {shlex.quote(json.dumps(base))} --library {W}/library.json "
       f"--probe-cmd {shlex.quote(probe)} --gate-cmd {shlex.quote(gate_cmd)} 2>&1 | tee {W}/{workload}.log", check=False)
    sh(f"grep -E 'Error|error|Traceback' {W}/{workload}.err | tail -20", check=False)
print("===== library", flush=True)
print(open(f"{W}/library.json").read(), flush=True)
print("ALL-DONE", flush=True)
