# Kaggle script kernel (GPU T4): A8 (Q4_K x q8_1 on int8 tensor cores, lab/a8/a8.cu) against dequantise + cuBLAS fp16
# on Qwen3-32B's matrix shapes, random Q4_K blocks. Correctness against float64 references and kernel timing on Turing;
# the T4's int8 : fp16 tensor rate is 2 : 1 as on the L40S, but its fp32 rate per tensor op is half, so this is a
# correctness run and a lower bound, not an L40S figure. Pinned to a commit.
import os
import subprocess

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
SHA = "__SHA__"
R = "/tmp/IronMule"


def sh(cmd, check=True):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)


sh(f"git clone -q https://github.com/Tobayko/IronMule.git {R} && cd {R} && git checkout -q {SHA} && git log --oneline -1")
os.chdir(R)
sh("nvidia-smi --query-gpu=name,memory.total,compute_cap,clocks.max.sm --format=csv,noheader; nvcc --version | tail -1")
sh("nvcc -O3 -std=c++17 -arch=sm_75 -Xptxas -v lab/a8/a8.cu -lcublas -o /tmp/a8 2>&1 | grep -E 'error|a8_q4k|registers|spill' | head -60")
for n, k, bs in ((25600, 5120, (512, 2048, 7168)), (5120, 25600, (512, 2048, 7168)), (8192, 5120, (2048,)),
                 (1024, 5120, (2048,)), (5120, 8192, (2048,))):
    for b in bs:
        sh(f"/tmp/a8 {n} {k} {b} 10", check=False)
print("ALL-DONE", flush=True)
