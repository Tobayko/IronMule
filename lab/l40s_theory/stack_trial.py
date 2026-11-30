"""L40S (2026-11-29): the product server at 1, 8 and 32 clients with the measured levers stacked, one fresh server
per arm on one pod, 32 sequences pinned (run 1 let the width measurement choose 8 and 64), the existing mixed-progress harness (performance waves and 32 factual questions per seed).

  A1  stock: 65,536-cell shared pool, no retention limit, no generated kernels
  B1  compact pool (32 x 512 = 16,384 cells) and finished-prefix retention limited to 2,048 cells (PR 73)
  C1  B1 and W4R decode kernels, tuned at the first start (fits beside the compact pool)
  C2  C1 on the second seed

  python lab/l40s_theory/stack_trial.py --models /models --state /work/state --out /work/out/http
"""
import argparse
import os
import time
from pathlib import Path

from ironmule.ggml_profiles import FLAGS
from ironmule_product.state import ProductStore
from lab.pk6.mixed_progress import trial
from lab.pk6.warm_repeat import save

ARMS = {
    "A1": {"IRONMULE_GGML_SEQS": "32", "IRONMULE_GGML_KEEP": "1", "IRONMULE_LAB_SEQ_CTX": "2048", "IRONMULE_KG_LIB": ""},
    "B1": {"IRONMULE_GGML_SEQS": "32", "IRONMULE_GGML_KEEP": "0.125", "IRONMULE_LAB_SEQ_CTX": "512", "IRONMULE_KG_LIB": ""},
    "C1": {"IRONMULE_GGML_SEQS": "32", "IRONMULE_GGML_KEEP": "0.125", "IRONMULE_LAB_SEQ_CTX": "512", "IRONMULE_KG_LIB": None},
    # P: in-place W4R (IP1, no second weight copy), PS1's packed prefill on separate KV streams (prompt rows through
    # IP1's dequantise + cuBLAS), 32 x 1,024 cells
    "P1": {"IRONMULE_GGML_SEQS": "32", "IRONMULE_LAB_SEQ_CTX": "1024", "IRONMULE_GGML_KEEP": "1", "IRONMULE_KG_LIB": None,
           "IRONMULE_W4_INPLACE": "1", "IRONMULE_PS1": "1", "IRONMULE_PK6": "1", "IRONMULE_GGML_UBATCH": "8192",
           "IRONMULE_CUBLAS_MIN_ROWS": "33", "IRONMULE_GATE_STDERR_DIR": "/work/out/gate-stderr"},
    "C2": {"IRONMULE_GGML_SEQS": "32", "IRONMULE_GGML_KEEP": "0.125", "IRONMULE_LAB_SEQ_CTX": "512", "IRONMULE_KG_LIB": None},
}
ARMS["P2"] = ARMS["P1"]
ARM_KEYS = sorted({key for env in ARMS.values() for key in env})


def main():
    p = argparse.ArgumentParser()
    for flag in ("models", "state", "out"):
        p.add_argument("--" + flag, required=True, type=Path)
    p.add_argument("--arms", nargs="+", default=["A1", "B1", "C1", "C2"])
    args = p.parse_args()
    board = trial.board()
    ProductStore(args.state).setup("server")
    trial.SEEDS = (180341, 943819)
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    settings = {key: os.environ.get(key) for key in FLAGS}
    for arm in args.arms:
        for key, value in settings.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        for key in ARM_KEYS:  # nothing of an earlier arm's settings leaks into the next
            if key not in FLAGS:
                os.environ.pop(key, None)
        for key, value in ARMS[arm].items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        args.out = root / arm
        args.out.mkdir()
        save(args.out / "plan.json", {"hardware": board, "arm": arm, "env": ARMS[arm],
                                      "seed": trial.SEEDS[int(arm[1]) - 1]})
        deadline = time.monotonic() + float(os.environ["RP_DEADLINE"]) - time.time() - 45
        try:
            trial.measure(args, arm, board, 0, deadline)
            print(arm, "finished", flush=True)
        except Exception as exc:  # noqa: BLE001 - the next arm still runs; the failure is in the arm's folder
            save(args.out / "failed.json", {"arm": arm, "error": f"{type(exc).__name__}: {exc}"[:2000]})
            print(arm, "failed", exc, flush=True)


if __name__ == "__main__":
    main()
