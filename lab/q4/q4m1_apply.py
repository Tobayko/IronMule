"""Q4M1 (session 23): put lab/q4/q4m1/q4m1.cu into a llama.cpp 0c602eb tree and hook it into MUL_MAT_ID.

  python lab/q4/q4m1_apply.py <llama.cpp root>

Copies q4m1.cu beside ggml-cuda.cu (the CUDA sources are globbed, so CMake must configure again) and adds two calls:
ggml_cuda_mul_mat_id tries Q4M1 first, and ggml_cuda_mul_mat_id_needs_sync reports Q4M1's stream sync, so no CUDA
graph is captured over it. Idempotent.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path


def sub(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old[:80]
    return text.replace(old, new)


def main(root: Path) -> None:
    cuda = root / "ggml" / "src" / "ggml-cuda"
    shutil.copy(Path(__file__).resolve().parent / "q4m1" / "q4m1.cu", cuda / "q4m1.cu")
    f = cuda / "ggml-cuda.cu"
    t = f.read_text()
    if "ironmule_q4m1" in t:
        print("q4m1 already hooked")
        return
    t = sub(t, "static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {\n",
            "// Q4M1 (IronMule lab): MoE prompt matmuls on FP8 tensor cores, opt-in (q4m1.cu)\n"
            "bool ironmule_q4m1_applies(const ggml_tensor * dst);\n"
            "bool ironmule_q4m1_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);\n\n"
            "static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {\n"
            "    if (ironmule_q4m1_applies(dst)) {\n"
            "        return true;\n"
            "    }\n")
    t = sub(t, "static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n",
            "static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n"
            "    if (ironmule_q4m1_mul_mat_id(ctx, dst)) {\n"
            "        return false;\n"
            "    }\n")
    f.write_text(t)
    print("q4m1 hooked")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
