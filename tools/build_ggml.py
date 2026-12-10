"""Build the llama.cpp library IronMule's ggml engine serves with (`ironmule serve --engine ggml`), with IronMule's kernels.

Downloads the source of llama-cpp-python 0.3.16 (its ctypes bindings and the llama.cpp it vendors, 4227c9b), applies
the patches in `native/ggml_patches/`, builds the shared libraries and `llama-server`, and prints the two environment
variables the engine reads. Nothing is installed system-wide.

  fa1   AVX-512 flash attention (`fa1_kern.h`): grouped-query heads together, blocked online softmax, f32
        accumulation. Taken on CPUs with AVX-512 for f16 KV caches; `FA1=0` at run time turns it off. KV1/FA1 in
        docs/LAB.md: 1.76x a decode step at 16 sequences of 1,024 tokens on a 4-vCPU Xeon, perplexity ratio 1.00001
        against llama.cpp's default.
  row1  AMX int8 kernels for Q8_0 weights (`row1_kern.h`) on Sapphire Rapids and later; off unless `ROW1_GGML=B16`
        (or A, B) is set at run time. ROW1 in docs/LAB.md.
  gr1   CUDA builds only: CUDA graphs on GPUs older than Ampere (a T4) when IRONMULE_CUDA_GRAPHS=1 is set at run time;
        llama.cpp turns them off there, so a one-token step launches every kernel on its own. SG1 in docs/LAB.md.
  kg1   CUDA builds only: a hook that hands a matmul to a kernel library generated and tuned for this GPU
        (IRONMULE_KG_LIB, `ironmule/kernel_gen.py`) when it has a kernel for it; llama.cpp's own kernels otherwise.

  kg5   Linux CUDA builds: experimental grouped-query decode attention on Turing, opt-in for a measured shape.
        Other shapes, types and devices use the library's own attention.
  am1   a decode can return only each output row's argmax (ironmule_set_argmax_only), computed where the logits are,
        instead of copying every row of logits to the host.
  tk1   the tokenizer compiles each pre-tokenizer regex once per thread instead of once per text fragment (Qwen2's
        pattern takes the std::regex path: about 0.23 ms per fragment); the same ids.
  gr2   CUDA builds only: CUDA graphs for decode steps of up to IRONMULE_CUDA_GRAPHS_ROWS rows (default 1, llama.cpp's).
  pk3   CUDA builds only: a graph epoch; within one graph the cuBLAS matmuls that read the same src1 node (q, k, v;
        gate, up) share one fp16 copy, and the KG library learns each src1 node (IRONMULE_PK3=0 turns sharing off).
  gr3   CUDA builds only: CUDA graphs survive warm-up (small helper graphs stay out, too many updates pause instead
        of disabling for good) and a changed graph runs once uncaptured before it is captured (IRONMULE_GR3=0 off).
  fu1   CUDA builds only: a residual ADD, its RMS_NORM and the weight MUL in one kernel, bit-identical
        (IRONMULE_FU1=0 off).
  pk4   CUDA builds only: FU1 and SWIGLU write the fp16 copy a following cuBLAS prompt matmul needs into PK3's
        slot, so no conversion kernel runs (IRONMULE_PK4=0 off).
  pk5   CUDA builds only: Q4_K -> fp16 for PK2's prompt matmuls with 16-byte stores, bit-identical to llama.cpp's
        dequantization (IRONMULE_PK5=0 off).
  em1   CUDA builds only: get_rows takes Q4_K and Q6_K rows on the GPU (convert.cu's arithmetic), so the engine can keep
        a GGUF's token embedding on the GPU and a decode step needs no CPU work (opt-in: IRONMULE_GGML_EM1=1).
  gr4   CUDA builds only: GR3's capture state per CUDA backend context instead of process-wide, so a second context
        (SD1's draft model) cannot replay another graph's instance (IRONMULE_GR4=0 off).
  qk1   CUDA builds only, experimental: matmuls that read the same activations (a layer's q, k, v) computed by one call
        of the kernel library's ironmule_kg_mul_mat_group (W4R v13), where no tensor in between shares their output
        memory (IRONMULE_KG_QKV=1, table IRONMULE_KG_QKV_TABLE; off by default).
  pk2   CUDA builds only: from IRONMULE_CUBLAS_MIN_ROWS prompt rows on, quantized matmuls go through dequantization
        and cuBLAS with fp32 accumulation instead of llama.cpp's MMQ kernels; unset keeps llama.cpp's choice.

    python tools/build_ggml.py                 # CPU build in ~/.cache/ironmule/ggml
    python tools/build_ggml.py --cuda 75,86    # with CUDA for these compute capabilities (T4 = 75)
    python tools/build_ggml.py --rocm          # detect AMD GPU targets via the local ROCm toolkit
    python tools/build_ggml.py --no-patches    # stock llama.cpp, for a fair comparison
    python tools/build_ggml.py --cuda 80 --upstream SHA   # llama.cpp at that commit with llama-cpp-python 0.3.38's
                                                          # bindings, for architectures 4227c9b lacks (Qwen4)

Then, as printed: `export IRONMULE_GGML_BINDINGS=... LLAMA_CPP_LIB_PATH=...` and `ironmule serve --engine ggml --gguf
<file.gguf> --model <registered model with the same tokenizer>`.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

VERSION = "0.3.16"
# Q4 (2026-12-06): models newer than 4227c9b (Qwen4's qwen4exp, ggml-org/llama.cpp#33626) need a current llama.cpp. With
# --upstream SHA the build takes llama.cpp at that commit and the newest bindings (llama-cpp-python 0.3.38, 2026-11-23);
# IronMule's patch sets were written against 4227c9b and are not applied there; UPSTREAM_PATCHES names the patch sets
# written for a given upstream commit, and other commits build without patches.
# Q4U1 (2026-12-07): three upstream pull requests that were open at 0c602eb, for qwen4exp on CUDA: #33868 (the GDN conv
# state and prologue chains fused, up to 32 tokens), #33873 (the QSA lightning indexer bypassed while every k-pool fits
# in top_k, where the selection is the whole causal prefix) and #33819 (a TOP_K fast path). Q4F1 (2026-12-07, IronMule):
# qwen4exp's hyper-connection mix in two kernels for up to 64 tokens (ggml-cuda/hc-mix.cu; GGML_CUDA_HC_MIX=1 on).
# Q4F3 (2026-12-07, IronMule): the QSA k-pool count padded to 512 instead of 64, so the decode graph keeps its shape and
# its CUDA graph at 32 sequences.
UPSTREAM_BINDINGS = "0.3.38"
UPSTREAM_PATCHES: dict[str, list[str]] = {"0c602eb629d974b6aa6642bb83a98a49a2a172c3": ["q4u1", "q4f1", "q4f2", "q4f3", "q4f4", "q4f5", "q4f6", "q4f8", "q4u2", "mt6"]}
LLAMA_CPP_GIT = "https://github.com/ggml-org/llama.cpp"
ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / "native" / "ggml_patches"
# patch set -> (file in the llama.cpp tree, diff), and headers copied beside them
PATCH_SETS = {
    "fa1": ([("ggml/src/ggml-cpu/ops.cpp", "ops.cpp.diff")], [("fa1_kern.h", "ggml/src/ggml-cpu/fa1_kern.h")]),
    "row1": ([("ggml/src/ggml-cpu/amx/mmq.cpp", "mmq.cpp.diff"), ("ggml/src/ggml-cpu/amx/amx.cpp", "amx.cpp.diff")],
             [("row1_kern.h", "ggml/src/ggml-cpu/amx/row1_kern.h")]),
    "kg5": ([("ggml/src/ggml-cuda/fattn.cu", "fattn.cu.diff")],
            [(h, f"ggml/src/ggml-cuda/{h}") for h in ("kg5_dispatch.cuh", "kg5_kernel.cuh")]),
    "gr1": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),
    "kg1": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after gr1, on the file gr1 left
    "pk2": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after kg1, on the file kg1 left
    "am1": ([("src/llama-context.cpp", "llama-context.cpp.diff")], []),
    "tk1": ([("src/unicode.cpp", "unicode.cpp.diff")], []),
    "tl1": ([("src/llama-context.cpp", "llama-context.cpp.diff")], []),  # after am1; diagnostics, IRONMULE_TL1
    "gr2": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after pk2
    "pk3": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after gr2
    "gr3": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after pk3
    "fu1": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after gr3
    "pk4": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after fu1
    "pk5": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after pk4
    "em1": ([("ggml/src/ggml-cuda/getrows.cu", "getrows.cu.diff"),
             ("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after pk5
    "gr4": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after em1
    "qk1": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after gr4
    "pd1": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after qk1
    # PS1 (2026-11-25): one decode call's rectangular ubatches merged into one (projections once over all rows,
    # attention per rectangle); off unless IRONMULE_PS1=1
    "ps1": ([(f"src/{name}", f"{name}.diff") for name in ("llama-batch.h", "llama-kv-cache-unified.h",
                                                         "llama-kv-cache-unified.cpp", "llama-graph.h",
                                                         "llama-graph.cpp", "llama-context.cpp")], []),  # after tl1
    # TL2 (2026-11-25, diagnostics): with IRONMULE_TL1 / IRONMULE_TL2, graph build apart from allocation, thread CPU
    # time and a merged ubatch's rectangles per ubatch; every compute-buffer and CUDA-pool growth with its host time
    "tl2": ([("src/llama-context.cpp", "llama-context.cpp.diff"), ("ggml/src/ggml-alloc.c", "ggml-alloc.c.diff")], []),
    "tl2c": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after pd1
    # PS1a (2026-11-25): ggml-alloc places a merged prefill's per-layer attention output ("ps1_all-<layer>") at its
    # first reader instead of with the graph's leafs; without it all 64 layers' outputs were live together (2.1 MB a
    # row on Qwen3-32B), the compute buffer grew 5.1 -> 18.7 GB and every new largest call reallocated it (0.38 s)
    "ps1a": ([("ggml/src/ggml-alloc.c", "ggml-alloc.c.diff")], []),  # after tl2
    # PK6 (2026-11-25): in a cuBLAS prompt step, SwiGLU and FU1's add + RMS norm skip the f32 writes only matmuls
    # taking PK3's fp16 copy would read; IRONMULE_PK6=1 (read at every graph) turns it on
    "pk6": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after tl2c
    # IP1: tile-order (in-place W4R) Q4_K matrices never reach MMQ / MMVQ; PK2's cuBLAS path asks the kernel library
    # to dequantise them. Inert without IRONMULE_W4_INPLACE.
    "ip1": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after pk6
    # PK7: gate / up written as fp16 for PK4's SWIGLU in prompt steps on PK2's cuBLAS path; off unless IRONMULE_PK7=1
    "pk7": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after ip1
    # A8: prompt rows of in-place Q4_K matrices on the kernel library's int8 kernel (q8_1 activations from PK3's fp16
    # copy) instead of dequantise + cuBLAS; off unless IRONMULE_A8=1
    "a8": ([("ggml/src/ggml-cuda/ggml-cuda.cu", "ggml-cuda.cu.diff")], []),  # after pk7
    # Q4U1 / Q4F1 (2026-12-07): written against upstream 0c602eb, see UPSTREAM_PATCHES
    "q4u1": ([(f"ggml/src/ggml-cuda/{name}", f"{name}.diff") for name in ("fusion.cu", "gated_delta_net.cu", "gated_delta_net.cuh",
                                                                       "ssm-conv.cu", "ssm-conv.cuh", "top-k.cu")]
             + [(f"src/{name}", f"{name}.diff") for name in ("llama-memory-hybrid-idx.cpp", "llama-memory-hybrid-idx.h")]
             + [("src/models/qwen4exp.cpp", "qwen4exp.cpp.diff"), ("tests/test-backend-ops.cpp", "test-backend-ops.cpp.diff")],
             []),
    "q4f1": ([("ggml/src/ggml-cuda/fusion.cu", "fusion.cu.diff"), ("tests/test-backend-ops.cpp", "test-backend-ops.cpp.diff")],
             [(h, f"ggml/src/ggml-cuda/{h}") for h in ("hc-mix.cu", "hc-mix.cuh")]),  # after q4u1
    # Q4F2 (2026-12-07): #33868's fused conv state also for prompts (up to 8,192 tokens a sequence, in chunks of 64)
    "q4f2": ([(f"ggml/src/ggml-cuda/{name}", f"{name}.diff") for name in ("fusion.cu", "ssm-conv.cu", "ssm-conv.cuh")]
             + [("tests/test-backend-ops.cpp", "test-backend-ops.cpp.diff")], []),  # after q4f1
    # Q4F3 (2026-12-07): kpool_pad 512; RTX PRO 6000, 32 requests: 20.4-21.1 ms a decode step against 21.2-21.6,
    # same tokens (docs/LAB.md, Q4 session 4)
    "q4f3": ([("src/llama-memory-hybrid-idx.cpp", "llama-memory-hybrid-idx.cpp.diff")], []),  # after q4u1
    # Q4F4 (2026-12-07): ARGMAX over long rows split across blocks (one 64-bit atomicMax key per row); the device
    # argmax of a 248,320-entry row took about 45 us on one block (RTX PRO 6000, 32 rows: 1.45 ms of a 17 ms step)
    "q4f4": ([("ggml/src/ggml-cuda/argmax.cu", "argmax.cu.diff"), ("tests/test-backend-ops.cpp", "test-backend-ops.cpp.diff")],
             []),  # after q4f2
    # Q4F5 (2026-12-07): DSV4_HC_PRE / DSV4_HC_POST with four columns a thread and the token from the grid, without
    # 64-bit division per element, the same arithmetic per element; RTX PRO 6000, a 7,632-token prompt pass spent
    # 27.8 + 26.6 ms in them (0.35 ms a call for about 280 MB, docs/LAB.md, Q4 session 7)
    "q4f5": ([("ggml/src/ggml-cuda/dsv4-hc.cu", "dsv4-hc.cu.diff"), ("tests/test-backend-ops.cpp", "test-backend-ops.cpp.diff")],
             []),  # after q4f4
    # Q4F6 (2026-12-07): no madvise prefetch of embedding rows for calls of more than 4,096 rows (LLAMA_PREFETCH_MAX_ROWS);
    # Qwen4-35B-A3B's PLE rows cost 12.9 ms of host time before a 6,576-token prompt pass (docs/LAB.md, Q4 session 8)
    "q4f6": ([("src/llama-impl.cpp", "llama-impl.cpp.diff")], []),
    # Q4F8 (2026-12-07, on unless GGML_CUDA_HC_POST_NORM=0): qwen4exp's hc_combine (DSV4_HC_POST with its sigmoid gate)
    # and the next hyper-connection mix's RMS norm times its weight as one kernel, with the unfused kernels' arithmetic;
    # the 80 RMS norms of a 6,576-token prompt pass read about 215 MB each that hc_post had just written. RTX PRO 6000,
    # Qwen4-35B-A3B: equal engine digests, +0.7 / +2.8 / +1.4 % at 1 / 8 / 32 requests (docs/LAB.md, Q4 session 11)
    "q4f8": ([(f"ggml/src/ggml-cuda/{name}", f"{name}.diff") for name in ("dsv4-hc.cu", "dsv4-hc.cuh", "fusion.cu")]
             + [("tests/test-backend-ops.cpp", "test-backend-ops.cpp.diff")], []),  # after q4f5 and q4f4
    # Q4U2 (2026-12-08): unslothai/llama.cpp PR #264 (Daniel Han), "CUDA: faster MoE prompt processing": the MoE ids of
    # MMQ/MMF sorted by a counting sort from 512 tokens (work in the number of assignments, not experts x tokens), a
    # device sort in the cuBLAS fallback, a faster GET_ROWS; reported 8-25 % faster MoE prompts on an RTX PRO 6000
    # (its PR #273). Qwen4-35B-A3B: mm_ids_helper took 10.7 ms of a 6,576-row prompt pass (docs/LAB.md, Q4 session 8).
    # GGML_CUDA_MM_IDS_SORT=0 forces the old kernel.
    "q4u2": ([(f"ggml/src/ggml-cuda/{name}", f"{name}.diff") for name in ("getrows.cu", "ggml-cuda.cu", "mmf.cu", "mmid.cu",
                                                                       "mmid.cuh", "mmq.cu")]
             + [("tests/test-backend-ops.cpp", "test-backend-ops.cpp.diff")], []),  # after q4f8
    # MT6 (2026-12-10): llama_batch_ext_add_rows, a call's MTP rows in one call instead of four ctypes calls a row (s25:
    # about 1 us each, 31,128 add_token calls in 89 catch-ups); the engine uses it when the library has it
    "mt6": ([("include/llama.h", "llama.h.diff"), ("src/llama-batch.cpp", "llama-batch.cpp.diff")], []),
}


def run(command: list[str], cwd: Path | None = None, log: Path | None = None) -> None:
    print("$", " ".join(command), flush=True)
    if log is None:
        subprocess.run(command, cwd=cwd, check=True)
        return
    with log.open("a") as handle:
        done = subprocess.run(command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT)
    if done.returncode:
        sys.exit(f"failed ({done.returncode}); see {log}")


def fetch(dest: Path, version: str = VERSION) -> Path:
    source = dest / f"llama_cpp_python-{version}"
    if source.exists():
        return source
    dest.mkdir(parents=True, exist_ok=True)
    run([sys.executable, "-m", "pip", "download", f"llama_cpp_python=={version}", "--no-binary", "llama-cpp-python", "--no-deps",
         "-d", str(dest), "-q"])
    with tarfile.open(dest / f"llama_cpp_python-{version}.tar.gz") as archive:
        archive.extractall(dest, filter="data")
    return source


def upstream_tree(source: Path, ref: str) -> Path:
    """llama.cpp at commit `ref` in place of the bindings' vendored copy (fetched once, then reused)."""
    if not re.fullmatch(r"[0-9a-f]{40}", ref):
        raise ValueError("--upstream takes a full 40-character llama.cpp commit")
    tree = source / "vendor" / "llama.cpp"
    marker = tree / ".ironmule-upstream"
    if marker.is_file() and marker.read_text().strip() == ref:
        return tree
    shutil.rmtree(tree, ignore_errors=True)
    tree.mkdir(parents=True)
    run(["git", "init", "-q"], cwd=tree)
    run(["git", "fetch", "-q", "--depth", "1", LLAMA_CPP_GIT, ref], cwd=tree)
    run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=tree)
    marker.write_text(ref + "\n")
    return tree


def patch(tree: Path, names: list[str]) -> list[str]:
    applied = []
    for name in names:
        diffs, headers = PATCH_SETS[name]
        marker = tree / f".ironmule-{name}"
        if marker.exists():
            applied.append(name)
            continue
        for target, diff in diffs:
            run(["patch", str(tree / target), str(PATCHES / name / diff)])
        for header, target in headers:
            shutil.copy(PATCHES / name / header, tree / target)
        marker.write_text("applied\n")
        applied.append(name)
    return applied


def build(tree: Path, cuda: str | None, jobs: int, rocm: str | None = None) -> Path:
    log = tree / "ironmule-build.log"
    options = ["-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON", "-DLLAMA_CURL=OFF", "-DGGML_NATIVE=ON"]
    if rocm:
        options += ["-DGGML_HIP=ON", f"-DAMDGPU_TARGETS={rocm.replace(',', ';')}"]
    if cuda:
        options += ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cuda.replace(',', ';')}"]
        from ironmule.kernel_gen import cuda_compiler_for
        compiler = cuda_compiler_for(cuda.split(","))
        if compiler is None:
            raise ValueError(f"no installed nvcc generates native code for CUDA targets {cuda}")
        root = Path(compiler).resolve().parents[1]
        options += [f"-DCUDAToolkit_ROOT={root}", f"-DCMAKE_CUDA_COMPILER={compiler}",
                    f"-DCMAKE_LIBRARY_PATH={root}/lib64/stubs"]
        # Kaggle toolkits may use the actual driver if the CUDA::cuda_driver stub is missing.
        driver = next(iter(sorted(root.glob("lib64/stubs/libcuda.so")) + sorted(root.glob("targets/*/lib/stubs/libcuda.so"))
                           + sorted(Path("/usr/lib/x86_64-linux-gnu").glob("libcuda.so*"))
                           + sorted(Path("/usr/local/nvidia/lib64").glob("libcuda.so*"))), None)
        if driver is not None:
            options.append(f"-DCUDA_cuda_driver_LIBRARY={driver}")
    run(["cmake", "-B", "build", *options], cwd=tree, log=log)
    run(["cmake", "--build", "build", "--target", "llama", "llama-server", "-j", str(jobs)], cwd=tree, log=log)
    return tree / "build" / "bin"


def rocm_targets() -> str:
    """Use ROCm's own enumeration, as CMake does for its native HIP architectures."""
    root = Path(os.environ.get("ROCM_PATH") or "/opt/rocm")
    for tool, flags in (("rocm_agent_enumerator", ["-t", "GPU"]), ("amdgpu-arch", [])):
        path = shutil.which(tool) or next((str(p) for p in (root / "bin" / tool, root / "llvm/bin" / tool)
                                        if p.is_file()), None)
        if not path:
            continue
        try:
            done = subprocess.run([path, *flags], capture_output=True, text=True, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError):
            continue
        detected = {token.split(":")[0] for token in done.stdout.split()}
        targets = sorted(t for t in detected if t != "gfx000" and re.fullmatch(r"gfx[0-9a-f]+", t))
        if targets:
            return ",".join(targets)
    raise ValueError("no native AMD GPU architecture detected; install the ROCm toolkit or specify --rocm gfxTARGET")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dest", type=Path, default=Path("~/.cache/ironmule/ggml").expanduser())
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--rocm", nargs="?", const="auto", metavar="ARCHS",
                         help="build for detected AMD GPUs or specify targets, e.g. gfx1100 or gfx90a,gfx942")
    backend.add_argument("--cuda", metavar="ARCHS", help="CUDA compute capabilities, e.g. 75,86")
    backend.add_argument("--auto", action="store_true", help="detect the visible CUDA/ROCm toolchain or build for CPU")
    parser.add_argument("--env-file", type=Path, help="write the two native library exports for a later shell")
    parser.add_argument("--no-patches", action="store_true", help="stock llama.cpp")
    parser.add_argument("--upstream", metavar="SHA", help="llama.cpp at this commit, with llama-cpp-python "
                        f"{UPSTREAM_BINDINGS}'s bindings, for models 4227c9b cannot load")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    if args.auto or args.cuda:
        sys.path.insert(0, str(ROOT))
    if args.auto:
        from ironmule.kernel_gen import _visible_cuda_devices, nvcc_path
        visible = sorted({d["cc"] for d in _visible_cuda_devices()}, key=int)
        archs = visible if visible and nvcc_path() else []
        if visible and not archs:
            print(f"No installed nvcc reports native support for {','.join(visible)}. Checking other backends.", flush=True)
        if archs:
            args.cuda = ",".join(archs)
        elif shutil.which("hipcc") or (Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "bin/hipcc").is_file():
            try:
                args.rocm = rocm_targets()
            except ValueError:
                pass
        print(f"Build target: CUDA {args.cuda}" if args.cuda else f"Build target: ROCm {args.rocm}"
              if args.rocm else "Build target: CPU", flush=True)
    if args.rocm == "auto":
        try:
            args.rocm = rocm_targets()
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Detected AMD GPU targets: {args.rocm}", flush=True)
    if args.rocm and not re.fullmatch(r"gfx[0-9a-f]+(?:,gfx[0-9a-f]+)*", args.rocm):
        parser.error("--rocm requires comma-separated gfx targets, e.g. gfx1100")
    base = args.dest / ("stock" if args.no_patches else "ironmule")
    if args.upstream:
        base = args.dest / f"upstream-{args.upstream[:12]}" / ("stock" if args.no_patches else "ironmule")
    targets = [(args.cuda, args.rocm)]
    if args.auto and (args.cuda or args.rocm):
        targets.append((None, None))
    for cuda, rocm in targets:
        dest = base / ("rocm" if rocm else "cuda" if cuda else "cpu")
        if rocm:
            dest = dest / rocm
        if args.upstream:
            source = fetch(dest, UPSTREAM_BINDINGS)
            tree = upstream_tree(source, args.upstream)
            names = list(UPSTREAM_PATCHES.get(args.upstream, []))
        else:
            source = fetch(dest)
            tree = source / "vendor" / "llama.cpp"
            names = ["fa1", "row1", "am1", "tk1", "tl1", "ps1", "tl2", "ps1a"]
            if cuda:
                names += ["gr1", "kg1", "kg5", "pk2", "gr2", "pk3", "gr3", "fu1", "pk4", "pk5", "em1", "gr4", "qk1",
                          "pd1", "tl2c", "pk6", "ip1", "pk7", "a8"]
        try:
            applied = [] if args.no_patches else patch(tree, names)
            lib = build(tree, cuda, args.jobs, rocm)
            break
        except (SystemExit, ValueError, OSError, subprocess.CalledProcessError) as exc:
            if not args.auto or not (cuda or rocm):
                raise
            print(f"Accelerator build failed ({exc}). Building the CPU backend.", file=sys.stderr, flush=True)
    print(f"\nbuilt with patches: {', '.join(applied) or 'none'}")
    print(f"export IRONMULE_GGML_BINDINGS={source}")
    print(f"export LLAMA_CPP_LIB_PATH={lib}")
    print(f"llama-server: {lib / 'llama-server'}")
    if args.env_file:
        args.env_file.write_text(f"export IRONMULE_GGML_BINDINGS={shlex.quote(str(source.resolve()))}\n"
                                 f"export LLAMA_CPP_LIB_PATH={shlex.quote(str(lib.resolve()))}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
