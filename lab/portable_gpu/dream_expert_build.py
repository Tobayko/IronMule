"""Generate bounded host checks and offline device executables from the same probe."""

import shutil
import tempfile
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_expert_shape as shape
from . import dream_match_lesson as prior
from .dream_match import need

cuda = prior.cuda
run = cuda.layout_lab._run
ROOT = Path(__file__).parent
HARNESS = "b026b27f328eb60f1ebda9f45f72549a227efc3379fb5c1c0ad846ff5fa54d4c"
RUNNER = "0843b786420c3828234e5c5771087f2124e01e25a007e66d905138020359780b"
FLAGS = [
    "-std=c++17",
    "-O2",
    "-ffp-contract=off",
    "-fno-strict-aliasing",
    "-fsanitize=address,undefined",
    "-fno-sanitize-recover=all",
]


def read(name, pin):
    return prior.artifact(ROOT / name, pin)


def transcribe(unit, headers):
    # Trusted bytes only, checked before entry. Replace CUDA warp intrinsics
    # by a synchronous XOR tree after all 32 lane contributions have arrived.
    vec = headers["src/ggml-cuda/vecdotq.cuh"].decode()
    base = (
        read("dream_match_host.cpp", prior.host.FIXTURE)
        .decode()
        .split("// INSERT_FUNCTIONS")[0]
    )
    for name in ("vec_dot_q4_K_q8_1_impl_vmmq", "vec_dot_q4_K_q8_1"):
        base += cuda.dot(vec, name) + "\n"
    if "float im_fold_impl(" in unit:
        base += unit[
            unit.index(
                "static __device__ __forceinline__ float im_fold_impl("
            ) : unit.index('extern "C" __global__ __launch_bounds__')
        ]
    need("#define VDR_Q4_K_Q8_1_MMVQ 2" in vec, "wrong vector width")
    common = headers["src/ggml-cuda/common.cuh"].decode()
    a = common.index("struct ggml_cuda_mm_fusion_args_device {")
    fusion = common[a : common.index("\n};", a) + 3]
    unary = headers["src/ggml-cuda/unary.cuh"].decode()
    a = unary.index("__device__ __forceinline__ float ggml_cuda_op_silu_single(")
    fusion += "\n" + unary[a : unary.index("\n}", a) + 2]
    start = unit.index("void im_probe(")
    end = unit.index("ids_stride) {", start) + len("ids_stride) {")
    partial = unit.index("// partial sum for each thread", end)
    stop = unit.index("// Warp-level reduction", partial)
    final = unit[stop : unit.rindex("\n}")]
    final = cuda.sub(
        final, "warp_reduce_sum<warp_size>(tmp[i])", "reduce_host(partials,lane,i)"
    )
    final = cuda.sub(
        final,
        "warp_reduce_sum<warp_size>(tmp_gate[i])",
        "reduce_host(partials,lane,i+2)",
    )
    src = read("dream_expert_host.cpp", HARNESS).decode()
    for label, content in (
        ("ARITHMETIC", base),
        ("FUSION", fusion),
        ("SIGNATURE", unit[start:end]),
        ("BODY", unit[end:stop]),
        ("PREFIX", unit[end:partial]),
        ("REDUCE_AND_STORE", final),
    ):
        src = cuda.sub(src, "// IM_" + label, content)
    return src.encode()


def trusted(tree):
    path = tree / "ggml/src/ggml-cuda"
    stock = prior.artifact(path / "mmvq.cu", cuda.SOURCE)
    top = prior.artifact(path / "topk-moe.cu", shape.TOP)
    headers = cuda.layout_lab._headers(tree)
    need(
        cuda.layout_lab.HEADERS == cuda.HEADERS
        and b"ids += n_experts * row;" in top
        and b"ids->nb[1] / ggml_type_size(ids->type)" in stock,
        "ID layout contract",
    )
    return stock, headers


def build(tree, include, parent, output):
    need(
        output.is_absolute() and tree.is_absolute() and include.is_absolute(),
        "absolute lab paths",
    )
    manifest = prior.verify_build(parent)
    stock, headers = trusted(tree)
    compiler, host = shutil.which("nvcc"), shutil.which("g++")
    need(
        compiler and host and (include / "cublas_v2.h").is_file(),
        "missing trusted compilers",
    )
    output.mkdir(mode=0o700, exist_ok=False)
    runner = read("dream_expert_runner.cuh", RUNNER)
    units = {}
    with tempfile.TemporaryDirectory(dir=output) as temp:
        job = Path(temp)
        for k, data in headers.items():
            dest = job / k
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        version = run([compiler, "--version"], job)
        need(b"V12.8.93" in version, "CUDA version")
        gcc = run([host, "-dumpfullversion"], job).decode().strip()
        for arm in cuda.ARMS:
            unit = cuda.generate(stock, headers["src/ggml-cuda/vecdotq.cuh"], arm)
            ref = manifest["units"][arm]
            need(sha(unit) == ref["source"], "changed device source")
            cpu = (
                transcribe(unit.decode(), headers) + b"\n#define IM_DEVICE 0\n" + runner
            )
            # The host MMVQ/MMQ dispatcher depends on ggml_is_quantized.
            # Only the standalone probe is linked. Require its exact old ELF text.
            a = unit.index(b"bool ggml_cuda_should_use_mmvq(")
            b = unit.index(b"\n}", a) + 2
            need(
                b"ggml_is_quantized" in unit[a:b] and b < unit.index(b"void im_probe("),
                "dispatch boundary",
            )
            device = unit[:a] + unit[b:] + b"\n#define IM_DEVICE 1\n" + runner
            name = "src/ggml-cuda/check.cu"
            (job / name).write_bytes(device)
            (job / "host.cpp").write_bytes(cpu)
            args = [compiler, *cuda.FLAGS, "-I" + str(include), name]
            run([*args, "--cubin", "-o", "check.cubin"], job, timeout=100)
            code = cuda.device_text((job / "check.cubin").read_bytes())
            need(sha(code) == ref["text"], "device text drift")
            run([*args, "--compress-mode=none", "-o", "device"], job, timeout=100)
            exe = (job / "device").read_bytes()
            need(
                exe.startswith(b"\x7fELF") and exe.count(code) == 1,
                "missing linked kernel",
            )
            run([host, *FLAGS, "host.cpp", "-o", "host"], job, timeout=90)
            checks = {
                "text": sha(code),
                "cuda": sha(device),
                "host": sha(cpu),
                "cpu_binary": sha((job / "host").read_bytes()),
                "device_binary": sha(exe),
            }
            for suffix in ("device", "host"):
                (job / suffix).rename(output / f"{arm}.{suffix}")
            units[arm] = checks
    return {
        "arms": units,
        "nvcc": "12.8.93",
        "gcc": gcc,
        "cpu_flags": FLAGS,
        "host_harness": HARNESS,
        "runner": RUNNER,
        "device_executed": False,
    }


def host_frames(output, build, arm, packet):
    need(arm in cuda.ARMS, "unknown arm")
    binary = output / (arm + ".host")
    need(
        binary.is_file()
        and not binary.is_symlink()
        and sha(binary.read_bytes()) == build["arms"][arm]["cpu_binary"],
        "changed CPU worker",
    )
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        return run([str(binary)], Path(tmp), payload=packet, timeout=40)
