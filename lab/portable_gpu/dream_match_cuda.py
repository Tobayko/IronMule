"""Generate an isolated Q4_K MoE decode ablation from the pinned CUDA sources."""

import re
import shutil
import struct
import tempfile
from pathlib import Path

from ironmule._experience_store import sha

from . import cuda_check, layout_lab
from .dream_match import need

SOURCE = "94aedf27f799cf3278844bea52a50bd4291706cff881b3001786f12165c336ad"
VEC = "5e6882fe30b86f2f1ba294542ec88866c962e8f90500d4e035882eff3942f975"
HEADERS = "b35eb8803be3b1dd7d3c1871ed14d553e36e6f4ed9dd0a5e3b6a89414efd6bae"
ARMS = ("base", "reuse", "unroll", "both")
FLAGS = layout_lab.SERVICE_FLAGS


def sub(s, old, new):
    need(s.count(old) == 1, "ambiguous CUDA rewrite")
    return s.replace(old, new)


def dot(src, name):
    start = src.index("static __device__ __forceinline__ float " + name + "(")
    return src[start : src.index("\n}", start) + 2]


def fragment(vec):
    # Move the signed Q8 sum, scale and four Q8 words together. They
    # depend on lane, token and K block, never on row or gate weights.
    impl = dot(vec, "vec_dot_q4_K_q8_1_impl_vmmq")
    raw = dot(vec, "vec_dot_q4_K_q8_1")
    (total,) = [line for line in impl.splitlines() if "const int dot2 =" in line]
    fold = sub(impl, total, "        const int dot2 = sums[i];")
    fold = sub(fold, "d8) {", "d8, const int * sums) {")
    fold = sub(fold, "vec_dot_q4_K_q8_1_impl_vmmq", "im_fold_impl")
    decl = raw[raw.index("    int    u[") : raw.index("    // iqs")]
    (offset,) = [line for line in raw.splitlines() if "const int bq8_offset =" in line]
    loop = raw[raw.index("    for (int i = 0;") : raw.index("    return vec_dot")]
    prefix = (
        decl
        + "    int sums[QR4_K];\n"
        + offset
        + "\n#pragma unroll\n"
        + sub(
            loop,
            "        u[2*i+1] = q8[4];",
            "        u[2*i+1] = q8[4];\n" + total.replace("const int dot2", "sums[i]"),
        )
    )
    updated = sub(sub(raw, decl, ""), loop, "")
    updated = sub(updated, "vec_dot_q4_K_q8_1(", "im_fold_dot(")
    updated = sub(
        updated,
        "const block_q8_1 * __restrict__ bq8_1,",
        "const int *u, const float *d8, const int *sums,",
    )
    updated = sub(updated, "vec_dot_q4_K_q8_1_impl_vmmq", "im_fold_impl")
    updated = sub(updated, "bq4_K->dm, d8);", "bq4_K->dm, d8, sums);")
    return fold + "\n" + updated + "\n", prefix


def generate(stock, vec, arm):
    need(
        sha(stock) == SOURCE and sha(vec) == VEC and arm in ARMS,
        "unrecognized MoE inputs",
    )
    src = stock.decode()
    head, marker, tail = src.partition("// Dedicated MoE multi-token kernel.")
    need(marker and marker not in tail, "kernel boundary")
    entry = tail[tail.index("__launch_bounds__") : tail.index("\n}") + 2]
    entry = sub(
        entry,
        "get_mmvq_mmid_max_batch_for_device<type>",
        "get_mmvq_mmid_max_batch_for_device<GGML_TYPE_Q4_K>",
    )
    entry = 'extern "C" __global__ ' + sub(
        entry, "static __global__ void mul_mat_vec_q_moe(", "void im_probe("
    )
    entry = sub(
        entry,
        "ids_stride) {",
        """ids_stride) {
    constexpr ggml_type type = GGML_TYPE_Q4_K;
    constexpr int c_rows_per_block = 2;
    constexpr bool has_fusion = true;""",
    )
    if arm in ("reuse", "both"):
        code, prefix = fragment(vec.decode())
        head += code
        entry = sub(
            entry,
            "    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);",
            "",
        )
        entry = sub(
            entry,
            "\n#pragma unroll\n        for (int i = 0; i < c_rows_per_block;",
            "\n"
            + prefix.replace("iqs", "kqs").replace("bq8_1 +", "(&y[kby]) +")
            + "#pragma unroll\n        for (int i = 0; i < c_rows_per_block;",
        )
        for matrix in ("vx", "vgate"):
            entry = sub(
                entry,
                f"vec_dot_q_cuda({matrix}, &y[kby],",
                f"im_fold_dot({matrix}, u, d8, sums,",
            )
    if arm in ("unroll", "both"):
        entry = sub(entry, "    for (int kbx =", "#pragma unroll 2\n    for (int kbx =")
    return (head + entry + "\n").encode()


def device_text(cubin):
    cuda_check._check_cubin(cubin, 86)
    (table,) = struct.unpack_from("<Q", cubin, 40)
    size, n, strings = struct.unpack_from("<HHH", cubin, 58)
    need(size == 64 and 0 < strings < n and table + n * size <= len(cubin), "ELF")

    def section(i):
        start, length = struct.unpack_from("<QQ", cubin, table + i * size + 24)
        need(length and start + length <= len(cubin), "ELF range")
        return cubin[start : start + length]

    names = section(strings)
    code = []
    for i in range(n):
        (start,) = struct.unpack_from("<I", cubin, table + i * size)
        name = names[start : names.index(b"\0", start)]
        if name.startswith(b".text."):
            need(name == b".text.im_probe", "unrecognized device code")
            code.append(section(i))
    need(len(code) == 1, "kernel count")
    return code[0]


def build(tree, include, output):
    """No linking, loading, driver calls or inference. Use a trusted CUDA SDK."""
    compiler = shutil.which("nvcc")
    need(
        compiler
        and layout_lab.HEADERS == HEADERS
        and (include / "cublas_v2.h").is_file(),
        "toolchain",
    )
    path = tree / "ggml/src/ggml-cuda/mmvq.cu"
    need(
        not path.is_symlink() and path.is_file() and path.stat().st_size <= 1 << 20,
        "source",
    )
    stock = path.read_bytes()
    headers = layout_lab._headers(tree)
    vec = headers["src/ggml-cuda/vecdotq.cuh"]
    output.mkdir(mode=0o700, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        job = Path(temp).absolute()
        for name, value in headers.items():
            dest = job / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(value)
        version = layout_lab._run([compiler, "--version"], job).decode()
        release = re.search(r"release ([0-9.]+), V([0-9.]+)", version).group(2)
        units = {}
        for arm in ARMS:
            unit = generate(stock, vec, arm)
            file = "src/ggml-cuda/probe.cu"
            (job / file).write_bytes(unit)
            args = [compiler, *FLAGS, "-I" + str(include.resolve()), file]
            layout_lab._run(
                [*args, "--cubin", "-Xptxas=-v", "-o", "probe.cubin"], job, timeout=120
            )
            cubin = (job / "probe.cubin").read_bytes()
            text = device_text(cubin)
            for ext, body in (("cu", unit), ("cubin", cubin)):
                (output / (arm + "." + ext)).write_bytes(body)
            units[arm] = {
                "source": sha(unit),
                "cubin": sha(cubin),
                "text": sha(text),
                "bytes": len(text),
            }
    return {
        "nvcc": release,
        "arch": "sm_86",
        "headers": HEADERS,
        "source": SOURCE,
        "vec": VEC,
        "flags": list(FLAGS),
        "units": units,
        "executed": False,
        "qualifies": False,
    }
