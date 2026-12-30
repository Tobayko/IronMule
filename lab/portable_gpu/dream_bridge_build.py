"""Generate two same-expert kernels and link a private four-stage executable."""

import json
import re
import shutil
import struct
import tempfile
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_expert_build as old
from .dream_match import need

cuda, run = old.cuda, old.run
KERNEL = "2d45a02191c19dbb68c2433a550353cec777f49548b62eb3cc99d4bc9a51e933"
RUNNER = "c4d96a27a0ce3164ea6e3e6eda0657c4f61703345e4d9b6c2dd7d8b4c77e5771"
QUANT = "57f9d28b6c41d98119b4ff54c5d2ebdfe827b8d8e580156ebdf2f233fa06172a"
MERGE = "c05a68615007e34ffbbd8a5f381a8f915c2cc0d38cd859351c8535ddb513c1d0"
BASE = "7f73c0ae9d949e8d543c68301a9aab6990ad72c143d647aa936ba5c411863d5e"


def dual(vec, bits):
    """Hoist only weight decoding. Retain the original dot and FP32 ordering."""
    need(bits in (4, 5) and sha(vec) == cuda.VEC, "vector source")
    fn = cuda.dot(vec.decode(), f"vec_dot_q{bits}_K_q8_1")
    start = fn.index("    const block_q")
    split = fn.index("    for (int i = 0; i < QR")
    pre = fn[start:split].removesuffix("#pragma unroll\n")
    inner = fn[split : fn.rindex("\n}")]
    need("bq8_1" not in pre and inner.count("bq8_1 +") == 1, "weight boundary")
    return f"""static __device__ __forceinline__ void dual{bits}(
    const void *vbq, const block_q8_1 *left, const block_q8_1 *right,
    int kbx, int iqs, float (&values)[2]) {{
{pre}
#pragma unroll
    for(int token=0;token<2;++token) {{
        const block_q8_1 *bq8_1=token==0?left:right;
#pragma unroll
{cuda.sub(inner, "return vec_dot", "values[token]+=vec_dot")}
    }}
}}
"""


def host_prelude(headers):
    vec = headers["src/ggml-cuda/vecdotq.cuh"].decode()
    base = (
        old.read("dream_match_host.cpp", old.prior.host.FIXTURE)
        .decode()
        .split("// INSERT_FUNCTIONS")[0]
    )
    base += """
#define __host__
#include <cmath>
constexpr int QR5_K=2;
struct alignas(4) block_q5_K { half2 dm; uint8_t scales[12], qh[32], qs[128]; };
"""
    for bits in (4, 5):
        fn = f"vec_dot_q{bits}_K_q8_1"
        helper = cuda.dot(vec, fn + "_impl_vmmq")
        if bits == 5:
            # CUDA treats the sign-extended word as a bit pattern.
            # Shifting a negative signed word left is undefined in C++17.
            for i in (0, 1):
                old_shift = f"((vh[{i}] >> i) << 4)"
                helper = cuda.sub(helper, old_shift, f"(uint32_t(vh[{i}] >> i) << 4)")
        base += helper + "\n" + cuda.dot(vec, fn) + "\n"
    unary = headers["src/ggml-cuda/unary.cuh"].decode()
    pos = unary.index("__device__ __forceinline__ float ggml_cuda_op_silu_single(")
    return base + unary[pos : unary.index("\n}", pos) + 2] + "\n"


def isolate(raw, marker):
    src = raw.decode()
    need(src.count(marker) == 1, "kernel boundary")
    pos = src.index(marker)
    return src[pos : src.index("\n}", pos) + 2] + "\n"


def sources(tree):
    stock, headers = old.trusted(tree)
    folder = tree / "ggml/src/ggml-cuda"
    vec = headers["src/ggml-cuda/vecdotq.cuh"]
    quant = old.prior.artifact(folder / "quantize.cu", QUANT)
    merge = old.prior.artifact(folder / "moe-weighted-reduction.cu", MERGE)
    unit = cuda.generate(stock, vec, "base").decode()
    a = unit.index("bool ggml_cuda_should_use_mmvq(")
    b = unit.index("\n}", a) + 2
    unit = unit[:a] + unit[b:]
    entry = unit[unit.index('extern "C" __global__ __launch_bounds__') :]
    need(entry.count("GGML_TYPE_Q4_K") == 2, "stock specialization")
    down = cuda.sub(
        entry.replace("GGML_TYPE_Q4_K", "GGML_TYPE_Q5_K"),
        "void im_probe(",
        "void im_stock5(",
    )
    down = cuda.sub(
        down, "constexpr bool has_fusion = true;", "constexpr bool has_fusion = false;"
    )
    device = (
        unit
        + down
        + isolate(
            quant,
            "__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)\nstatic __global__ void quantize_q8_1(",
        )
    )
    device += isolate(merge, "static __global__ void moe_weighted_reduction_f32(")
    both = (
        (dual(vec, 4) + dual(vec, 5)).encode()
        + old.read("dream_bridge_kernel.cuh", KERNEL)
        + old.read("dream_bridge_runner.cuh", RUNNER)
    )
    return (
        headers,
        b"#define IM_DEVICE 1\n" + device.encode() + both,
        b"#define IM_DEVICE 0\n" + host_prelude(headers).encode() + both,
    )


def sections(blob, exe):
    cuda.cuda_check._check_cubin(blob, 86)
    (table,) = struct.unpack_from("<Q", blob, 40)
    size, n, string_index = struct.unpack_from("<HHH", blob, 58)
    need(
        size == 64 and 0 < string_index < n and table + size * n <= len(blob),
        "section ranges",
    )
    rows = [struct.unpack_from("<IIQQQQ", blob, table + i * size) for i in range(n)]

    def data(i):
        start, length = rows[i][4:6]
        need(length and start + length <= len(blob), "section size")
        return blob[start : start + length]

    names = data(string_index)
    result = {}
    for i, row in enumerate(rows):
        start = row[0]
        name = names[start : names.index(b"\0", start)].decode()
        if not name.startswith(".text."):
            continue
        key = name[6:]
        if key.startswith("_Z"):
            (key,) = [
                k for k in ("quantize_q8_1", "moe_weighted_reduction_f32") if k in key
            ]
        code = data(i)
        need(key not in result and exe.count(code) == 1, "unbound device kernel")
        result[key] = {"text": sha(code), "bytes": len(code)}
    need(
        set(result)
        == {
            "im_probe",
            "im_stock5",
            "quantize_q8_1",
            "moe_weighted_reduction_f32",
            "im_pair4",
            "im_pair5",
        }
        and len({r["text"] for r in result.values()}) == 6
        and result["im_probe"]["text"] == BASE,
        "unexpected kernel set",
    )
    return result


FIRST = "6385b5cdf7dbb52774f36b1b6d6b4e84cb15ffc0c7b678a18be020ec2af880ae"
LOG = "476b2add2f371b9d6b76ed3e2f43e5d61148d81a54d8af1124d8b04a7facd9e1"


def resources(log):
    result = {}
    for key in ("im_pair4", "im_pair5"):
        pattern = rf"Function properties for {key}\n +(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\nptxas info +: Used (\d+) registers,"
        rows = re.findall(pattern, log.decode())
        need(len(rows) == 1, "missing or duplicate compiler record")
        result[key] = dict(
            zip(("stack", "stores", "loads", "registers"), map(int, rows[0]))
        )
    return result


def scalarize(device, feedback):
    """One bounded intervention, only for this known backend and measured build."""
    folder, manifest, log = feedback
    data = json.loads(old.prior.artifact(manifest, FIRST))
    observed = resources(old.prior.artifact(log, LOG))
    blob = (folder / "code.cubin").read_bytes()
    exe = (folder / "device").read_bytes()
    need(
        sha(blob) == data["cubin"]
        and sha(exe) == data["device"]
        and sha(device) == data["source"]
        and sections(blob, exe) == data["kernels"]
        and all(
            r["stack"] and not r["stores"] and not r["loads"] for r in observed.values()
        ),
        "unbound stack diagnosis",
    )
    return cuda.sub(
        device.decode(),
        "if(l<2)store83<up>(out,t,s,peer,r,l,a[l],g[l]);",
        "if(l==0)store83<up>(out,t,s,peer,r,0,a[0],g[0]);\n    if(l==1)store83<up>(out,t,s,peer,r,1,a[1],g[1]);",
    ).encode()


def build(tree, include, output, *, feedback=None):
    headers, device, host = sources(tree)
    if feedback is not None:
        device = scalarize(device, feedback)
    compiler, cpp = shutil.which("nvcc"), shutil.which("g++")
    need(
        output.is_absolute()
        and compiler
        and cpp
        and (include / "cublas_v2.h").is_file(),
        "trusted compiler paths",
    )
    output.mkdir(mode=0o700, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        job = Path(temp)
        for k, raw in headers.items():
            dest = job / k
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
        need(b"V12.8.93" in run([compiler, "--version"], job), "CUDA compiler")
        src = "src/ggml-cuda/bridge.cu"
        (job / src).write_bytes(device)
        (job / "host.cpp").write_bytes(host)
        args = [compiler, *cuda.FLAGS, "-I" + str(include.resolve()), src]
        run([*args, "--cubin", "-Xptxas=-v", "-o", "code.cubin"], job, timeout=100)
        run([*args, "--compress-mode=none", "-o", "device"], job, timeout=100)
        exe = (job / "device").read_bytes()
        code = (job / "code.cubin").read_bytes()
        proof = sections(code, exe)
        run([cpp, *old.FLAGS, "host.cpp", "-o", "host"], job, timeout=90)
        for name in ("code.cubin", "device", "host"):
            (job / name).rename(output / name)
        return {
            "source": sha(device),
            "host_source": sha(host),
            "host": sha((output / "host").read_bytes()),
            "device": sha(exe),
            "cubin": sha(code),
            "kernels": proof,
            "host_flags": old.FLAGS,
            "cuda_flags": list(cuda.FLAGS),
            "nvcc": "12.8.93",
            "gcc": run([cpp, "-dumpfullversion"], job).decode().strip(),
            "gpu_executed": False,
        }


def instrument(tree, folder):
    """Count paired / unpaired weight-vector visits inside the host k loops."""
    _, _, host = sources(tree)
    need(
        sha(host) == "8e1e03660384f7859d79741cc895cbe08c18fdf22794ca4a84424e4c84517122",
        "host source",
    )
    src = "static unsigned visits83[2][2][8][9];\n" + host.decode()
    for line in ("const int pos=offset+t*n+k;", "const int pos=offset+i*n+k;"):
        src = cuda.sub(
            src, line, line + "\n            ++visits83[up?0:1][t][slot][peer+1];"
        )
    src = cuda.sub(
        src,
        "dest.output();",
        """dest.output();
        check(std::fwrite(visits83,sizeof(visits83),1,stdout)==1);
        std::memset(visits83,0,sizeof(visits83));""",
    )
    folder.mkdir(mode=0o700, exist_ok=False)
    (folder / "audit.cpp").write_text(src)
    run(
        [shutil.which("g++"), *old.FLAGS, "audit.cpp", "-o", "audit"],
        folder,
        timeout=90,
    )
    return {
        "source": sha(src.encode()),
        "binary": sha((folder / "audit").read_bytes()),
        "host": sha(host),
        "flags": old.FLAGS,
    }
