"""Extract the pinned MMA writer for an isolated address and operand diagnostic."""

from pathlib import Path

from ironmule._experience_store import sha

from . import layout_lab
from .dream_match import need

PINS = {
    "mma.cuh": "f99e42aa30a62668271d601722467d5d7df8caf0d448a2bfbb77c8d18eb1564d",
    "mmq.cuh": "eb43a3d506bc6a90cd33357c27b493ef704308fe082c4948ed940ca7f8c29c89",
    "mmq-config-ampere.cuh": "6de9336a6c2f65c0ad83cbe9303dcd03e8cbb6185d15346133a31421000f6408",
}
HEADER = Path(__file__).with_suffix(".cuh")
PIN = "a9a9f5ff985b9a76b35d049c2337dfd68a822a69f1c9a076909ec71bfb239889"
HOST = b"""
#define IM185_HOST
#define __device__
#define __forceinline__ inline
#define NO_DEVICE_CODE __builtin_trap()
#define GGML_UNUSED(x) (void)(x)
#define GGML_UNUSED_VARS(...) ((void)0)
static struct { int x,y; } threadIdx;
enum ggml_type { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_NVFP4 };
enum ggml_prec { GGML_PREC_Q8 };
enum ggml_glu_op { GGML_GLU_OP_SWIGLU };
constexpr int GGML_CUDA_MMQ_FUSION_ROWS = 8;
constexpr int ggml_cuda_mmq_get_rows_per_warp(ggml_type, int J, bool, ggml_prec) {
    return J >= 48 && J % 16 == 0 ? 32 : 16;
}
template<int I_, int J_, class T> struct tile {
    static constexpr int I=I_, J=J_;
"""
ENTRIES = {
    f"im185_q{4 if fused else 5}_j{width}": (width, fused)
    for width in (8, 16)
    for fused in (True, False)
}


def generate(files, header, *, host):
    need(
        type(host) is bool
        and sha(header) == PIN
        and {k: sha(v) for k, v in files.items()} == PINS,
        "changed writeback source",
    )
    writer = b"".join(files["mmq.cuh"].splitlines(True)[510:583])
    # Preserve both complete indexing expressions. Only the sink and numeric
    # GLU call change. This specialization is never installed in the backend.
    need(writer.count(b"dst[ids_dst[j]*stride + i] = ") == 2, "store count")
    for start, replacement in (
        (b"ggml_cuda_mmq_write_back_mma", b"im185_write"),
        (b"float * __restrict__ dst,", b"im185_sink dst,"),
        (b"ggml_cuda_op_glu_single(", b"im185_pair("),
    ):
        need(writer.count(start) == 1, "ambiguous instrumentation")
        writer = writer.replace(start, replacement)
    shared = header.replace(b"// INSERT_WRITEBACK", writer)
    if host:
        lanes = b"".join(files["mma.cuh"].splitlines(True)[226:271])
        return HOST + lanes + b"};\n" + shared
    unit = b'#include "common.cuh"\n#include "mmq.cuh"\n' + shared
    for name, (width, fused) in ENTRIES.items():
        unit += f"""
extern "C" __global__ void {name}(const int *table, const int *ids,
                                    float *cells, unsigned *counts) {{
    im185_probe<{width},{str(fused).lower()}>(table, ids, cells, counts);
}}
""".encode()
    return unit


def sources(tree, *, host=False):
    headers = layout_lab._headers(tree)
    files = {k: headers["src/ggml-cuda/" + k] for k in PINS}
    return generate(files, HEADER.read_bytes(), host=host)
