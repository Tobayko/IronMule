"""Generate an isolated CUDA unit and a CPU lane simulation from the same GGML bodies."""

from pathlib import Path

from ironmule._experience_store import sha

from .dream_match import need

PINS = {
    "quantize.cu": "57f9d28b6c41d98119b4ff54c5d2ebdfe827b8d8e580156ebdf2f233fa06172a",
    "mmq.cuh": "eb43a3d506bc6a90cd33357c27b493ef704308fe082c4948ed940ca7f8c29c89",
    "quantize.cuh": "d51deabea864d217c65d3741f4dd5ffe7df787a7b1be1bca585871337fe97f2a",
}
ENTRIES = ("im_scatter", "im_indexed", "im_few_store")
# At this maximum the inverse is exactly 2**128. Its successor has a finite inverse.
LIMIT = "0x1.fcp-122f"

CUDA = r"""
typedef long long int64_t;
typedef int int32_t;
typedef signed char int8_t;
typedef unsigned int half2;
typedef unsigned short half;
__device__ __forceinline__ half2 make_half2(float d,float s) {
    unsigned short a,b;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(a) : "f"(d));
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(b) : "f"(s));
    return (unsigned)a | ((unsigned)b<<16);
}
template<class T> __device__ __forceinline__ T ggml_cuda_shfl_xor(T v,int delta,int width) {
    return __shfl_xor_sync(0xffffffffu,v,delta,width);
}
"""

COMMON = r"""
#define WARP_SIZE 32
constexpr int QK8_1=32;
#define ggml_cuda_pdl_sync() ((void)0)
#define GGML_UNUSED(x) ((void)(x))
template<int N> __device__ __forceinline__ float warp_reduce_max(float x) {
    static_assert(N==8,"DS4");
    for(int k=4;k>0;k>>=1) x=fmaxf(x,ggml_cuda_shfl_xor(x,k,32));
    return x;
}
template<int N> __device__ __forceinline__ float warp_reduce_sum(float x) {
    static_assert(N==8,"DS4");
    for(int k=4;k>0;k>>=1) x+=ggml_cuda_shfl_xor(x,k,32);
    return x;
}
"""


def guarded(src):
    """Select the smallest power-of-two lift into the normal finite-inverse domain."""
    # Lift the smallest positive binary32 (2**-149) past 127 * 2**-128.
    lift = next(i for i in range(128) if 2.0 ** (i - 149) > float.fromhex(LIMIT[:-1]))
    needle = "    const float d_inv = 127.0f / amax;"
    last = "    const float d = 1.0f / d_inv;"
    need(src.count(needle) == src.count(last) == 1, "reciprocal boundary")
    start = src.index(needle)
    end = src.index(last, start) + len(last)
    before = src[start:end]
    need(
        before.count("roundf(xi.") == 4 and before.count("char4 q;") == 1,
        "conversion boundary",
    )
    normal = before.replace("    char4 q;\n", "").replace(last, "    d = 1.0f / d_inv;")
    lifted = normal.replace(" / amax;", f" / (amax * 0x1p{lift}f);")
    for x in "xyzw":
        lifted = lifted.replace(f"xi.{x}*d_inv", f"(xi.{x} * 0x1p{lift}f)*d_inv")
    lifted = lifted.replace("d = 1.0f / d_inv;", f"d = (1.0f / d_inv) * 0x1p-{lift}f;")

    def indent(code):
        return "\n".join("    " + s for s in code.splitlines())

    guard = f"""    char4 q;
    float d;
    if (amax == 0.0f) {{
        q = make_char4(0,0,0,0);
        d = 0.0f;
    }} else if (amax <= {LIMIT}) {{
{indent(lifted)}
    }} else {{
{indent(normal)}
    }}"""
    return src[:start] + guard + src[end:]


def generate(raw):
    need(all(sha(raw[k]) == v for k, v in PINS.items()), "unbound GGML")
    src = raw["quantize.cu"].decode()
    hdr = raw["mmq.cuh"].decode()
    need("MMQ_FEW_NCOLS     = 8;" in raw["quantize.cuh"].decode(), "interleave")
    layout = hdr[
        hdr.index("enum mmq_q8_1_ds_layout {") : hdr.index(
            "// this struct is used for fp4"
        )
    ]
    layout = layout.replace("static constexpr int QK_FP4_MMQ = 2*QK8_1_MMQ;\n", "")
    body = (
        COMMON + layout + '\nstatic_assert(sizeof(block_q8_1_mmq)==144,"DS4 layout");\n'
    )

    def extract(key):
        start = src.index(key)
        return guarded(src[start : src.index("\n}", start) + 2])

    main = extract("void quantize_mmq_q8_1(")
    for name, value in zip(ENTRIES[:2], ("true", "false"), strict=True):
        expr = main.replace("quantize_mmq_q8_1(", name + "(").replace(
            ") {",
            ") {\n    constexpr bool scatter="
            + value
            + ";\n    constexpr auto ds_layout=MMQ_Q8_1_DS_LAYOUT_DS4;",
            1,
        )
        body += '\nextern "C" __global__ ' + expr + "\n"
    body += (
        "\ntemplate<mmq_q8_1_ds_layout ds_layout>\nstatic __device__ __forceinline__ "
        + extract("void quantize_mmq_few_store(")
    )
    body += r"""
extern "C" __global__ void im_few_store(const float4 *input,int4 *out) {
    const int t=threadIdx.x;
    quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4>(input[blockIdx.x*64+t],out,4*t,blockIdx.x);
}
"""
    harness = Path(__file__).with_suffix(".cpp").read_text()
    need(harness.count("// INSERT_DS4") == 1, "missing body")
    return (CUDA + body).encode(), harness.replace("// INSERT_DS4", body).encode()
