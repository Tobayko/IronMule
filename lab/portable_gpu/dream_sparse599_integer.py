"""Lower a validated reduction DAG to a shared CUDA / CPU arithmetic body."""

from ironmule import expert_dot_program as dot
from ironmule import expert_warp_packets as warp

from .dream_match import need

COMPONENTS = "xyzw"


def _nodes(code):
    result = []
    left = ["a." + k for k in COMPONENTS] + ["b." + k for k in COMPONENTS]
    right = ["c." + k for k in COMPONENTS] + ["d." + k for k in COMPONENTS]
    for i, (op, a, b) in enumerate(code):
        if op == dot.ADD:
            expression = f"t{a}+t{b}"
        else:
            acc = "0" if b == dot.ZERO else f"t{b}"
            expression = f"dp@K@(({left[a]} >> shift) & 0x0f0f0f0fu, {right[a]}, {acc})"
        result.append(f"    const int t{i}={expression};")
    result.append(f"    const int total=t{len(code) - 1};")
    return "\n".join(result)


def core(program):
    need(type(program) is warp.Program, "unverified integer program")
    body = r"""
template<int g>
IM599_FN float update@K@(uint4 h, uint4 a, uint4 b, uint4 c, uint4 d, unsigned ds, float sum) {
    static_assert(g>=0 && g<8, "bad reduction");
    constexpr unsigned shift=4u*(g%2);
    constexpr unsigned field=8u*(g%4);
    const unsigned s=h.y >> field;
    const unsigned m=h.z >> field;
    const unsigned tail=h.w >> field;
    const unsigned scale=g<4 ? (s & 63u) : (((s >> 2) & 48u) | (tail & 15u));
    const unsigned bias=g<4 ? (m & 63u) : (((m >> 2) & 48u) | ((tail >> 4) & 15u));
    const float2 dm=scale@K@(h.x,scale,bias);
    const float2 meta=pair@K@(ds);
@NODES@
    const float product=__fmul_rn(dm.x,meta.x);
    sum=__fmaf_rn(product,static_cast<float>(total),sum);
    return __fmaf_rn(dm.y,meta.y,sum);
}
"""
    value = body.replace("@NODES@", _nodes(program.reduction.code)).replace(
        "@K@", "599_" + program.key
    )
    need(
        value.count("=dp599_") == 8
        and value.count("__fmaf_rn(") == 2
        and value.count("__fmul_rn(") == 1
        and "@" not in value,
        "bad numerical lowering",
    )
    return value


def arithmetic(program):
    """Bit-exact half metadata products precede two ordered FP32 updates."""
    need(type(program) is warp.Program, "unverified projection")
    prefix = r"""
IM599_FN int dp@K@(unsigned packed, unsigned data, int prior) {
    int answer;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(answer) : "r"(packed), "r"(data), "r"(prior));
    return answer;
}
IM599_FN half2 unpack@K@(unsigned p) {
    return __halves2half2(__ushort_as_half(static_cast<unsigned short>(p)),
                         __ushort_as_half(static_cast<unsigned short>(p >> 16)));
}
IM599_FN float2 scale@K@(unsigned p, unsigned scale, unsigned bias) {
    const half2 dm=unpack@K@(p)*make_half2(1.0f,-1.0f);
    return __half22float2(dm*make_half2(scale,bias));
}
IM599_FN float2 pair@K@(unsigned p) {
    return __half22float2(unpack@K@(p));
}
"""
    return prefix.replace("@K@", "599_" + program.key) + core(program)


def _step(g, planes):
    start = g // 4 * 9
    first = start + 1 + 2 * (g % 4)
    selector = COMPONENTS[g % 4]
    lines = [
        "        {",
        f"            const unsigned ds=__shfl_sync(0xffffffffu,source.{selector},{start});",
        f"            const uint4 c=broadcast@K@<{first}>(source);",
        f"            const uint4 d=broadcast@K@<{first + 1}>(source);",
    ]
    for i in range(planes):
        lines.append(
            f"            sum{i}=update@K@<{g}>(h{i},a{i},b{i},c,d,ds,sum{i});"
        )
    return "\n".join([*lines, "        }"])


def iteration(program):
    need(type(program) is warp.Program, "unverified projection")
    lines = [
        f"    const uint4 h{i}=pull@K@(slab,head@K@(r{i}));"
        for i in range(program.planes)
    ]
    for j in range(4):
        lines.append("    {")
        for i in range(program.planes):
            for k, letter in enumerate("ab"):
                lines.append(
                    f"        const uint4 {letter}{i}=pull@K@(slab,pos@K@(r{i},{2 * j + k}));"
                )
        lines.extend(
            [_step(2 * j, program.planes), _step(2 * j + 1, program.planes), "    }"]
        )
    return "\n".join(lines).replace("@K@", "599_" + program.key)
