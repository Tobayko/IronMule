"""Lower both shapes at the checked Q8_0 specialization in an isolated build."""

from ironmule._experience_store import sha

from . import dream_dense_cpu as base
from . import dream_slab_ir as ir
from .dream_match import need


def one(text, needle, replacement):
    need(text.count(needle) == 1, "changed native scaffold")
    return text.replace(needle, replacement)


def module(index, programs):
    need(type(index) is int and index in (0, 1), "unknown projection")
    need(
        type(programs) is tuple
        and programs == ir.universe()
        and all(type(p) is ir.Plan for p in programs),
        "unknown factorial",
    )
    k, m, count = ir.SHAPES[index]
    name = f"im_slab{index}"
    prefix = one(base.PRELUDE, "K=64,M=8192", f"K={k},M={m}")
    prefix = one(prefix, "q[CAP],bias[CAP]", "q[CAP]")
    prefix = one(prefix, "wide_q[CAP],wide_bias[CAP]", "wide_q[CAP]")
    prefix = one(prefix, "different,nonfinite;", "different,nonfinite,signature,carry;")
    bodies = "\n".join(ir.emit(p) for p in programs)
    table = "static constexpr int N_PROGRAMS=" + str(len(programs)) + ";\n"
    table += (
        "static constexpr auto programs=std::array{"
        + ",".join("&" + p.name for p in programs)
        + "};\n"
    )
    probe = base.PROBE
    for target, new in (
        ("frames[4]", f"frames[{count}]"),
        ("records[4]", f"records[{count}]"),
        ("v.calls!=4", f"v.calls!={count}"),
        ("ready=mode<0?4:0", f"ready=mode<0?{count}:0"),
        ("return 4;", f"return {count};"),
        ("x.different,x.nonfinite};", "x.different,x.nonfinite,x.signature,x.carry};"),
        ("==13*sizeof(int64_t)", "==15*sizeof(int64_t)"),
        ("buf+=13", "buf+=15"),
        ("buf+t*13", "buf+t*15"),
    ):
        probe = one(probe, target, new)
    route = one(base.DISPATCH, "j>=0 && j<4", f"j>=0 && j<{count}")
    return (
        (prefix + bodies + "\n" + table + probe + "\n").replace("im_dense", name),
        route.replace("im_dense", name),
    )


def generate(raw, programs):
    need(
        type(raw) is bytes and sha(raw) == base.old.PIN, "different CPU implementation"
    )
    parts = [module(i, programs) for i in range(len(ir.SHAPES))]
    anchor = "bool llamafile_sgemm(const struct ggml_compute_params * params,"
    text = one(raw.decode(), anchor, "".join(s for s, _ in parts) + anchor)
    dispatch = "tinyBLAS_Q0_AVX<block_q8_0, block_q8_0, float> tb{"
    need(text.count(dispatch) == 1, "unknown Q8 activation")
    prefix, suffix = text.split(dispatch)
    call = "        tb.matmul(m, n);\n        return true;"
    need(call in suffix[:215], "wrong specialization")
    code = "".join(s for _, s in parts)
    return (prefix + dispatch + suffix.replace(call, code + call, 1)).encode()
