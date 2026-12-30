"""Generate private SM86 paired kernels. No backend installation or provider code.

The descriptor, output stride, grid and expert never change. Whole thread
blocks may choose an eight-column MMQ for a short live interval within J16.
"""

from ironmule._experience_store import sha

from . import profile_live_pair_build as harness
from . import profile_live_routes as routes
from . import profile_live_y as live
from . import profile_pair as pair
from . import profile_y_copy as bounded
from .dream_match import need

MODES = ("masked16", "masked8", "async16", "async8")
BASE = harness.pair.MODE
once = pair.profile_mmq._once
SYMBOL = pair.SYMBOL.replace("12im_fixed_mmq", "12im_width_mmq")
_T = "template <ggml_type type, int J, bool fallback, bool fixup, ggml_prec prec_src1, bool has_fusion>"
_DECL = "struct mmq_args {"
_GUARD = (
    bounded._GUARD.replace("J == 8", "(J == 8 || J == 16)")
    + """
    static_assert(I == 128 && qk == 256 && blocks_per_iter == 1 && ne_block == 128,
                  "unsupported fused projection");
"""
)
_MASKED = """            const int v = threadIdx.y * warp_size + threadIdx.x;
            if (v < 9 * J) {
                const int4 * src = reinterpret_cast<const int4 *>(by0);
                int4 * stage = reinterpret_cast<int4 *>(tile_y);
                stage[v] = v < 9 * tile_y_j_sup ? src[v] : make_int4(0,0,0,0);
            }"""
_CALL = """im_width_tile<GGML_TYPE_Q4_K, WIDTH, false, false, GGML_PREC_Q8, true>(
        x, gate, offset_x, y + offset_y, im_dst, dst + row, nullptr,
        nullptr, op, limit, nullptr, nullptr, row_stride, 2384, 512,
        512 - row - 1, live, 0, row_stride);"""


def helper(stock, asynchronous):
    start = stock.index(_T)
    end = stock.index("\n}\n", start) + 3
    text = once(stock[start:end], "void mul_mat_q_process_tile(", "void im_width_tile(")
    text = once(
        text, "    for (int kb0 = kb0_start;", _GUARD + "    for (int kb0 = kb0_start;"
    )
    text = once(
        text,
        "extern __shared__ int data_mul_mat_q[];\n    int * tile_y = data_mul_mat_q + J;",
        "extern __shared__ __align__(16) int im_stage_data[];\n    int * tile_y = im_stage_data + J;",
    )
    copy = live._COPY.replace(
        "if (l < J * MMQ_TILE_Y_K) { tile_y[l] = by0[l]; }", "tile_y[l] = by0[l];"
    )
    need(
        text.count(copy) == 2 and text.count(live._BARRIER) == 4,
        "copy or synchronization changed",
    )
    if asynchronous:
        text = once(text, live._LOAD + "\n", "").replace(
            copy, live._ASYNC.replace("v < 72", "v < 9 * J")
        )
        for index in ("0", "MMQ_TILE_NE_K"):
            marker = (
                live._BARRIER + f"\n\n        vec_dot(tile_x, tile_y, sum, {index});"
            )
            load = live._LOAD + "\n" if index == "0" else ""
            text = once(text, marker, load + live._WAIT + "\n" + marker)
    else:
        text = text.replace(copy, _MASKED)
    return text


def wrapper(parent, offset, narrow):
    kernel = parent[offset : parent.index(_DECL)]
    kernel = once(kernel, "void im_fixed_mmq(", "void im_width_mmq(")
    original = _CALL.replace("im_width_tile", "mul_mat_q_process_tile").replace(
        "WIDTH", "J"
    )
    body = _CALL.replace("WIDTH", "16")
    if narrow:
        body = (
            "if (live <= 8) {\n        "
            + _CALL.replace("WIDTH", "8")
            + "\n        return;\n    }\n    "
            + body
        )
    return once(kernel, original, body)


def launch():
    guard = once(pair._launch(), "im_fixed_mmq<16>", "im_width_mmq<16>")
    anchor = "args.type_x == GGML_TYPE_Q4_K && args.J_best == 16 &&"
    strides = once(routes._EXTRA, "args.ncols_dst <= 880", "args.ncols_dst == 2384")
    return once(
        guard,
        anchor,
        anchor
        + "\n                    "
        + strides
        + "args.y && reinterpret_cast<uintptr_t>(args.y) % 16 == 0 &&",
    )


def generate(stock, mode):
    need(mode in MODES, "unknown width mode")
    parent = pair.generate(stock).decode()
    base = stock.decode()
    offset = base.index(_DECL)
    kern = wrapper(parent, offset, mode.endswith("8"))
    new = helper(base, mode.startswith("async")) + "\n" + kern
    guard = launch()
    original = parent[offset : parent.index(_DECL)]
    text = once(once(parent, original, new), pair._launch(), guard)
    need(
        once(once(text, guard, ""), new, "") == base
        and text.count("im_width_mmq") == 2
        and text.count("im_width_tile") == 2 + int(mode.endswith("8")),
        "unscoped edit",
    )
    return text.encode()


def program(mode):
    need(mode in MODES, "unknown test arm")
    program = harness.program(BASE)
    need(
        sha(program)
        == "e86fd9ec163b743b4b5bcebb3cf89e0ae9dcccc8fdb9233b6975f954fdd1dad3",
        "different host probe",
    )
    text = once(program.decode(), "im_fixed_mmq<16>", "im_width_mmq<16>")
    return once(
        text, f"{harness.TAGS[BASE]}u", f"{0x57393000 + MODES.index(mode)}u"
    ).encode()


def combined(stock, mode):
    """Add the new pair kernel while retaining the complete frozen J8 header."""
    from . import profile_live_binding as binding

    old = binding.combined(stock)
    start = stock.index(_DECL.encode())
    before = pair.generate(stock)
    after = generate(stock, mode)

    def fragment(src):
        return src[start : src.index(_DECL.encode())].decode()

    text = once(old.decode(), fragment(before), fragment(after))
    text = once(text, pair._launch(), launch())
    restored = once(once(text, fragment(after), ""), launch(), "")
    need(sha(restored.encode()) == binding.J8_HEADER, "J8 changed")
    return text.encode()
