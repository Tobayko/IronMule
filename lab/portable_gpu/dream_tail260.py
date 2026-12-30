"""Lower the derived right-anchored route to a single, offline-only SM86 kernel."""

from ironmule import expert_layout
from ironmule._experience_store import sha

from . import dream_expert110_cuda as compact
from . import dream_tail259 as solver
from . import profile_live_routes as routed
from .dream_match import need

once = compact.once
SYMBOL = compact.fixed.SYMBOL.replace("12im_fixed_mmq", "15im_paired260_q4")
MARKER = "IRONMULE_V260_OFFLINE"


def _exact(ops):
    return (
        type(ops) is dict
        and all(type(k) is str and type(v) is int for k, v in ops.items())
        and ops == solver.lower()
    )


def program(ops):
    """Emit the same block ownership and vector expressions for CUDA and the C++ oracle."""
    need(
        _exact(ops) and solver.WIDTH == 8 and ops["group"] == 2,
        "unknown lowering",
    )
    return f"""struct im259_work {{ int expert, low, high; }};

// The last record named by an expert holds the end even when that
// record is empty. A complete preceding tile contains seam (low-1)/8.
IM259_FN im259_work im259_pick(const ggml_cuda_mm_id_tile_spec *spec, int jt, int slots) {{
    const im259_work empty = {{-1, 0, 0}};
    if (slots < 16 || slots > 2048 || slots % 8 || jt < 0 || jt >= slots/8 + 256) return empty;
    const auto t = spec[jt];
    if (t.expert < 0 || t.expert >= 256 || t.col_low < 0 || t.col_high > slots ||
        t.col_low >= t.col_high || t.col_high - t.col_low > 8) return empty;
    const int terminal = spec[slots/8 + t.expert].col_high;
    if (terminal < t.col_high || terminal > slots ||
        ((terminal - 1 - t.col_low) & {ops["mask"]})) return empty;
    int start = t.col_low;
    if (start >= 8) {{
        const auto prev = spec[(start - 1) / 8];
        if (prev.expert == t.expert && prev.col_low == start - 8 && prev.col_high == start)
            start -= 8;
    }}
    return {{t.expert, start, t.col_high}};
}}

IM259_FN int im259_word(int slots, int base, int k, int v, int valid) {{
    return (slots * k + base) * 36 + (valid ? 4*v : 0);
}}

IM259_FN int im259_weight(int expert, int row) {{
    return (expert * 512 + row) * 8;
}}
"""


def _load(ops, part):
    """One asynchronous Y transfer per half-block, then consume one or two J8 fragments."""
    width = ops["columns"]
    vectors = width * ops["vectors_per_column"]
    half = "0" if part == 0 else "MMQ_TILE_NE_K"
    out = [
        f"""        {{
            const int v = threadIdx.y * warp_size + threadIdx.x;
            if (v < (paired ? {2 * vectors} : {vectors})) {{
                const int valid = v < {ops["vectors_per_column"]} * tile_y_j_sup;
                const int * src = y + im259_word(ncols_y, 0, 2*kb0 + {part}, v, valid);
                int * target = tile_y + 4*v;
{compact._ASYNC}
            }}
            asm volatile("cp.async.commit_group;" ::: "memory");"""
    ]
    if part == 0:
        out.append(
            "            load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);"
        )
    out.append('            asm volatile("cp.async.wait_group 0;" ::: "memory");')
    out.append("            __syncthreads();")
    for fragment in range(ops["group"]):
        var = "sum" if not fragment else f"sum{fragment}"
        guard = "if (paired) " if fragment else ""
        out.append(
            f"            {guard}vec_dot(tile_x, tile_y + {fragment * vectors * 4}, {var}, {half});"
        )
    out.extend(("            __syncthreads();", "        }"))
    return "\n".join(out)


def helper(stock, ops):
    start = stock.index(
        compact._TILE
        + "\nstatic __device__ __forceinline__ void mul_mat_q_process_tile("
    )
    original = stock[start : stock.index("\n}\n", start) + 3]
    begin = original.index("    for (int kb0 = kb0_start;")
    body = original[:begin]
    body = once(body, "mul_mat_q_process_tile", "im259_process")
    body = once(
        body,
        "extern __shared__ int data_mul_mat_q[];\n    int * tile_y = data_mul_mat_q + J;",
        "extern __shared__ __align__(16) int im259_stage[];\n    int * tile_y = im259_stage + 2*J;",
    )
    body = once(
        body,
        "tile_y + GGML_PAD(J*MMQ_TILE_Y_K, nwarps*warp_size)",
        "tile_y + 2*J*MMQ_TILE_Y_K",
    )
    body += compact.bounded._GUARD
    body += """
    static_assert(I == 128 && qk == 256 && blocks_per_iter == 1 && ne_block == 128, "unexpected X tile");
    const bool paired = tile_y_j_sup > J;
    float sum1[J*I/(nwarps*warp_size)] = {0.0f};
    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
"""
    body += "\n".join(_load(ops, p) for p in (0, 1))
    body += "\n    }\n"
    write = next(
        v
        for v in original.splitlines()
        if v.startswith("        write_back(sum, ids_dst, dst,")
    )
    for j in range(ops["group"]):
        line = write.strip().replace(
            "tile_y_j_sup", "min(tile_y_j_sup, J)" if j == 0 else "tile_y_j_sup - J"
        )
        if j:
            line = "if (paired) " + once(line, "sum, ids_dst,", "sum1, ids_dst + J,")
        body += "    " + line + "\n"
    return body + "}\n"


def entry():
    text = compact.fixed._KERNEL
    text = once(text, "im_fixed_mmq", "im_paired260_q4")
    text = once(
        text,
        "    const auto tile = specs[blockIdx.x];",
        "    const auto tile = im259_pick(specs, blockIdx.x, ncols);",
    )
    text = once(text, "tile.col_low == tile.col_high", "tile.expert < 0")
    text = once(
        text,
        "extern __shared__ int im_dst[];",
        "extern __shared__ __align__(16) int im_dst[];",
    )
    text = once(
        text, "(tile.expert * 512 + row) * row_stride", "im259_weight(tile.expert, row)"
    )
    text = once(text, "mul_mat_q_process_tile", "im259_process")
    text = text.replace("tile.col_low", "tile.low").replace(
        "tile.col_high", "tile.high"
    )
    return text


def dispatch(ops):
    text = routed.dispatch()
    # This is an offline-only distinct experimental path. Do not select
    # a request by matching a particular prompt length or benchmark name.
    start = text.index("                    (args.ncols_dst ==")
    end = text.index(") {", start)
    text = once(text, text[start:end], "                    (args.ncols_dst % 8 == 0)")
    text = once(
        text,
        "args.ncols_dst > 0 && args.ncols_dst <= 880",
        "args.ncols_dst >= 16 && args.ncols_dst <= 2048",
    )
    text = once(text, "im_live_mmq<8>", "im_paired260_q4<8>")
    text = once(
        text,
        "block_dims, nbytes_shared, stream>>>",
        f"block_dims, {ops['shared']}, stream>>>",
    )
    return once(
        text,
        "#ifdef IRONMULE_FIXED_SUBMITTED\n                if (cudaPeekAtLastError() == cudaSuccess) IRONMULE_FIXED_SUBMITTED();\n#endif\n",
        "",
    )


def generate(stock, ops):
    need(
        type(stock) is bytes and sha(stock) == expert_layout.PIN,
        "unexpected upstream header",
    )
    need(_exact(ops), "different device plan")
    original = stock.decode()
    code = (
        f"\n#ifdef {MARKER}\n#define IM259_FN static __device__ __forceinline__\n"
        + program(ops)
        + "#undef IM259_FN\n"
    )
    code += helper(original, ops) + "\n" + entry() + f"#endif // {MARKER}\n"
    launch = f"#ifdef {MARKER}\n" + dispatch(ops) + f"#endif // {MARKER}\n"
    out = once(
        once(original, compact._DECL, code + compact._DECL),
        compact._ANCHOR,
        launch + compact._ANCHOR,
    )
    need(
        once(once(out, code, ""), launch, "") == original
        and out.count("im_paired260_q4") == 2
        and out.count("im259_process") == 2,
        "unscoped change",
    )
    return out.encode()
