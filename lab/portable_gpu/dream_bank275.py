"""Generate offline SM86 interventions without changing the existing dispatch.

The placement functions are shared by the CUDA kernel and a separate C++
projection. Fixed numerical primitives and the fused epilogue stay upstream.
"""

from ironmule import expert_layout
from ironmule._experience_store import encode, sha

from . import dream_bank274 as search
from . import dream_tail260 as prior
from .dream_match import need

compact = prior.compact
once = compact.once
MARKER = "IRONMULE_V275_OFFLINE"


def name(arm):
    need(arm in search.ARMS, "unknown kernel")
    return "im_bank275_" + arm


def symbol(arm):
    word = name(arm)
    return compact.fixed.SYMBOL.replace("12im_fixed_mmq", str(len(word)) + word)


def _coefficients(solution):
    fields = {"row": "r", "half": "(g >> 2)", "stripe": "(g & 3)"}
    expr = "0"
    for part in solution["coefficient_order"]:
        expr = f"(({expr} << {search.WIDTHS[part]}) | {fields[part]})"
    return expr


def addresses(arm, solution):
    need(encode(solution) == encode(search.lower()), "different search")
    cfg = search.layout(arm)
    need(cfg["packed"], "expanded operand uses original addresses")
    stride = cfg["row_stride"]
    # Generate only the supported mapping after proving the bit
    # permutation. No model-supplied C++ fragments enter the program.
    if cfg["permuted"]:
        masks = solution["xor_masks"]
        mask = sum(masks)
        need(masks == [1 << i for i in range(3)], "unlowerable bit mapping")
        vec = f"(v ^ (r & {mask}))"
    else:
        vec = "v"
    meta = str(cfg["coefficient_base"])
    meta += " + " + (
        _coefficients(solution) if cfg["separate"] else f"{stride} * r + g"
    )
    return f"""IM275_FN int im275_q(int r, int v) {{ return {stride} * r + 4 * {vec}; }}
IM275_FN int im275_dm(int r, int g) {{ return {meta}; }}
IM275_FN int im275_fragment(int warp, int lane, int pair) {{
    return im275_q(warp*16 + lane%16, 2*pair + lane/16);
}}
IM275_FN unsigned im275_expand(unsigned word, int high) {{
    return (word >> (4*high)) & 0x0F0F0F0Fu;
}}
IM275_FN int im275_writer_row(int tid, int step) {{
    return tid/8 + 32*step;
}}
"""


_GROUP = r"""
        const int tid = threadIdx.y*32 + threadIdx.x;
#pragma unroll
        for (int step=0; step<4; ++step) {
            const int r=im275_writer_row(tid, step);
            const auto *p=ggml_cuda_mmq_x_row<block_q4_K,true>(
                x,x_gate,offset_x+kb0,r,stride_row_x);
            const auto *from=p->qs+16*(tid%8);
            int *to=tile_x+im275_q(r, tid%8);
            const unsigned shared=static_cast<unsigned>(__cvta_generic_to_shared(to));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(shared), "l"(from) : "memory");
        }
"""

# Two lanes per weight row, as in the pinned K-block decoder.
_SCALES = r"""        {
            const int r=tid/2, half_index=tid%2;
            const auto *p=ggml_cuda_mmq_x_row<block_q4_K,true>(
                x,x_gate,offset_x+kb0,r,stride_row_x);
            const int *scales=(const int *)p->scales;
            const int s=unpack_scales_q45_K(scales, half_index);
            const int m=unpack_scales_q45_K(scales, half_index+2);
            const half2 dm=p->dm * make_half2(1.0f,-1.0f);
#pragma unroll
            for (int l=0; l<4; ++l) {
                const uint8_t sc=(uint8_t)(s >> (8*l));
                const uint8_t mn=(uint8_t)(m >> (8*l));
                ((half2 *)tile_x)[im275_dm(r,4*half_index+l)]=dm*make_half2(sc, mn);
            }
        }"""

_BODY = r"""        // One ldmatrix supplies two consecutive 32-element MMA reductions.
#pragma unroll
        for (int pair=0; pair<4; ++pair) {
            int packed[4];
            const int *p = tile_x+im275_fragment(threadIdx.y, threadIdx.x, pair);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                  : "=r"(packed[0]), "=r"(packed[1]), "=r"(packed[2]), "=r"(packed[3])
                  : "l"(p) : "memory");
#pragma unroll
            for(int high=0; high<2; ++high) {
                const int g=2*pair+high;
                const int * slab = tile_y+288*(g/4);
                tile<16,8,int> A;
                tile<8,8,int> B;
                tile<16,8,int> C;
#pragma unroll
                for (int l=0; l<4; ++l) A.x[l]=im275_expand(packed[l], high);
                load_generic(B,slab+4+8*(g%4),36);
                mma(C,A,B);
#pragma unroll
                for (int l=0; l<4; ++l) {
                    const int r = threadIdx.y*16 + tile<16,8,int>::get_i(l);
                    const int j = tile<16,8,int>::get_j(l);
                    const float2 dm=__half22float2(((const half2 *)tile_x)[im275_dm(r,g)]);
                    const float2 ds=__half22float2(((const half2 *)slab)[36*j+g%4]);
                    sum[l] += dm.x*ds.x*C.x[l];
                    sum[l] += dm.y*ds.y;
                }
            }
        }"""


def _kernel(stock, arm, solution):
    # The same joint Y stage, masks, entry point arguments, write-back and
    # fallback are used by all four builds. Restrict the delta to operand X.
    helper = compact._helper(stock, "async")
    helper = once(helper, "im_compact_tile", "im275_process")
    wrapper = once(compact.fixed._KERNEL, "im_fixed_mmq", name(arm))
    wrapper = once(wrapper, "mul_mat_q_process_tile", "im275_process")
    wrapper = once(
        wrapper,
        "extern __shared__ int im_dst[];",
        "extern __shared__ __align__(16) int im_dst[];",
    )
    if search.layout(arm)["packed"]:
        key = '        asm volatile("cp.async.commit_group;" ::: "memory");'
        helper = once(helper, key, _GROUP + key)
        helper = once(
            helper,
            "        load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);",
            _SCALES,
        )
        helper = once(
            helper,
            "        vec_dot(tile_x, tile_y, sum, 0);\n        vec_dot(tile_x, tile_y + 288, sum, MMQ_TILE_NE_K);",
            _BODY,
        )
        helper = "\n".join(
            line
            for line in helper.splitlines()
            if not (
                "constexpr ggml_cuda_mmq_load_tiles_t" in line
                or "constexpr ggml_cuda_mmq_vec_dot_t" in line
            )
        )
        prefix = (
            "#define IM275_FN static __device__ __forceinline__\n"
            + addresses(arm, solution)
            + "#undef IM275_FN\n"
        )
        helper = prefix + helper
        key = "    for (int kb0 = kb0_start;"
        helper = once(
            helper,
            key,
            '    static_assert(sizeof(block_q4_K)==144 && offsetof(block_q4_K,qs)==16, "Q4 ABI");\n'
            + key,
        )
    return (
        "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860\n"
        + helper
        + "\n#endif\n"
        + wrapper
    )


def dispatch(arm):
    cfg = search.layout(arm)
    text = prior.dispatch(prior.solver.lower())
    text = once(text, "im_paired260_q4", name(arm))
    text = once(
        text, "block_dims, 41280, stream", f"block_dims, {cfg['shared_bytes']}, stream"
    )
    key = "                    args.x && args.dst &&"
    return once(
        text,
        key,
        """                    args.x && reinterpret_cast<uintptr_t>(args.x) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(args.fusion.gate) % 16 == 0 && args.dst &&""",
    )


def generate(stock, policy, arm, inventory, contrast):
    need(
        type(stock) is bytes and sha(stock) == expert_layout.PIN,
        "unverified MMQ header",
    )
    search.validate(policy, inventory, contrast)
    base = stock.decode()
    code = f"\n#ifdef {MARKER}\n" + _kernel(base, arm, policy["solver"]) + "\n#endif\n"
    path = f"#ifdef {MARKER}\n" + dispatch(arm) + "#endif\n"
    out = once(
        once(base, compact._DECL, code + compact._DECL),
        compact._ANCHOR,
        path + compact._ANCHOR,
    )
    need(
        once(once(out, code, ""), path, "") == base
        and out.count(name(arm)) == 2
        and out.count("im275_process") == 2,
        "unscoped mutation",
    )
    return out.encode()
