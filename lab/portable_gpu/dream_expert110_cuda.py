"""One disposable J8 code-generation experiment from the pinned V109 diagnosis.

Scope is the 110-row geometry, not an assertion of tensor identity or user load.
No installation, device execution, runtime registration or capability to rent.
"""

import json

from ironmule import expert_layout
from ironmule._experience_store import encode, sha

from . import profile_fixed as fixed
from . import profile_live_routes as routes
from . import profile_y_copy as bounded
from .dream_match import need

PIN = "872baa421463417787fa2126dcaa1ee3e8adb08aabebf39631463e1973a0a545"
ARMS = ("masked", "async")
SHARED = 41248
SYMBOL = fixed.SYMBOL.replace("12im_fixed_mmq", "14im_compact_mmq")
once = fixed.profile_mmq._once
_DECL = "struct mmq_args {"
_ANCHOR = "        mul_mat_q<type, J, fallback, prec_src1, has_fusion><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>"
_TILE = "template <ggml_type type, int J, bool fallback, bool fixup, ggml_prec prec_src1, bool has_fusion>"


def design(receipt):
    """The evidence chooses the geometry, never any CUDA expressions."""
    need(type(receipt) is bytes and sha(receipt) == PIN, "foreign V109 receipt")
    d = json.loads(receipt)
    wave = d["groups"]["7+9"]
    need(
        encode(d) + b"\n" == receipt
        and d["hardware"] == "RTX A6000"
        and d["matched_tensor"] is False
        and d["service_gain"] is None
        and wave["calls"] == wave["q4_above_q5"] == 4
        and wave["q4_ns"] > wave["q5_ns"] > 0
        and d["groups"]["all"]["q4_above_q5"] == 12,
        "unmatched projection",
    )
    return {
        "source": PIN,
        "scope": "fused q4_K J8, 110 input rows with eight routed slots each",
        "exclusive_q4_ns": wave["q4_ns"],
        "marker_ns": wave["span_ns"],
        "shared_bytes": SHARED,
        "arms": list(ARMS),
        "max_candidates": 1,
        "matched_tensor": False,
        "cause_confirmed": False,
        "service_gain": None,
        "performance_evidence": False,
        "serving_authorized": False,
        "launch_authorized": False,
        "adopt": False,
        "g2": False,
    }


# Words [0,8) are destination IDs, [8,296) and [296,584) hold two
# 8-column Q8 slabs. X starts at 584 instead of 520, aligned as before.
_LOOP = r"""    static_assert(I == 128 && I/2 == 64 && qk == 256 && blocks_per_iter == 1 && ne_block == 128,
                  "unexpected J8 depth");
    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        const int v = threadIdx.y * warp_size + threadIdx.x;
        if (v < 144) {
            const int part = v / 72;
            const int col = v % 72;
            const int valid = col < 9 * tile_y_j_sup;
            const int * src = y + ncols_y * (2 * kb0 + part) * sz + (valid ? 4 * col : 0);
            int * target = tile_y + 4 * v;
IM_MOVE
        }
IM_COMMIT
        load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);
IM_WAIT
        __syncthreads();
        vec_dot(tile_x, tile_y, sum, 0);
        vec_dot(tile_x, tile_y + 288, sum, MMQ_TILE_NE_K);
        __syncthreads();
    }
"""
_ASYNC = r"""            const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(target));
            asm volatile("{ .reg .pred dead;\n\t"
                         "setp.eq.s32 dead, %2, 0;\n\t"
                         "cp.async.cg.shared.global [%0], [%1], 16, dead;\n\t}"
                         :: "r"(addr), "l"(src), "r"(valid) : "memory");"""
_MASKED = """            *reinterpret_cast<int4 *>(target) = valid ?
                *reinterpret_cast<const int4 *>(src) : make_int4(0,0,0,0);"""


def _loop(arm):
    need(arm in ARMS, "unknown arm")
    async_copy = arm == "async"
    body = once(_LOOP, "IM_MOVE", _ASYNC if async_copy else _MASKED)
    commit = '        asm volatile("cp.async.commit_group;" ::: "memory");'
    wait = '        asm volatile("cp.async.wait_group 0;" ::: "memory");'
    body = once(body, "IM_COMMIT", commit if async_copy else "")
    return once(body, "IM_WAIT", wait if async_copy else "")


def _helper(stock, arm):
    start = stock.index(
        _TILE + "\nstatic __device__ __forceinline__ void mul_mat_q_process_tile("
    )
    original = stock[start : stock.index("\n}\n", start) + 3]
    begin = original.index("    for (int kb0 = kb0_start;")
    end = original.index("\n    if (fixup) {", begin)
    result = once(original, original[begin:end], bounded._GUARD + _loop(arm))
    result = once(result, "mul_mat_q_process_tile", "im_compact_tile")
    result = once(
        result,
        "extern __shared__ int data_mul_mat_q[];\n    int * tile_y = data_mul_mat_q + J;",
        "extern __shared__ __align__(16) int im_stage[];\n    int * tile_y = im_stage + J;",
    )
    return once(
        result, "tile_y + GGML_PAD(J*MMQ_TILE_Y_K, nwarps*warp_size)", "tile_y + 576"
    )


def _dispatch():
    # Keep the pinned V60 geometry, broadcast, stride, scale and alignment checks.
    guard = routes.dispatch()
    start = guard.index("                    (args.ncols_dst ==")
    end = guard.index(") {", start)
    guard = once(
        guard,
        guard[start:end],
        "                    args.ncols_dst == 880 && args.ntj == 366",
    )
    guard = once(guard, "im_live_mmq<8>", "im_compact_mmq<8>")
    guard = once(
        guard,
        "block_dims, nbytes_shared, stream>>>",
        f"block_dims, {SHARED}, stream>>>",
    )
    guard = once(
        guard,
        "#ifdef IRONMULE_FIXED_SUBMITTED\n                if (cudaPeekAtLastError() == cudaSuccess) IRONMULE_FIXED_SUBMITTED();\n#endif\n",
        "",
    )
    return "#ifdef IRONMULE_V110_OFFLINE\n" + guard + "#endif\n"


def generate(stock, receipt, arm):
    """Keep the original launch unchanged after the offline-only guarded return."""
    design(receipt)
    need(
        type(stock) is bytes and sha(stock) == expert_layout.PIN,
        "unverified MMQ header",
    )
    text = stock.decode()
    wrapper = once(fixed._KERNEL, "im_fixed_mmq", "im_compact_mmq")
    wrapper = once(wrapper, "mul_mat_q_process_tile", "im_compact_tile")
    kernel = _helper(text, arm) + "\n" + wrapper
    dispatch = _dispatch()
    result = once(once(text, _DECL, kernel + _DECL), _ANCHOR, dispatch + _ANCHOR)
    need(
        once(once(result, kernel, ""), dispatch, "") == text
        and result.count("im_compact_mmq") == 2
        and result.count("im_compact_tile") == 2,
        "unscoped mutation",
    )
    return result.encode()


def inspect(control, trial):
    """Require one extra native function, keeping all stock instructions."""
    need(len(control) == 128 and "routed" in control and SYMBOL not in control, "stock")
    need(
        set(trial) == set(control) | {SYMBOL}
        and all(trial[k] == v for k, v in control.items())
        and trial[SYMBOL] not in control.values(),
        "changed control or missing kernel",
    )
    return trial[SYMBOL]
