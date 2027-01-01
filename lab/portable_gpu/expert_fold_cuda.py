"""Generate a private SM86 dispatch that can reduce weight reads on narrow grids.

The pinned ID mapper already knows how to pack groups of sixteen. A private
consumer chooses arithmetic width inside each block. It uses masked input
loads and destination reads so the original eight-column padding suffices.
Nothing is linked to the service.
"""

from __future__ import annotations

from ironmule._experience_store import sha

from . import dream_tile_codegen as tile
from . import expert_order_cuda as parent
from .dream_match import need

MODES = ("original", "wide", "fold")
MACRO = "IRONMULE_OFFLINE_MOE_FOLD"
GRID = "    const int ntj = (ne_get_rows + J_best - 1) / J_best + ne02;"
CALL = "    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);\n}"
ENTRY = "im_expert_fold"
PREDICATE = """static inline bool im_fold_rows(int64_t rows, int j) {
    return j == 8 && rows >= 9 && rows <= 256;
}
static inline int im_grid_width(bool fold, int j) {
    return fold ? 16 : j;
}
static inline int im_grid_columns(int64_t columns, int j, int experts) {
    return (columns + j - 1) / j + experts;
}
"""
# A single decision controls allocation, descriptor writes and submission.
# There is no fallthrough to a generic operation on a folded table.
CHOOSE = """    const bool im_fold = [&]() {
        if (!im_fold_rows(ne12, J_best) || fallback || !gate ||
            cc != 860 || ggml_cuda_highest_compiled_arch(cc) != 860 ||
            ggml_cuda_info().devices[id].nsm != 84 || ggml_cuda_info().devices[id].warp_size != 32 ||
            nthreads_best != 256 || smpbo < 42048 || use_native_fp4 || prec_src1 != GGML_PREC_Q8 ||
            src0->type != GGML_TYPE_Q4_K || fusion_device.glu_op != GGML_GLU_OP_SWIGLU ||
            !fusion_device.gate || !src0_d || !src1_d || !dst_d || !ids->data ||
            fusion_device.x_scale || fusion_device.gate_scale ||
            ne00 != 2048 || ne01 != 512 || ne02 != 256 || ne03 != 1 ||
            ne10 != 2048 || ne11 != 1 || ne13 != 1 || n_expert_used != 8 ||
            ne0 != 512 || ne1 != 8 || ne2 != ne12 || ne3 != 1 ||
            ids->ne[1] != ne12 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            s01 != 8 || s02 != 4096 || s03 != 1048576 ||
            s1 != 512 || s2 != 4096 || s3 != 512 * ne_get_rows ||
            !ggml_is_contiguous(src0) || !ggml_is_contiguous(gate) ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) || !ggml_is_contiguous(ids) ||
            ids->nb[1] != 8 * sizeof(int32_t) || nb12 != nb11) return false;
        const auto narrow = ggml_cuda_mmq_get_config(src0->type, 8, false, cc, prec_src1);
        const auto wide = ggml_cuda_mmq_get_config(src0->type, 16, false, cc, prec_src1);
        return narrow.type == src0->type && wide.type == src0->type &&
            narrow.I == 128 && wide.I == 128 && narrow.J == 8 && wide.J == 16 &&
            narrow.nthreads == 256 && wide.nthreads == 256 &&
            mmq_get_nbytes_shared(narrow, cc) == 40992 && mmq_get_nbytes_shared(wide, cc) == 42048;
    }();
    const int im_width = im_grid_width(im_fold, J_best);
    const int ntj = im_grid_columns(ne_get_rows, im_width, ne02);"""
LAUNCH = """    if (im_fold) {
        GGML_ASSERT(args.y && reinterpret_cast<uintptr_t>(args.y) % 16 == 0 &&
                    args.ids_dst && args.tile_spec && !args.y_scale &&
                    args.stride_channel_y == 576 && args.stride_sample_y == ne12 * 576 &&
                    args.ntj == 256 + (ne12 + 1) / 2 && im_width == 16);
        im_expert_fold<16><<<dim3(ntj, 8, 1), dim3(32, 8, 1), 42048, stream>>>(
            args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec,
            args.dst, args.ncols_dst, args.fusion.glu_op, args.fusion.glu_limit);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
"""


def consumer(header, mode):
    """Reuse the reviewed per-block math. The input stride now varies by call."""
    need(mode in MODES[1:], "unknown consumer")
    source = tile.generate(header, "masked8" if mode == "fold" else "masked16").decode()
    start = header.decode().index(tile._DECL)
    body = source[start:source.index(tile._DECL)]
    body = parent._once(body, "void im_width_mmq(", "void im_expert_fold(")
    body = parent._once(body, "int /* ncols */", "int ncols")
    need(body.count("row_stride, 2384, 512,") == (2 if mode == "fold" else 1)
         and body.count(tile._MASKED) == 2 and "threadIdx.x < live" in body, "unsafe consumer")
    return body.replace("row_stride, 2384, 512,", "row_stride, ncols, 512,")


def generate(files, mode):
    """The plain control is the byte-identical upstream translation unit."""
    raw = files[parent.DISPATCH]
    need(mode in MODES and sha(raw) == parent.HOST and sha(files[parent.PRODUCER]) == parent.scalar.MAPPER,
         "unknown fold inputs")
    if mode == "original":
        return raw
    kernel = consumer(files[parent.layout_lab.TARGET], mode)
    include = '#include "mmid.cuh"'
    insert = f'\n#ifndef {MACRO}\n#error "Offline compilation only"\n#endif\n' + PREDICATE + kernel
    host = parent._once(raw.decode(), include, include + insert)
    host = parent._once(host, GRID, CHOOSE)
    mapper = parent.LAUNCH.replace("ne11, J_best,", "ne11, im_width,")
    host = parent._once(host, parent.LAUNCH, mapper)
    host = parent._once(host, CALL, LAUNCH + CALL)
    need(host.count(ENTRY) == 2 and host.index(CHOOSE) < host.index(mapper) < host.index(LAUNCH),
         "incomplete dispatch")
    return host.encode()
