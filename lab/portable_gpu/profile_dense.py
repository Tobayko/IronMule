"""Isolated dense SM86 Q8_0 × Q8_1 experiments for a single MMVQ geometry.

The direct worker consumes only the prefix preceding the dedicated MoE kernel.
The optional guarded dispatch is for comparing against all stock device sections
in a local build. This module does not install code or grant serving eligibility.
"""
from __future__ import annotations

import hashlib

PIN = "94aedf27f799cf3278844bea52a50bd4291706cff881b3001786f12165c336ad"
MODES = ("warp-owner", "aligned-pair")
WIDTHS = (2, 3, 4)
SYMBOL = "im_dense_mmvq"
BOUNDARY = "// Dedicated MoE multi-token kernel."

# Keep the host ABI and the exact mapping from thread to K blocks/quant bytes.
# Contiguous 2048 / 32 = 64 blocks per row. Every lane visits two blocks.
_BODY = r"""
    static_assert(ncols_dst >= 2 && ncols_dst <= 4);
    static_assert(sizeof(block_q8_0) == 34 && sizeof(block_q8_1) == 36);
    static_assert(QK8_0 == 32 && QK8_1 == 32 && QI8_0 == 8 && VDR_Q8_0_Q8_1_MMVQ == 2);
    const auto * GGML_CUDA_RESTRICT vx = static_cast<const block_q8_0 *>(vx_ptr);
    const auto * GGML_CUDA_RESTRICT vy = static_cast<const block_q8_1 *>(vy_ptr);
    float * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = 32 * warp + lane;
    const int row0 = 2 * blockIdx.x;
    const int kqs = 2 * (tid % 4);
    float tmp[ncols_dst][2] = {};
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int kbx = tid / 4 + step * 32;
"""

_STANDARD_DOT = r"""#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                tmp[j][i] += vec_dot_q8_0_q8_1(vx, &vy[j*64 + kbx], (row0+i)*64 + kbx, kqs);
            }
        }
    }
"""

_ALIGNED_DOT = r"""        // One 68-byte aligned pair contains two 2-byte scales, each
        // followed by 32 quant bytes. The two payloads start at +2 and +36.
        // Word 8 overlaps both blocks. Only its low half enters the even dot.
        const bool odd = kbx & 1;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int index = (row0+i)*64 + kbx;
            const auto * pair = reinterpret_cast<const uint32_t *>(vx + (index & ~1));
            const uint32_t * p = pair + (odd ? 9 : 0) + kqs;
            const uint32_t a = p[0];
            const uint32_t b = p[1];
            // Even accesses end at word 8. Odd accesses end at word 16.
            const uint32_t c = odd ? 0u : p[2];
            const int v[2] = {
                static_cast<int>(odd ? a : ((a >> 16) | (b << 16))),
                static_cast<int>(odd ? b : ((b >> 16) | (c << 16))),
            };
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const auto & y = vy[j*64 + kbx];
                const int u[2] = {get_int_b4(y.qs, kqs), get_int_b4(y.qs, kqs+1)};
                tmp[j][i] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, vx[index].d, __low2half(y.ds));
            }
        }
    }
"""

_STANDARD_REDUCTION = r"""    __shared__ float remote[3][ncols_dst][2][32];
    if (warp != 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                remote[warp-1][j][i][lane] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                tmp[j][i] += remote[w-1][j][i][lane];
            }
            const float result = warp_reduce_sum<32>(tmp[j][i]);
            if (lane == i) {
                dst[j*8192 + row0 + i] = result;
            }
        }
    }
}
"""

_OWNER_REDUCTION = r"""    // Each result has three remote contributions and one register.
    // The chosen owner changes, but the floating additions are still 0,1,2,3.
    __shared__ float remote[3][ncols_dst][2][32];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int owner = (2*j + i) % 4;
            if (warp != owner) {
                remote[warp - (warp > owner)][j][i][lane] = tmp[j][i];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int owner = (2*j + i) % 4;
            if (warp == owner) {
                float sum = owner == 0 ? tmp[j][i] : remote[0][j][i][lane];
#pragma unroll
                for (int w = 1; w < 4; ++w) {
                    sum += w == owner ? tmp[j][i] : remote[w - (w > owner)][j][i][lane];
                }
                const float result = warp_reduce_sum<32>(sum);
                if (lane == i) {
                    dst[j*8192 + row0 + i] = result;
                }
            }
        }
    }
}
"""


def generate(stock: bytes, mode: str, *, dispatch: bool = False) -> bytes:
    """Derive a single isolated kernel. No default change to the stock dispatch."""
    if (type(stock) is not bytes or hashlib.sha256(stock).hexdigest() != PIN
            or type(mode) is not str or mode not in ("stock", *MODES) or type(dispatch) is not bool):
        raise ValueError("unrecognized dense MMVQ input")
    if mode == "stock":
        return stock
    src = stock.decode("ascii")
    signature = src.split("static __global__ void mul_mat_vec_q(", 1)[1].split(") {", 1)[0]
    kernel = ("template <int ncols_dst>\n__launch_bounds__(128, 1)\n"
              f"static __global__ void {SYMBOL}(" + signature + ") {" + _BODY)
    kernel += (_STANDARD_DOT + _OWNER_REDUCTION if mode == "warp-owner"
               else _ALIGNED_DOT + _STANDARD_REDUCTION)
    src = src.replace(BOUNDARY, kernel + "\n" + BOUNDARY, 1)
    if dispatch:
        src = _guarded(src)
    return src.encode("ascii")


# This is evaluated in the native 2, 3 and 4 branches, after the routed path
# has returned. Keep every rejection on the original fall-through code path.
_GUARD = r"""            if constexpr (type == GGML_TYPE_Q8_0) {
                if (cc == 860 && warp_size == 32 && !ids && ids_stride == 0 &&
                    !fusion.x_bias && !fusion.gate && !fusion.gate_bias && !fusion.x_scale &&
                    !fusion.gate_scale && !fusion.shared_up && !fusion.shared_gate && !fusion.shared_dst &&
                    vx && vy && dst && (reinterpret_cast<uintptr_t>(vx) & 3u) == 0 &&
                    (reinterpret_cast<uintptr_t>(vy) & 3u) == 0 && (reinterpret_cast<uintptr_t>(dst) & 3u) == 0 &&
                    ncols_x == 2048 && nrows_x == 8192 && ncols_dst == c_ncols_dst &&
                    nchannels_x == 1 && nchannels_y == 1 && nchannels_dst == 1 &&
                    nsamples_x == 1 && nsamples_dst == 1 &&
                    stride_row_x == 64 && stride_col_y == 64 && stride_col_dst == 8192 &&
                    stride_channel_x == 64*8192 && stride_sample_x == 64*8192 &&
                    stride_channel_y == 64*c_ncols_dst && stride_sample_y == 64*c_ncols_dst &&
                    stride_channel_dst == 8192*c_ncols_dst && stride_sample_dst == 8192*c_ncols_dst &&
                    dims.first.x == 4096 && dims.first.y == 1 && dims.first.z == 1 &&
                    dims.second.x == 32 && dims.second.y == 4 && dims.second.z == 1) {
                    const ggml_cuda_kernel_launch_params params(dims.first, dims.second, 0, stream);
                    ggml_cuda_kernel_launch(im_dense_mmvq<c_ncols_dst>, params,
                        vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
                    return;
                }
            }
"""


def _guarded(src: str) -> str:
    for n in WIDTHS:
        case = (f"        case {n}: {{\n            constexpr int c_ncols_dst = {n};\n"
                "            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, "
                "nchannels_dst, nsamples_dst, warp_size, table_id);\n")
        if src.count(case) != 1:
            raise ValueError("ambiguous dense MMVQ dispatch")
        src = src.replace(case, case + _GUARD)
    return src
