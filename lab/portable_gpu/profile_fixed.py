"""Specialize the measured J=8 routed SwiGLU shape without replacing any stock kernel."""
from __future__ import annotations

import shutil
from pathlib import Path

from ironmule import expert_layout
from ironmule._experience_store import encode, sha

from . import layout_lab, profile_mmq, profile_panel, profile_tails

MODE = "fixed-k"
ARMS = ("stock", MODE)
SYMBOL = ".text._Z12im_fixed_mmqILi8EEvPKcS1_PKiS3_PK25ggml_cuda_mm_id_tile_specPfi11ggml_glu_opf"

# One physical block per original descriptor and output row tile. The first
# K iteration in the pinned helper synchronizes all warps before write-back.
# Its first J shared words are reserved for these IDs throughout the call.
_KERNEL = """template<int J>
__launch_bounds__(256, 1)
static __global__ void im_fixed_mmq(
        const char * __restrict__ x, const char * __restrict__ gate, const int * __restrict__ y,
        const int32_t * __restrict__ ids, const ggml_cuda_mm_id_tile_spec * __restrict__ specs,
        float * __restrict__ dst, int ncols, ggml_glu_op op, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
    constexpr int row_stride = 2048 / QK_K;
    static_assert(J == 8 && row_stride == 8, "expected eight complete Q4_K blocks");
    const auto tile = specs[blockIdx.x];
    if (tile.col_low == tile.col_high) return;
    const int live = tile.col_high - tile.col_low;
    extern __shared__ int im_dst[];
    if (threadIdx.y == 0 && threadIdx.x < live) {
        im_dst[threadIdx.x] = ids[tile.col_low + threadIdx.x];
    }
    const int row = blockIdx.y * 64;
    const int offset_x = (tile.expert * 512 + row) * row_stride;
    const int offset_y = tile.col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
    mul_mat_q_process_tile<GGML_TYPE_Q4_K, J, false, false, GGML_PREC_Q8, true>(
        x, gate, offset_x, y + offset_y, im_dst, dst + row, nullptr,
        nullptr, op, limit, nullptr, nullptr, row_stride, ncols, 512,
        512 - row - 1, live, 0, row_stride);
#else
    NO_DEVICE_CODE;
#endif
}

"""


def _launch():
    guard, sep, _ = profile_tails._LAUNCH.partition("                    (IM_SLOTS)) {")
    if not sep or "IM_FACTOR" in guard:
        raise ValueError("unexpected native MMQ guard")
    slots = " || ".join(f"args.ncols_dst == {profile_panel._slots(n)}" for n in profile_panel.LENGTHS)
    return guard + """                    args.type_x == GGML_TYPE_Q4_K && args.J_best == 8 &&
                    !args.y_scale && !args.fusion.x_scale && !args.fusion.gate_scale &&
                    I_dst == 64 && block_dims.z == 1 && block_nums_xy_tiling.x == args.ntj &&
                    block_nums_xy_tiling.y == 8 && block_nums_xy_tiling.z == 1 &&
                    (IM_SLOTS)) {
                im_fixed_mmq<8><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>(
                    args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec,
                    args.dst, args.ncols_dst, args.fusion.glu_op, args.fusion.glu_limit);
#ifdef IRONMULE_FIXED_SUBMITTED
                if (cudaPeekAtLastError() == cudaSuccess) IRONMULE_FIXED_SUBMITTED();
#endif
                return;
            }
        }
""".replace("IM_SLOTS", slots)


def generate(stock: bytes) -> bytes:
    if type(stock) is not bytes or sha(stock) != expert_layout.PIN:
        raise ValueError("unexpected upstream MMQ header")
    declaration = "struct mmq_args {"
    call = "        mul_mat_q<type, J, fallback, prec_src1, has_fusion><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>"
    source = profile_mmq._once(stock.decode(), declaration, _KERNEL + declaration)
    return profile_mmq._once(source, call, _launch() + call).encode()


def worker(mode="stock") -> bytes:
    """Keep the original graph capture, warmups, poison checks and timing loop."""
    code = profile_panel.worker()
    if mode == "stock":
        return code
    if mode != MODE:
        raise ValueError("unknown fixed MMQ arm")
    symbol = "mul_mat_q<GGML_TYPE_Q4_K, 8, false, GGML_PREC_Q8, true, false>"
    return profile_mmq._once(code.decode(), symbol, "im_fixed_mmq<8>").encode()


def _target(sections, controls):
    if not controls or set(sections) - set(controls) != {SYMBOL} or any(
        sections.get(k) != v for k, v in controls.items()
    ):
        raise ValueError("stock MMQ device code changed or missing fixed kernel")
    if sections[SYMBOL] in controls.values():
        raise ValueError("duplicate fixed MMQ device code")
    return sections[SYMBOL]


def build(root: Path, tree: Path, *, libraries=None):
    """Cross-compile both arms and run their host arithmetic on the same fixtures."""
    compiler = shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("NVCC missing")
    headers = layout_lab._headers(tree)
    root.mkdir(mode=0o700, exist_ok=False)
    for name, body in headers.items():
        dest = root / name
        dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        dest.write_bytes(body)
    flags = [compiler, *layout_lab.SERVICE_FLAGS, "panel.cu"]
    version = layout_lab._run([compiler, "--version"], root, timeout=15).decode().strip().splitlines()[-1]
    stock = headers[layout_lab.TARGET]
    controls, arms = {}, {}
    for name in ARMS:
        header = stock if name == "stock" else generate(stock)
        (root / layout_lab.TARGET).write_bytes(header)
        (root / "panel.cu").write_bytes(worker(name))
        layout_lab._run([*flags, "--cubin", "-o", "panel.cubin"], root, timeout=120)
        sections = profile_mmq._code((root / "panel.cubin").read_bytes(), 8)
        if name == "stock":
            controls = sections
            target = sections["routed"]
        else:
            target = _target(sections, controls)
        layout_lab._run([*flags, "-o", name], root, timeout=120)
        arms[name] = {"header": sha(header), "device_code": target, "binary": sha((root / name).read_bytes())}
    fixtures = {}
    for n in profile_panel.LENGTHS:
        frame = profile_panel.payload(n)
        control, candidate = (
            layout_lab._run([root / name, "--host"], root, payload=frame, libraries=libraries)
            for name in ARMS
        )
        if candidate != control:
            raise ValueError("changed host reference")
        profile_panel.numerical(n, control)
        (root / f"{n}.bin").write_bytes(frame)
        (root / f"{n}.host").write_bytes(control)
        fixtures[str(n)] = {"input": sha(frame), "host": sha(control)}
    spec = {"arms": arms, "fixtures": fixtures, "worker": sha(worker()), "fixed_worker": sha(worker(MODE)),
            "nvcc": version, "capture": profile_panel.CAPTURE, "lengths": list(profile_panel.LENGTHS)}
    (root / "panel.json").write_bytes(encode(spec))
    return spec
