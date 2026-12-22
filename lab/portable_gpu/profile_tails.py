"""Generate private J=8 CUDA candidates that group sparse expert tails.

The native routing helper writes one seam descriptor per eight slots and a
possibly empty remainder per expert. Keep every seam independent. One block
then owns two or four different experts' remainders for the same output rows.
Only the pinned mixed prefill geometries can use this extra kernel. This module
does not install a library or authorize serving.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ironmule import expert_layout
from ironmule._experience_store import encode, sha

from . import layout_lab, profile_mmq, profile_panel

FACTORS = (2, 4)
MODES = ("tails-2", "tails-4")
ARMS = ("stock", *MODES)


def _factor(factor):
    if type(factor) is not int or factor not in FACTORS:
        raise ValueError("unapproved MMQ tail grouping")
    return factor


def grid(n: int, factor: int) -> list[int]:
    """Expected graph node dimensions and dynamic shared memory in bytes."""
    profile_panel._slots(n)
    return [n + 256 // _factor(factor), 8, 1, 32, 8, 1, 40992]


def columns(n: int, factor: int, x: int) -> tuple[int, ...]:
    """Logical descriptor indices for one physical block, in execution order."""
    width = grid(n, factor)[0]
    if type(x) is not int or not 0 <= x < width:
        raise ValueError("invalid MMQ tail block")
    return (x,) if x < n else tuple(range(x, n + 256, width - n))


# Keep the template local to the translation unit that instantiates the fused
# Q4_K launch. Do not edit the native kernel, its dense path or Stream-K.
_KERNEL = """template<int Factor>
__launch_bounds__(256, 1)
static __global__ void im_tail_mmq(
        const char * __restrict__ x, const char * __restrict__ gate, const int * __restrict__ y,
        const int32_t * __restrict__ ids, const ggml_cuda_mm_id_tile_spec * __restrict__ specs,
        float * __restrict__ dst, int ncols, ggml_glu_op op, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
    static_assert(Factor == IM_FACTOR, "unexpected tail group");
    constexpr int stride = 256 / Factor;
    constexpr int row_stride = 2048 / QK_K;
    constexpr int row_tile = 64;
    const int row = blockIdx.y * row_tile;
    const int first = blockIdx.x;
    const int count = first < ncols / 8 ? 1 : Factor;
    extern __shared__ int im_dst[];
#pragma unroll 1
    for (int i = 0; i < count; ++i) {
        const auto tile = specs[first + i * stride];
        // Block-uniform. An empty expert must never suppress a later live one.
        if (tile.col_low == tile.col_high) continue;
        if (threadIdx.y == 0 && threadIdx.x < 8) {
            im_dst[threadIdx.x] = ids[tile.col_low + threadIdx.x];
        }
        __syncthreads();
        const int offset_x = (tile.expert * 512 + row) * row_stride;
        const int offset_y = tile.col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
        mul_mat_q_process_tile<GGML_TYPE_Q4_K, 8, false, false, GGML_PREC_Q8, true>(
            x, gate, offset_x, y + offset_y, im_dst, dst + row, nullptr,
            nullptr, op, limit, nullptr, nullptr, row_stride, ncols, 512,
            512 - row - 1, tile.col_high - tile.col_low, 0, row_stride);
        // Other warps may still be reading im_dst during the final stores.
        if (i + 1 < count) __syncthreads();
    }
#else
    NO_DEVICE_CODE;
#endif
}

"""

_LAUNCH = """        if constexpr (has_fusion && type == GGML_TYPE_Q4_K && J == 8 &&
                      !fallback && prec_src1 == GGML_PREC_Q8) {
            if (cc == 860 && ggml_cuda_highest_compiled_arch(cc) == 860 &&
                    nti == 8 && nbytes_shared == 40992 && block_dims.x == 32 && block_dims.y == 8 &&
                    args.ids_dst && args.tile_spec && args.fusion.gate &&
                    args.fusion.glu_op == GGML_GLU_OP_SWIGLU &&
                    args.ncols_x == 2048 && args.nrows_x == 512 && args.nrows_dst == 512 &&
                    args.stride_row_x == 8 && args.stride_channel_x == 4096 &&
                    args.nchannels_x == 256 && args.nchannels_y == 1 &&
                    args.nsamples_x == 1 && args.nsamples_y == 1 &&
                    args.ncols_y == args.ncols_dst && args.ntj == args.ncols_dst / 8 + 256 &&
                    (IM_SLOTS)) {
                const dim3 grid(args.ncols_dst / 8 + 256 / IM_FACTOR, 8, 1);
                im_tail_mmq<IM_FACTOR><<<grid, block_dims, nbytes_shared, stream>>>(
                    args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec,
                    args.dst, args.ncols_dst, args.fusion.glu_op, args.fusion.glu_limit);
                return;
            }
        }
"""


def generate(stock: bytes, factor: int) -> bytes:
    """Return a guarded header for a single factor from verified original bytes."""
    _factor(factor)
    if type(stock) is not bytes or sha(stock) != expert_layout.PIN:
        raise ValueError("unexpected upstream MMQ header")
    slots = " || ".join(f"args.ncols_dst == {8 * n}" for n in profile_panel.LENGTHS)
    kernel = _KERNEL.replace("IM_FACTOR", str(factor))
    launch = _LAUNCH.replace("IM_FACTOR", str(factor)).replace("IM_SLOTS", slots)
    declaration = "struct mmq_args {"
    call = "        mul_mat_q<type, J, fallback, prec_src1, has_fusion><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>"
    source = profile_mmq._once(stock.decode(), declaration, kernel + declaration)
    return profile_mmq._once(source, call, launch + call).encode()


def _input_worker(source: str) -> str:
    """Read three complete tables then three permutations before starting CUDA."""
    anchor = "    const bool gpu ="
    load = """    static_assert(sizeof(uint32_t) == 4 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
                  "expected little-endian uint32 destination IDs");
    std::vector<table> tables(3, table(columns));
    for (auto & spec : tables) {
        require(std::fread(spec.data(), sizeof(spec[0]), columns, stdin) == columns);
    }
    std::vector<std::vector<uint32_t>> routes(3, std::vector<uint32_t>(slots));
    for (auto & route : routes) {
        require(std::fread(route.data(), sizeof(uint32_t), slots, stdin) == slots);
        std::vector<unsigned char> seen(slots);
        for (uint32_t id : route) {
            require(id < (uint32_t) slots && !seen[id]);
            seen[id] = 1;
        }
    }
    require(std::fgetc(stdin) == EOF && !std::ferror(stdin));
"""
    old = """        table spec(columns);
        require(std::fread(spec.data(), sizeof(spec[0]), columns, stdin) == columns);"""
    prepare = "        prepare(spec, trial, ids, y);"
    source = profile_mmq._once(
        source, old, "        const auto & spec = tables[trial];"
    )
    source = profile_mmq._once(source, anchor, load + anchor)
    source = profile_mmq._once(
        source, "        ids[j] = (37*j + 97*trial) % slots;", ""
    )
    return profile_mmq._once(
        source,
        prepare,
        prepare
        + "\n        for (int j = 0; j < slots; ++j) ids[j] = routes[trial][j];",
    )


def worker(factor: int | None = None, *, route_ids: bool = False) -> bytes:
    """Check the exact captured symbol for each arm, including the stock control."""
    if type(route_ids) is not bool:
        raise ValueError("invalid MMQ route option")
    source = profile_panel.worker().decode()
    if factor is not None:
        symbol = "mul_mat_q<GGML_TYPE_Q4_K, 8, false, GGML_PREC_Q8, true, false>"
        source = profile_mmq._once(source, symbol, f"im_tail_mmq<{_factor(factor)}>")
    return (_input_worker(source) if route_ids else source).encode()


def payload(n: int, *, route_ids: bool = False) -> bytes:
    """Synthetic reference, optionally with its scatter supplied in the frame."""
    import struct

    if type(route_ids) is not bool:
        raise ValueError("invalid MMQ route option")
    frame = profile_panel.payload(n)
    if route_ids:
        slots = n * 8
        frame += b"".join(
            struct.pack("<I", (37 * j + 97 * i) % slots)
            for i in range(3)
            for j in range(slots)
        )
    return frame


def _target(sections, controls, factor):
    symbol = f".text._Z11im_tail_mmqILi{_factor(factor)}EEvPKcS1_PKiS3_PK25ggml_cuda_mm_id_tile_specPfi11ggml_glu_opf"
    extra = set(sections) - set(controls)
    if len(extra) != 1 or any(sections.get(k) != v for k, v in controls.items()):
        raise ValueError("stock MMQ device code changed")
    name = extra.pop()
    if name != symbol:
        raise ValueError("unexpected MMQ tail symbol")
    return sections[name]


def build(root: Path, tree: Path, *, libraries=None, route_ids: bool = False):
    """Compile and run host references only, preserving every stock code section."""
    compiler = shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("NVCC missing")
    headers = layout_lab._headers(tree)
    root.mkdir(mode=0o700, exist_ok=False)
    for name, body in headers.items():
        dest = root / name
        dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        dest.write_bytes(body)
    stock = headers[layout_lab.TARGET]
    flags = [compiler, *layout_lab.SERVICE_FLAGS, "panel.cu"]
    version = (
        layout_lab._run([compiler, "--version"], root, timeout=15)
        .decode()
        .strip()
        .splitlines()[-1]
    )
    controls, arms = {}, {}
    for name, factor in zip(ARMS, (None, *FACTORS), strict=True):
        header = stock if factor is None else generate(stock, factor)
        code = worker(factor, route_ids=route_ids)
        (root / layout_lab.TARGET).write_bytes(header)
        (root / "panel.cu").write_bytes(code)
        layout_lab._run([*flags, "--cubin", "-o", "panel.cubin"], root, timeout=120)
        sections = profile_mmq._code((root / "panel.cubin").read_bytes(), 8)
        if factor is None:
            controls = sections
            target = sections["routed"]
        else:
            target = _target(sections, controls, factor)
        layout_lab._run([*flags, "-o", name], root, timeout=120)
        arms[name] = {
            "header": sha(header),
            "device_code": target,
            "binary": sha((root / name).read_bytes()),
            "worker": sha(code),
        }
    if len({v["device_code"] for v in arms.values()}) != len(ARMS):
        raise ValueError("unchanged MMQ tail specialization")
    fixtures = {}
    for n in profile_panel.LENGTHS:
        frame = payload(n, route_ids=route_ids)
        ref = None
        for name in ARMS:
            raw = layout_lab._run(
                [root / name, "--host"], root, payload=frame, libraries=libraries
            )
            if ref is None:
                profile_panel.numerical(n, raw)
                ref = raw
            elif raw != ref:
                raise ValueError("changed host reference")
        (root / f"{n}.bin").write_bytes(frame)
        (root / f"{n}.host").write_bytes(ref)
        fixtures[str(n)] = {"input": sha(frame), "host": sha(ref)}
    spec = {
        "arms": arms,
        "fixtures": fixtures,
        "worker": sha(worker(route_ids=route_ids)),
        "route_ids": route_ids,
        "nvcc": version,
        "capture": profile_panel.CAPTURE,
        "lengths": list(profile_panel.LENGTHS),
    }
    (root / "panel.json").write_bytes(encode(spec))
    return spec
