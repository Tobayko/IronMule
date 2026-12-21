"""Synthesize a candidate CUDA block-index expression for fused SM86 MoE tiles.

Only routing indices from disjoint profiling runs enter the search. The
locality objective is a proxy. No generated source is compiled or activated
by the serving path.
"""
from __future__ import annotations

import hashlib
import itertools

PIN = "eb43a3d506bc6a90cd33357c27b493ef704308fe082c4948ed940ca7f8c29c89"
# Three independent row bits (eight tiles) can be interleaved with column bits.
# High column bits remain consecutive, bounding padding in the last strip.
GRAMMAR = tuple(itertools.combinations(range(6), 3))


def _strip(bits):
    if type(bits) is not tuple or any(type(i) is not int for i in bits) or bits not in GRAMMAR:
        raise ValueError("invalid row-bit expression")
    return 1 << (bits[-1] - 2)


def coordinates(columns, bits):
    """Enumerate the x-fastest launch, including masked padding blocks."""
    strip = _strip(bits)
    if type(columns) is not int or not 1 <= columns <= 4096:
        raise ValueError("invalid column count")
    low = [i for i in range(bits[-1]) if i not in bits]
    for x in range((columns + strip - 1) // strip * strip * 8):
        row = sum(((x >> b) & 1) << i for i, b in enumerate(bits))
        col = (x >> (bits[-1] + 1)) * strip + sum(((x >> b) & 1) << i for i, b in enumerate(low))
        yield (row, col) if col < columns else None


def _traces(data):
    if type(data) is not list or not 1 <= len(data) <= 256:
        raise ValueError("invalid trace count")
    for record in data:
        if type(record) is not list or len(record) != 2 or type(record[0]) is not int or record[0] != 8:
            raise ValueError("expected eight logical row tiles")
        columns = record[1]
        if (type(columns) is not list or not 1 <= len(columns) <= 4096
                or not any(e is not None for e in columns)
                or any(e is not None and (type(e) is not int or not 0 <= e < 256) for e in columns)):
            raise ValueError("invalid expert trace")
        yield columns


def _cost(traces, bits):
    """Count distinct weights, activation tiles and padding within 16-block windows."""
    total = 0
    maps = {}
    for cols in traces:
        n = len(cols)
        if n not in maps:
            maps[n] = (list(coordinates(n, bits)) if bits is not None
                       else [(i, j) for i in range(8) for j in range(n)])
        tiles = maps[n]
        for first in range(0, len(tiles), 16):
            weights, activations = set(), set()
            for tile in tiles[first:first+16]:
                if tile is None:
                    total += 1
                elif (expert := cols[tile[1]]) is not None:
                    weights.add((tile[0], expert))
                    activations.add(tile[1])
            total += 2 * len(weights) + len(activations)
    return total


def search(train, holdout, *, excluded=()):
    """Choose on training traces only. A single held-out comparison can veto."""
    train, holdout = list(_traces(train)), list(_traces(holdout))
    if {tuple(cols) for cols in train}.intersection(tuple(cols) for cols in holdout):
        raise ValueError("overlapping training and holdout traces")
    remaining = [b for b in GRAMMAR if b not in excluded]
    if not remaining:
        raise ValueError("all local layout expressions rejected")
    best, bits = min((_cost(train, b), b) for b in remaining)
    stock = _cost(train, None), _cost(holdout, None)
    proposed = best, _cost(holdout, bits)
    passes = all(a < b for a, b in zip(proposed, stock, strict=True))
    return {"bits": list(bits), "emit": passes, "training_traces": len(train), "holdout_traces": len(holdout),
            "proxy_stock": list(stock), "proxy_proposed": list(proposed), "serving_authorized": False}


def _indices(bits):
    strip = _strip(bits)

    def pack(positions):
        return " | ".join(f"(((blockIdx.x >> {b}) & 1u) << {i})" for i, b in enumerate(positions))

    low = pack(b for b in range(bits[-1]) if b not in bits)
    high = f"((blockIdx.x >> {bits[-1] + 1}) * {strip}u)"
    return f"""            it = {pack(bits)};
            jt = {high}{' | ' + low if low else ''};
            if (jt >= ntj.z) return;
"""


def device_check(bits):
    """Use exactly the generated device expression in a standalone compiler check."""
    return ("""extern "C" __global__ void im_layout(unsigned *out, uint3 ntj) {
            unsigned it, jt;
""" + _indices(bits) + """            out[blockIdx.x] = it * ntj.z + jt;
}
""").encode()


def generate(stock, bits):
    """Return a transformed copy of pinned mmq.cuh, preserving all dot products."""
    if hashlib.sha256(stock).hexdigest() != PIN:
        raise ValueError("unexpected upstream MMQ header")
    if bits is None:
        return stock
    strip = _strip(bits)
    source = stock.decode()
    original = """        const int jt = blockIdx.x;
        const int it = blockIdx.y;
#endif // defined(GGML_USE_HIP)"""
    # On a regular launch gridDim.x equals ntj.z. Only this host branch
    # changes it, so no additional graph parameter or device state is needed.
    device = """        int jt = blockIdx.x;
        int it = blockIdx.y;
        if constexpr (has_fusion && type == GGML_TYPE_Q4_K && J == 16) {
            if (ids_dst && gridDim.x != ntj.z) {
""" + "    " + _indices(bits).rstrip().replace("\n", "\n    ") + """
            }
        }
#endif // defined(GGML_USE_HIP)"""
    kernel = "mul_mat_q<type, J, fallback, prec_src1, has_fusion>"
    launch = f"        {kernel}<<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>"
    new = f"""        dim3 im_grid = block_nums_xy_tiling;
        if constexpr (has_fusion && type == GGML_TYPE_Q4_K && J == 16) {{
            if (cc == GGML_CUDA_CC_AMPERE_GA10X && args.ids_dst && nti == 8 && args.ntj > 0 && args.ntj <= 4096) {{
                im_grid = dim3(((args.ntj + {strip - 1}) / {strip}) * {8 * strip}, 1, ntzw);
            }}
        }}
        {kernel}<<<im_grid, block_dims, nbytes_shared, stream>>>"""
    if source.count(original) != 1 or source.count(launch) != 1:
        raise ValueError("ambiguous MMQ source anchors")
    return source.replace(original, device).replace(launch, new).encode()
