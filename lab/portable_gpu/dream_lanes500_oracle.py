"""Independent exact-integer subwarp oracle for paired Q4_K input groups."""

import numpy as np

from . import dream_lanes499_ir as decoder
from .dream_match import need


def pack(scale, minimum):
    """Eight unsigned six-bit pairs in the Q4_K 12-byte side channel."""
    need(
        scale.shape == minimum.shape
        and scale.shape[-1] == 8
        and all(v.dtype == np.uint8 and np.all(v < 64) for v in (scale, minimum)),
        "invalid scales",
    )
    lo, hi = np.split(scale, 2, axis=-1)
    first, second = np.split(minimum, 2, axis=-1)
    return np.concatenate(
        [
            lo | ((hi >> 4) << 6),
            first | ((second >> 4) << 6),
            (hi & 15) | ((second & 15) << 4),
        ],
        axis=-1,
    )


def operand(case):
    """A closed-form answer built before packing, without the GPU formula."""
    need(case.graph == -1 and 0 < case.width <= 16, "invalid lane fixture")
    # Keep both the final sum and every intermediate operation exact.
    row, step, g = np.indices((1024, 8, 8), dtype=np.int32)
    col = np.arange(case.width, dtype=np.int32)[:, None, None]
    s = (29 * row + 11 * step + 17 * g + g * step + 3) % 64
    m = (23 * row + 13 * step + 7 * g + 2 * g * row + 5) % 64
    x = 1 + (7 * row + 9 * step + 4 * g + g * step) % 15
    vals = 1 + (col * 3 + 5 * step[0] + 2 * g[0]) % 7
    y = np.where((g[0] + step[0] + col) % 3 == 0, -vals, vals)
    need(32 * (15 * 63 + 63) * 7 * 64 < 1 << 24 and np.all(y != 0), "rounding boundary")
    oracle = 32 * (
        y.reshape(case.width, 64).astype(np.int64)
        @ (s * x - m).reshape(1024, 64).T.astype(np.int64)
    )
    need(np.all(np.abs(oracle) < 1 << 24), "lossy result")
    packed = np.empty((1024, 8, 144), dtype=np.uint8)
    packed[:, :, :4] = [0, 60, 0, 60]
    packed[:, :, 4:16] = pack(s.astype(np.uint8), m.astype(np.uint8))
    groups = x[:, :, ::2] | (x[:, :, 1::2] << 4)
    packed[:, :, 16:] = np.repeat(groups, 32, axis=2)
    quantized = np.empty((16, case.width, 144), dtype=np.uint8)
    chunks = y.reshape(case.width, 16, 4).transpose(1, 0, 2)
    scales = quantized.view("<f2")
    scales[:, :, :8:2] = 1
    scales[:, :, 1:8:2] = 32 * chunks
    quantized[:, :, 16:] = np.repeat(chunks.astype(np.int8), 32, axis=2).view(np.uint8)
    return (
        case.header() + packed.tobytes() + quantized.tobytes(),
        oracle.astype("<f4").tobytes(),
    )


def changed(page, site):
    """Change one immediate supplier, or all for the original broad mutation."""
    p = page.program
    row = decoder.si.INST
    base = len(p.code) - row.size * len(p.entries)
    need(base > 0 and p.code[:4] == b"IM99", "foreign image")
    indices = tuple(i for i, op in enumerate(p.entries) if op == "Shuffle")
    need(
        type(site) is int and len(indices) == 56 and -1 <= site < len(indices),
        "missing lane",
    )
    result = bytearray(p.code)
    for i in indices if site == -1 else (indices[site],):
        offset = base + i * row.size
        parts = list(row.unpack_from(p.code, offset))
        need(
            parts[:4] == [decoder.si.OPS.index("Shuffle"), decoder.si.TRUE, 3, 0]
            and 0 <= parts[6] < 4
            and parts[-2:] == [0x1C1F, 0],
            "not a group broadcast",
        )
        parts[6] = (parts[6] + 1) % 4
        row.pack_into(result, offset, *parts)
    return bytes(result)
