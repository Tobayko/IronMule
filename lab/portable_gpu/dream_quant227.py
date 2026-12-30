"""Decode the original quantized rows without depending on the SIMD layout."""

from fractions import Fraction as F
from hashlib import sha256

import numpy as np

from . import dream_quant226 as plan
from . import dream_round221 as numbers
from .dream_match import need

Q4 = np.dtype(
    [("d", "<f2"), ("minimum", "<f2"), ("scales", "u1", 12), ("qs", "u1", 128)]
)
Q8 = np.dtype([("d", "<f4"), ("qs", "i1", 256), ("sums", "<i2", 16)])


def decode_weights(raw):
    need(type(raw) is bytes and len(raw) == plan.WEIGHT_BYTES, "weight length")
    w = np.frombuffer(raw, Q4).reshape(plan.CHANNELS, plan.BLOCKS)
    need(
        len(set(np.frombuffer(raw, "S1152").tolist())) == plan.CHANNELS,
        "duplicate channel",
    )
    d = w["d"].astype(np.float32)
    dm = w["minimum"].astype(np.float32)
    need(
        np.all(np.isfinite(d) & np.isfinite(dm) & (d > 0) & (dm > 0)),
        "degenerate scales",
    )
    s, m, top = np.split(w["scales"], 3, axis=-1)
    scale = np.concatenate((s & 63, (s >> 6) * 16 + (top & 15)), axis=-1)
    minimum = np.concatenate((m & 63, (m >> 6) * 16 + (top >> 4)), axis=-1)
    bits = w["qs"].reshape(plan.CHANNELS, plan.BLOCKS, 4, 32)
    q = np.stack((bits & 15, bits >> 4), axis=3).reshape(
        plan.CHANNELS, plan.BLOCKS, 8, 32
    )
    return w, d, dm, scale, minimum, q


def interleave(weights, offset):
    """Build the 8×8 packing with channel-major source and group-major destination."""
    w, _, _, s, m, _ = weights
    order = (np.arange(plan.CHANNELS) + offset) % plan.CHANNELS

    def rows(x):
        data = x[order]
        return data.reshape(64, 8, 8, -1).swapaxes(1, 2)

    result = np.empty((64, 8, 1152), dtype=np.uint8)
    for start, key in ((0, "d"), (16, "minimum")):
        result[:, :, start : start + 16] = (
            np.ascontiguousarray(rows(w[key])).view("u1").reshape(64, 8, 16)
        )
    a = rows(s).swapaxes(-1, -2)
    b = rows(m).swapaxes(-1, -2)
    packed = np.concatenate(
        (
            a[..., :4] + (a[..., 4:] // 16) * 64,
            b[..., :4] + (b[..., 4:] // 16) * 64,
            (a[..., 4:] % 16) + 16 * (b[..., 4:] % 16),
        ),
        axis=-1,
    )
    result[:, :, 32:128] = packed.reshape(64, 8, 96)
    result[:, :, 128:] = (
        rows(w["qs"]).reshape(64, 8, 8, 16, 8).swapaxes(2, 3).reshape(64, 8, 1024)
    )
    return result.tobytes()


def verify_banks(weights, digests):
    need(len(digests) == 32 * 256, "short bank proof")
    # Rotations with identical starting lane differ by whole packs only.
    images = [interleave(weights, i) for i in range(8)]
    for e in range(256):
        group, lane = divmod((73 * e) % plan.CHANNELS, 8)
        offset = group * plan.BLOCKS * 1152
        data = images[lane]
        actual = sha256(data[offset:] + data[:offset]).digest()
        need(actual == digests[32 * e : 32 * (e + 1)], "different GGML packing")


def decode_activations(raw, source):
    need(
        type(raw) is bytes
        and len(raw) == plan.INPUT_BYTES
        and len(source) == plan.ROWS * plan.WIDTH,
        "activation length",
    )
    y = np.frombuffer(raw, Q8).reshape(plan.ROWS, plan.BLOCKS)
    d = y["d"]
    q = y["qs"]
    sums = q.reshape(-1, 16).sum(1, dtype=np.int32)
    need(np.array_equal(sums, y["sums"].ravel()), "stale block sums")
    # Independent reference, including GGML's first occurrence tie breaker.
    values = (
        np.frombuffer(source, dtype=np.uint8).reshape(-1, plan.WIDTH).astype(np.int32)
        - 128
    )
    values *= 1 + (np.arange(plan.WIDTH, dtype=np.int32) // 32) % 13
    x = (values.astype(np.float32) * np.float32(2**-12)).reshape(-1, 256)
    peak = x[np.arange(len(x)), np.abs(x).argmax(axis=1)]
    active = peak != 0
    inverse = np.divide(np.float32(-127), peak, out=np.zeros_like(peak), where=active)
    expect = np.divide(np.float32(1), inverse, out=np.zeros_like(peak), where=active)
    qs = np.minimum(np.rint(x * inverse[:, None]), 127)
    need(
        np.array_equal(expect.view("u4"), d.ravel().view("u4"))
        and np.array_equal(qs, q.reshape(-1, 256)),
        "Q8 quantization disagreement",
    )
    return d, q.reshape(plan.ROWS, plan.BLOCKS, 8, 32), int(np.sum(~active))


def fused(term, scale, acc):
    """RNE binary32 FMA, with exact fallback on binary64 midpoint ties.

    The product of two finite binary32 values is exact in binary64. Rounding
    its sum with a binary32 number to binary64 first can change the binary32
    answer only on a midpoint. Resolve these with rational arithmetic.
    """
    factor = term.astype(np.float32)
    x = factor.astype(np.float64) * scale
    total = x + acc
    out = total.astype(np.float32)
    need(
        np.all(np.isfinite(out))
        and np.all((total == 0) | (np.abs(total) >= 2.0**-126)),
        "unsupported FMA range",
    )
    midpoint = (total.view(np.uint64) & ((1 << 29) - 1)) == 1 << 28
    for i, j in zip(*np.nonzero(midpoint), strict=True):
        exact = F(float(x[i, j])) + F(float(acc[i, j]))
        out[i, j] = float(numbers.f32(exact))
    return out


def basis(weights, y):
    """Direct integer products over unpacked coordinates. No packed sums or routes."""
    _, d, dm, s, m, q = weights
    dy, v, _ = y
    primary = np.zeros((len(dy), len(d)), np.float32)
    minimum = np.zeros_like(primary)
    for b in range(plan.BLOCKS):
        dot = np.zeros_like(primary, dtype=np.int32)
        offset = np.zeros_like(dot)
        for g in range(8):
            vector = v[:, b, g].astype(np.int32)
            mat = q[:, b, g].astype(np.int32)
            dot += (vector @ mat.T) * s[:, b, g]
            offset += vector.sum(axis=1, dtype=np.int32)[:, None] * m[:, b, g]
        primary = fused(dot, dy[:, b, None] * d[None, :, b], primary)
        minimum = fused(offset, dy[:, b, None] * dm[None, :, b], minimum)
    out = primary - minimum
    need(
        np.all(np.isfinite(out)) and np.all((out == 0) | (np.abs(out) >= 2.0**-126)),
        "unsupported output",
    )
    return np.ascontiguousarray(out, dtype="<f4")
