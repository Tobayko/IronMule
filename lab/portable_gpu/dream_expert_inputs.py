"""Pack exact dyadic Q4_K and Q8_1 fixtures from independent integer operands."""

import numpy as np
from ironmule._experience_store import sha

from .dream_match import need

ROWS = 512
K = 2048
SLOTS = 8
GUARD = 64
EMPTY = -7777.75
MODES = ("compact", "padded")
ROUTES = ("none", "half", "all", "rotated")
OUTS = ("up", "gate", "fused")


def layout(mode):
    need(mode in MODES, "layout")
    if mode == "compact":
        return {
            "ids": 256,
            "row": 8,
            "x": 4096,
            "channels": 1,
            "y": 64,
            "ycol": 64,
            "dst": 512,
            "dcol": 4096,
            "bias": False,
        }
    return {
        "ids": 11,
        "row": 9,
        "x": 4613,
        "channels": 8,
        "y": 67,
        "ycol": 539,
        "dst": 520,
        "dcol": 4165,
        "bias": True,
    }


def routes(kind):
    need(kind in ROUTES, "route family")
    first = list(range(8))
    if kind == "rotated":
        second = [(i + 1) % 8 for i in first]
    else:
        overlap = {"none": 0, "half": 4, "all": 8}[kind]
        second = [i if i < overlap else 8 + i for i in first]
    return [[17 * j for j in indices] for indices in (first, second)]


def ids(mode, kind):
    values = np.full((2, layout(mode)["ids"]), -1, dtype="<i4")
    values[:, :8] = routes(kind)
    return values.tobytes()


def validate_ids(raw, mode, kind):
    need(
        type(raw) is bytes and raw == ids(mode, kind),
        "unexpected expert route or ID padding",
    )


def operand(rng, shape, limits):
    return rng.integers(*limits, size=shape, dtype=np.int32)


def weights(rng):
    # Generate unpacked coefficients first. The oracle never decodes packed data.
    base = (SLOTS, ROWS, K // 256)
    scales, mins = (operand(rng, (*base, 8), (0, 64)) for _ in range(2))
    q = operand(rng, (*base, 8, 32), (0, 16))
    d = operand(rng, (*base, 2), (1, 3))
    packed = np.empty((*base, 144), np.uint8)
    packed[..., :4] = (d / 1024).astype("<f2").view(np.uint8)
    packed[..., 4:8] = scales[..., :4] | ((scales[..., 4:] >> 4) << 6)
    packed[..., 8:12] = mins[..., :4] | ((mins[..., 4:] >> 4) << 6)
    packed[..., 12:16] = (scales[..., 4:] & 15) | ((mins[..., 4:] & 15) << 4)
    packed[..., 16:] = (q[..., 0::2, :] | (q[..., 1::2, :] << 4)).reshape(*base, 128)
    up = (scales * d[..., 0, None])[..., None] * q
    neg = (mins * d[..., 1, None])[..., None]
    return (
        packed.tobytes(),
        (up - neg).reshape(SLOTS, ROWS, K),
        (up + neg).reshape(SLOTS, ROWS, K),
    )


def inputs(mode):
    l = layout(mode)
    rng = np.random.Generator(np.random.PCG64(82000 + MODES.index(mode)))
    base = (2, l["channels"], 64)
    values = operand(rng, (*base, 32), (-3, 4))
    values[..., 0] = np.where(np.arange(64) % 2, 127, -128)
    scale = operand(rng, (*base, 1), (1, 3))
    packed = np.empty((*base, 36), np.uint8)
    packed[..., :2] = (scale / 128).astype("<f2").view(np.uint8)
    packed[..., 2:4] = (
        (values.sum(axis=-1, keepdims=True) * scale / 128).astype("<f2").view(np.uint8)
    )
    packed[..., 4:] = values
    y = (values * scale).reshape(2, l["channels"], K)
    parts = [packed.tobytes()]
    # Exactness bound covers both positive and negative contributions,
    # before cancellation and for every order of FP32 summation.
    projections = []
    bound = 0
    for _ in range(2):
        data, w, absolute = weights(rng)
        bias = (
            operand(rng, (8, ROWS), (-80, 81))
            if l["bias"]
            else np.zeros((8, ROWS), dtype=np.int32)
        )
        parts.extend((data, (bias / 1024).astype("<f4").tobytes()))
        result = np.empty((2, 8, 8, ROWS), dtype=np.float32)
        for t in range(2):
            for slot in range(SLOTS):
                act = y[t, slot % l["channels"]]
                if l["channels"] == 1 and slot > 0:
                    result[t, slot] = result[t, 0]
                    continue
                total = w @ act + bias * 128
                limit = absolute @ np.abs(act) + np.abs(bias) * 128
                bound = max(bound, int(limit.max()))
                result[t, slot] = total.astype(np.float32) / (1 << 17)
        projections.append(result)
    need(0 < bound < 1 << 24, "inexact FP32 reference")
    packet = b"".join(
        [bytes([MODES.index(mode)]), *parts, *(ids(mode, k) for k in ROUTES)]
    )
    reference = {}
    for kind in ROUTES:
        mapped = np.array(routes(kind)) // 17 % 8
        u, g = (x[np.arange(2)[:, None], np.arange(8), mapped] for x in projections)
        fused = u.astype(np.float64) * g / (1 + np.exp(-g.astype(np.float64)))
        reference[kind] = (u, g, fused)
    return packet, reference, bound


def parse(raw, mode, ref):
    l = layout(mode)
    size = GUARD * 2 + 2 * l["dcol"]
    count = len(ROUTES) * len(OUTS) * size
    need(len(raw) == 4 * count, "worker frame length")
    frames = np.frombuffer(raw, dtype="<f4").reshape(len(ROUTES), len(OUTS), size)
    active = (
        GUARD
        + np.arange(2)[:, None, None] * l["dcol"]
        + np.arange(8)[:, None] * l["dst"]
        + np.arange(ROWS)
    )
    guard = np.ones(size, dtype=bool)
    guard[active] = False
    need(
        int((~guard).sum()) == 2 * 8 * ROWS and np.all(frames[:, :, guard] == EMPTY),
        "output guard",
    )
    values = frames[:, :, active]
    need(np.isfinite(values).all(), "nonfinite result")
    for pos, kind in enumerate(ROUTES):
        for j in (0, 1):
            need(
                values[pos, j].tobytes() == ref[kind][j].astype("<f4").tobytes(),
                "projection mismatch",
            )
        target = ref[kind][2]
        need(
            np.all(np.abs(values[pos, 2] - target) <= 2e-7 + 5e-7 * np.abs(target)),
            "SwiGLU mismatch",
        )
    need(
        frames[0].tobytes() == frames[1].tobytes() == frames[2].tobytes(),
        "overlap changed arithmetic",
    )
    need(
        np.array_equal(values[0, :, 0], values[3, :, 0])
        and np.all(np.any(values[0, :, 1] != values[3, :, 1], axis=-1)),
        "inactive routing probe",
    )
    return {
        "frames": sha(raw),
        "values": int(values.size),
        "guards": int(frames.size - values.size),
        "cases": [sha(v.tobytes()) for v in values],
    }
