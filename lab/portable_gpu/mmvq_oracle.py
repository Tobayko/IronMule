"""Independent integer reference and strict frame decoder for the frozen MMVQ probe."""
from __future__ import annotations

import struct
from functools import lru_cache

from ironmule import wave_policy

# type, K, rows, activation channels, SwiGLU, bias, extra shared expert
SHAPES = ((12, 2048, 512, 1, True, False, False),
          (13, 512, 2048, 8, False, False, False),
          (14, 512, 65, 8, True, True, False),
          (12, 256, 65, 1, True, False, True),
          (13, 512, 16, 8, False, False, False))
CASES = tuple((cols, *shape) for cols in (2, 3, 4, 8) for shape in SHAPES)
FRAME = struct.Struct("<11I")
VALUES = sum(cols*rows*(8+shared) for cols, _, _, rows, _, _, _, shared in CASES)
SIZE = 4*VALUES + FRAME.size*len(CASES)


@lru_cache(maxsize=1)
def expected():
    """No packed data or C++ output enters the expected values."""
    import numpy as np

    result = []
    for cols, kind, depth, rows, channels, fused, bias, shared in CASES:
        token = np.arange(cols)[:, None]
        slot = np.arange(8+shared)[None, :]
        ids = (3*token + 5*slot + 1) % 11
        if shared:
            ids[:, -1] = 11
        # Every 32-value group has one +127, one -127 and thirty equal
        # integers. Q8_1 round-trips exactly, with scale 1/256.
        group = np.arange(depth//32)
        t, ch = token[:, :, None], (slot % channels)[:, :, None]
        y = 30 * ((7*group + 13*t + 3*ch + group*t + group*ch*2) % 17 - 8)
        y = y.reshape(cols, 8+shared, depth//256, 4, 2).sum(axis=3)
        row = np.arange(rows)[:, None]
        block = np.arange(depth//256)
        expert = np.arange(12)[:, None, None]
        partial = []
        for salt in ((1, 2) if fused else (1,)):
            n = 19*row + 37*expert + 53*block + 11*salt + 3*row*block + 5*expert*row
            modulus = {12: 16, 13: 32, 14: 64}[kind]
            low = (n ^ (n//16)) % modulus - modulus//2
            high = low if kind == 14 else (7*n + 5 + n//8) % modulus - modulus//2
            weights = np.stack((low, high), axis=-1)
            acc = np.einsum("tsrki,tski->tsr", weights[ids], y)
            if bias:
                index = ids[:, :, None]*rows + np.arange(rows)
                period = 13 if salt == 1 else 11
                acc += (index % period - period//2)*512
            partial.append(acc/32768.)
        values = partial[0]
        if fused:
            values = values * partial[1] / (1. + np.exp(-partial[1]))
        result.append(np.concatenate((values[:, :8].ravel(), values[:, 8:].ravel())).astype("<f4").tobytes())
    return tuple(result)


def frames(plan, device):
    """Predict the measured grid from the plan, independently of the worker."""
    plan = plan or {}
    mapped = "stripe_map" in plan
    dispatch = dict(zip(wave_policy.COLUMNS, plan.get("stripe_map", [0]*3), strict=True))
    result = []
    for cols, kind, _, rows, _, _, _, shared in CASES:
        width = dispatch.get(cols, 0)
        grid = [0]*3
        counted = 0
        if device:
            blocks = (rows + plan.get("rows", 2) - 1)//plan.get("rows", 2)
            stripe = width if mapped else plan.get("stripe", 0)
            x = min(stripe, blocks) if stripe else blocks
            grid = [x, 8+shared, (blocks+x-1)//x]
            counted = int(mapped and grid[2] > 1)
        result.append([kind, rows, cols, width, *grid, counted, 0, counted, counted])
    return result


def validate(values):
    """Check the unfused path exactly. Only SwiGLU allows fast-math error."""
    import numpy as np

    if len(values) != VALUES*4:
        raise ValueError("wrong MMVQ output length")
    pos = 0
    for case, buf in zip(CASES, expected(), strict=True):
        actual = np.frombuffer(values, dtype="<f4", count=len(buf)//4, offset=pos)
        target = np.frombuffer(buf, dtype="<f4")
        pos += len(buf)
        if not np.isfinite(actual).all() or (not case[5] and not np.array_equal(actual, target)):
            raise ValueError("nonfinite or incorrect MMVQ projection")
        if case[5] and not np.all(np.abs(actual-target) <= 2e-7+3e-5*np.abs(target)):
            raise ValueError("incorrect MMVQ fusion")


def parse(raw, plan, device):
    if len(raw) != SIZE:
        raise ValueError("wrong MMVQ worker frame length")
    pos, records, values = 0, [], []
    for frame, ref in zip(frames(plan, device), expected(), strict=True):
        received = list(FRAME.unpack_from(raw, pos))
        if received != frame:
            raise ValueError("wrong MMVQ grid or graph counter")
        pos += FRAME.size
        values.append(raw[pos:pos+len(ref)])
        pos += len(ref)
        records.append(received)
    data = b"".join(values)
    validate(data)
    return records, data
