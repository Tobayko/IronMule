"""Independent Q5 packing and FP32 reference. No model parameters or device calls."""

import numpy as np

from ironmule._experience_store import sha

from . import dream_expert_study as study
from .dream_match import need

cases = study.cases
ARMS = ("single", "paired4", "paired5", "joint")
NAMES = (*cases.ROUTES, "cross", "sparse")
STAGES = ("ids", "swiglu", "q8", "down", "merge")
OVERLAP = (0, 4, 8, 8, 4, 3)


def roster():
    rows = np.full((6, 2, 256), -1, dtype="<i4")
    for pos, k in enumerate(cases.ROUTES):
        rows[pos, :, :8] = cases.routes(k)
    rows[4, 0, :8] = [17 * i + 1 for i in range(8)]
    rows[4, 1, :8] = [17 * ((i + 3) % 8) + (1 if i % 2 else 136) for i in range(8)]
    rows[5, 0, :8] = [255, 0, 1, 17, 35, 68, 102, 119]
    rows[5, 1, :8] = [52, 255, 170, 102, 153, 119, 51, 86]
    for r, n in zip(rows, OVERLAP):
        a, b = map(set, r[:, :8])
        need(len(a) == len(b) == 8 and len(a & b) == n, "roster ambiguity")
    return rows


def weights():
    rng = np.random.Generator(np.random.PCG64(83))
    base = (8, 2048, 2)
    s, m = (cases.operand(rng, (*base, 8), (0, 64)) for _ in range(2))
    q = cases.operand(rng, (*base, 8, 32), (0, 32))
    w = np.empty((*base, 176), np.uint8)
    d = np.array([1 / 8192, 1 / 4096], dtype="<f2")
    w[..., :4] = d.view(np.uint8)
    w[..., 4:8] = s[..., :4] | ((s[..., 4:] >> 4) << 6)
    w[..., 8:12] = m[..., :4] | ((m[..., 4:] >> 4) << 6)
    w[..., 12:16] = (s[..., 4:] & 15) | ((m[..., 4:] & 15) << 4)
    w[..., 16:48] = np.packbits(q >> 4, axis=-2, bitorder="little").squeeze(-2)
    w[..., 48:] = ((q[..., ::2, :] & 15) | ((q[..., 1::2, :] & 15) << 4)).reshape(
        *base, 128
    )
    return w.tobytes(), (q, s, m, d.astype(np.float32))


def quantize(x):
    blocks = x.reshape(-1, 32)
    d = np.max(np.abs(blocks), axis=1, keepdims=True) / np.float32(127)
    r = np.divide(blocks, d, out=np.zeros_like(blocks), where=d != 0)
    # C roundf breaks ties away from zero. Avoid an additional FP32 add.
    values = np.copysign(np.floor(np.abs(r).astype(np.float64) + 0.5), r)
    need(np.all(np.abs(values) <= 127), "quantized range")
    codes = values.astype(np.int8)
    ds = np.hstack((d, d * codes.sum(axis=1, keepdims=True, dtype=np.float32))).astype(
        "<f2"
    )
    need(np.isfinite(ds).all(), "quantized scales")
    packed = np.hstack((ds.view(np.uint8), codes.view(np.uint8)))
    return packed, codes.astype(np.int32), ds[:, 0].astype(np.float32)


def project(weights, e, codes, d8):
    # Starting with unpacked integers, independently group each lane's
    # eight products for each of the two neighboring activation blocks.
    q, s, m, dm = weights
    x = q[e].reshape(2048, 2, 4, 2, 2, 4, 4)
    y = codes.reshape(2, 4, 2, 2, 4, 4)
    dot = (x * y).sum(axis=(-3, -1), dtype=np.int32)
    total = y.sum(axis=(-3, -1), dtype=np.int32)

    def term(integer, factor):
        scaled = (integer * factor[e].reshape(2048, 2, 4, 2, 1)).astype(
            np.float32
        ) * d8.reshape(2, 4, 2, 1)
        return scaled[:, :, :, 0] + scaled[:, :, :, 1]

    lanes = (term(dot, s) * dm[0] - term(total, m) * dm[1]).reshape(2048, 32)
    for delta in (16, 8, 4, 2, 1):
        lanes = lanes[:, :delta] + lanes[:, delta:]
    need(np.isfinite(lanes).all(), "unbounded down projection")
    return lanes[:, 0]


def views():
    packet, ref, _ = cases.inputs("compact")
    old = study.sealed()["compact.bin"]
    cases.parse(old, "compact", ref)
    up = (
        np.frombuffer(old, dtype="<f4")
        .reshape(4, 3, 8320)[0, 2, 64:-64]
        .reshape(2, 8, 512)
    )
    y = 1 + 128 * 36
    n = 8 * 4096 * 144
    gate = y + n + 8 * 512 * 4
    down, coeff = weights()
    mix = np.arange(1, 17, dtype="<f4").reshape(2, 8)
    mix /= mix.sum(axis=1, keepdims=True)
    layout = roster()
    raw = b"".join(
        [
            layout.tobytes(),
            packet[1:y],
            mix.tobytes(),
            packet[y : y + n],
            packet[gate : gate + n],
            down,
        ]
    )
    cache = {}
    waves = []
    for ids in layout:
        idx = ids[:, :8]
        expert = (idx // 17 + idx % 17) % 8
        selected = (idx // 17 + 3 * (idx % 17)) % 8
        a = up[np.arange(2)[:, None], expert]
        packed, values, d = quantize(a)
        output = np.empty((2, 8, 2048), dtype="<f4")
        for t, i in np.ndindex(2, 8):
            key = t, expert[t, i], selected[t, i]
            if key not in cache:
                sl = slice(16 * (8 * t + i), 16 * (8 * t + i + 1))
                cache[key] = project(coeff, selected[t, i], values[sl], d[sl])
            output[t, i] = cache[key]
        merge = output[:, 0] * mix[:, 0, None]
        for i in range(1, 8):
            merge += output[:, i] * mix[:, i, None]
        wave = []
        for label, v, width in zip(
            STAGES, (ids, a, packed, output, merge), (4, 4, 36, 4, 4)
        ):
            pad = bytes([0xA5]) * (64 * width)
            wave.extend(
                [
                    (label + " prefix", pad),
                    (label, v.tobytes()),
                    (label + " suffix", pad),
                ]
            )
        waves.append(wave)
    sums = [sha(dict(w)["merge"]) for w in waves]
    need(len(set(sums[:3])) == 1 and len(set(sums)) == 4, "insensitive routing")
    return raw, waves


def visits(mode, ids):
    need(type(mode) is int and mode in range(4), "unknown ablation")
    result = np.zeros((2, 2, 8, 9), dtype="<u4")
    for t, i in np.ndindex(2, 8):
        peer = np.where(ids[1 - t, :8] == ids[t, i])[0]
        need(len(peer) <= 1, "duplicate peer")
        for proj in range(2):
            paired = len(peer) and mode & (1 << proj)
            # Per token/rank, 256*32*4 Q4 or 1024*32*1 Q5 lane iterations.
            result[proj, t, i, 1 + peer[0] if paired else 0] = (
                32768 if paired else 65536
            )
    return result


def frames(waves, mode):
    for name, row, wave in zip(NAMES, roster(), waves, strict=True):
        for stage, blob in wave:
            yield name, stage, blob
        yield name, "visits", visits(mode, row).tobytes()


def verify(data, waves, mode):
    offset = 0
    receipts = []
    for name, label, expected in frames(waves, mode):
        part = data[offset : offset + len(expected)]
        if part != expected:
            first = next(
                (i for i, (a, b) in enumerate(zip(part, expected)) if a != b), len(part)
            )
            if label == "q8":
                label += (
                    " scale"
                    if first % 36 < 2
                    else " sum"
                    if first % 36 < 4
                    else " code"
                )
            raise ValueError(f"{name} {label} mismatch at byte {first}")
        if label == "visits":
            receipts.append(
                np.frombuffer(part, dtype="<u4").reshape(2, -1).sum(axis=1).tolist()
            )
        offset += len(part)
    need(offset == len(data), "trailing host frame")
    return {"arm": ARMS[mode], "sha256": sha(data), "visits_by_wave": receipts}
