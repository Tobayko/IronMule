"""Non-exported CPU challenge inputs, including the original hidden states.

The reference uses the logical (unpacked) GGUF values, an independent Q8_K
encoder, scalar fmaf, and a separate layout oracle for the repacked blocks.
The only public material is digests and load statistics.
"""

import hashlib
import json
import os
import stat
from collections import Counter
from struct import pack

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_bank278 as captured
from . import dream_vertical299 as old
from .dream_match import need

SEED = "8a671c0cb7221e91364f88e877e989ffa5d7e0c321cf5b98faa372710cba615f"
FRAMES = "a6163f817057db782a6d9baf1a679f9084c73960d10b7e4eb129fc60209b6f25"
PANEL = 128
REAL = range(48)
JOIN = range(48, 56)
TRAIN = range(56, 92)
BLIND = range(92, 128)
HALF_BYTES = 256 * 8 * 144
PROJECTIONS = tuple(
    start for up, gate, _ in captured.weights.host.OFFSETS[:3] for start in (gate, up)
)
SPLITS = ((7, 9), (10, 6), (2, 14), (1, 3), (5, 12), (13, 8))
Q8 = np.dtype([("d", "<f4"), ("q", "i1", (256,)), ("s", "<i2", (16,))])
NAMES = ("spread", "mixed", "hot", "burst", "shift", "sparse")


def lengths(book):
    need(sha(encode(book) + b"\n") == old.MANIFEST, "different exclusions")
    used = {row["tokens"] for row in book["panels"]}
    pool = sorted(
        set(range(2, 129)) - used, key=lambda n: sha(bytes.fromhex(SEED) + bytes([n]))
    )
    need(len(pool) >= 72, "no distinct holdout")
    return pool[:72]


def synthetic(k, n):
    need(
        type(k) is int and 0 <= k < 72 and type(n) is int and 2 <= n <= 128,
        "foreign challenge",
    )
    a, b = SPLITS[(k // 6) % 6]
    cut = max(1, min(n - 1, n * a // (a + b)))
    mode = k % 6
    key = hashlib.shake_256(bytes.fromhex(SEED) + bytes([k, n])).digest(128 + 4 * n)
    ranks = bytearray()
    for i in range(n):
        pos = (
            8 * i,
            17 * i if i < cut else key[0] + i // 4,
            i // 32,
            16 * (i // 11) + key[2] if i % 11 < 8 else key[16 + i],
            i // 2 if i < cut else key[3] + 7 * i,
            key[16 + i],
        )[mode]
        stride = key[5] | 1
        ranks.extend((key[7] + stride * (pos + j)) & 255 for j in range(8))
    data = hashlib.shake_256(key + b"values").digest(n * 2048 * 2)
    x = np.frombuffer(data, "<i2").astype("<f4").reshape(n, 2048) * np.float32(2**-13)
    # Include all-zero blocks and ties for the first signed maximum.
    x[::5, :256] = 0
    x[::3, 256:260] = [127, -127, 0.5, -1.5]
    x[1::3, 256:260] = [-127, 127, 1.5, -0.5]
    return [NAMES[mode], k, a, b, cut], (k // 2 + k % 3) % 3, bytes(ranks), x


def cases(report, archives, frames, book):
    need(sha(encode(report) + b"\n") == FRAMES, "different FP32 evidence")
    real = []
    source = captured.maps(report, archives, frames)
    for i in REAL:
        tag, layer, ids, _, x = next(source)
        real.append((tag, layer, ids, x))
        yield tag, layer, ids, x
    for j in range(8):
        layer = (2 * j + 1) % 3
        group = {(r[0][0], r[0][1], r[0][2], r[0][3]): r for r in real if r[1] == layer}
        a = group["equal", j % 2, (j // 2) % 2, j // 4]
        b = group["mixed", (j // 2) % 2, j % 2, 1 - j // 4]
        need(len(a[3]) == 110 and len(b[3]) == 52, "wrong paired positions")
        yield (
            ["join", j],
            layer,
            a[2][-440:] + b[2][:208],
            np.concatenate((a[3][-55:], b[3][:26])),
        )
    for k, n in enumerate(lengths(book)):
        yield synthetic(k, n)


def quantize(x):
    need(
        x.dtype == np.dtype("<f4")
        and 2 <= len(x) <= 128
        and x.shape == (len(x), 2048)
        and np.isfinite(x).all(),
        "input shape",
    )
    a = x.reshape(-1, 8, 256)
    sign = np.take_along_axis(a, np.abs(a).argmax(axis=2)[:, :, None], axis=2)[:, :, 0]
    ratio = np.zeros_like(sign)
    np.divide(np.float32(-127), sign, out=ratio, where=sign != 0)
    out = np.zeros(a.shape[:2], dtype=Q8)
    np.divide(np.float32(1), ratio, out=out["d"], where=ratio != 0)
    codes = np.minimum(127, np.rint(a * ratio[:, :, None]))
    need(
        Q8.itemsize == 292 and codes.min() >= -127 and np.isfinite(out["d"]).all(),
        "Q8 range",
    )
    out["q"] = codes.astype("i1")
    out["s"] = out["q"].reshape(len(x), 8, 16, 16).sum(axis=-1)
    return out


def coefficients(raw):
    a, b, c = np.split(raw[..., 4:16], 3, axis=-1)
    scale = np.concatenate((a & 63, ((a >> 6) << 4) | (c & 15)), axis=-1)
    minimum = np.concatenate((b & 63, ((b >> 6) << 4) | (c >> 4)), axis=-1)
    return scale, minimum


def layout(bank):
    """Output order is expert, strip of 8 channels, K block, 1152 bytes."""
    need(bank.shape == (256, 256, 8, 144) and bank.dtype == np.uint8, "bank extent")
    digest = hashlib.sha256()
    for part in np.split(bank, 16):
        rows = part.reshape(-1, 8, 8, 144).transpose(0, 2, 1, 3)
        s, m = coefficients(rows)
        s = s.swapaxes(-1, -2)
        m = m.swapaxes(-1, -2)
        scales = np.concatenate(
            (
                s[..., :4] | ((s[..., 4:] & 48) << 2),
                m[..., :4] | ((m[..., 4:] & 48) << 2),
                (s[..., 4:] & 15) | ((m[..., 4:] & 15) << 4),
            ),
            axis=-1,
        )
        packed = np.concatenate(
            (
                rows[..., :4]
                .reshape(-1, 8, 8, 2, 2)
                .transpose(0, 1, 3, 2, 4)
                .reshape(-1, 8, 32),
                scales.reshape(-1, 8, 96),
                rows[..., 16:]
                .reshape(-1, 8, 8, 16, 8)
                .transpose(0, 1, 3, 2, 4)
                .reshape(-1, 8, 1024),
            ),
            axis=-1,
        )
        need(packed.shape == (512, 8, 1152), "stride")
        digest.update(packed.tobytes())
    return digest.hexdigest()


def samples(index, ids, bank, y):
    # Only the standard system math library is used; generated code is never loaded here.
    import ctypes as c

    fma = c.CDLL("libm.so.6").fmaf
    fma.restype = c.c_float
    fma.argtypes = (c.c_float,) * 3
    result = []
    for j in range(16):
        slot = (37 * index + 71 * j + 5) % len(ids)
        channel = (89 * index + 29 * j + 3) % 256
        row = bank[ids[slot], channel]
        x = row[:, 16:].reshape(8, 4, 32)
        q = np.stack((x & 15, x >> 4), axis=2).reshape(8, 8, 32).astype("<i4")
        s, m = coefficients(row)
        values = y[slot // 8]["q"].reshape(8, 8, 32).astype("<i4")
        sums = values.sum(axis=2)
        dot = ((q * values).sum(axis=2) * s).sum(axis=1)
        bias = (sums * m).sum(axis=1)
        factors = (
            row[:, :4].copy().view("<f2").astype("<f4") * y[slot // 8]["d"][:, None]
        )
        high = low = 0.0
        for k in range(8):
            high = fma(float(factors[k, 0]), int(dot[k]), high)
            low = fma(float(factors[k, 1]), int(bias[k]), low)
        result.append(np.float32(high - low))
    return sha(np.array(result, dtype="<f4").tobytes())


def generate(path, raw, archives, frames, book):
    report = json.loads(raw["frames276.json"])
    gg = captured.weights
    descriptors = gg.layout(raw["directory.bin"])
    packet = bytearray(pack("<4i", 307, PANEL, 256, 2048))
    atlas = []
    side = []
    for i, (tag, layer, ids, x) in enumerate(cases(report, archives, frames, book)):
        y = quantize(x)
        n = len(x)
        counts = Counter(ids)
        need(
            n * 8 == len(ids)
            and all(len(set(ids[p : p + 8])) == 8 for p in range(0, len(ids), 8)),
            "duplicate rank",
        )
        projection = 2 * layer + ((i // 3 + i % 3) % 2)
        geometry = sorted(Counter(counts.values()).items())
        atlas.append(
            {
                "case": tag,
                "tokens": n,
                "projection": projection,
                "slots": len(ids),
                "experts": len(counts),
                "frequency": geometry,
                "ids": sha(ids),
                "fp32": sha(x.tobytes()),
                "quantized": sha(y.tobytes()),
            }
        )
        side.append((ids, y))
        packet += pack("<3i", i, projection, n) + ids + x.tobytes()
    need(
        len(atlas) == PANEL and len({r["quantized"] for r in atlas}) == PANEL,
        "aliased input",
    )
    banks = []
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        first = os.fstat(fd)
        need(
            stat.S_ISREG(first.st_mode)
            and first.st_size == gg.weights.SIZE
            and hashlib.file_digest(f, "sha256").hexdigest() == gg.weights.EXCERPT
            and os.pread(fd, len(descriptors), 10943439) == descriptors,
            "unproven GGUF",
        )
        for p, start in enumerate(PROJECTIONS):
            half = (p // 2 + p % 2) % 2
            data = b"".join(
                os.pread(fd, HALF_BYTES, start + (2 * e + half) * HALF_BYTES)
                for e in range(256)
            )
            bank = np.frombuffer(data, np.uint8).reshape(256, 256, 8, 144)
            banks.append(
                {"base": start, "half": half, "raw": sha(data), "packed": layout(bank)}
            )
            for i, rec in enumerate(atlas):
                if rec["projection"] == p:
                    ids, y = side[i]
                    rec["sample"] = samples(i, ids, bank, y)
        last = os.fstat(fd)
        need(
            (last.st_ino, last.st_size, last.st_ctime_ns, last.st_mtime_ns)
            == (first.st_ino, first.st_size, first.st_ctime_ns, first.st_mtime_ns),
            "changed excerpt",
        )
    return bytes(packet), {
        "inputs": atlas,
        "weights": banks,
        "excerpt": gg.weights.EXCERPT,
        "activation_source": report["frames"],
        "book": old.MANIFEST,
        "size": len(packet),
        "vectors": sha(packet),
        "study": SEED,
        "permit": False,
    }
