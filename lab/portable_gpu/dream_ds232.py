"""Direct-coordinate DS4 reference. No per-lane operations or GPU access."""

from hashlib import sha256, shake_256

import numpy as np

from ironmule._experience_store import sha

from .dream_match import need

CASES = (
    (110, 2048, 2048, True),
    (110, 512, 512, False),
    (17, 512, 260, True),
    (17, 512, 132, False),
)
EXTENT = 16 + sum(n * 8 * (padded // 128) * 32 for n, padded, _, _ in CASES) + 2304
LIMIT = np.float32(127 * 2.0**-128)


def stimuli(image, count):
    """Mix zero, signed zero, tiny, boundary, exact tie and ordinary groups."""
    key = bytes.fromhex(image)
    need(len(key) == 32 and count > 0 and count % 32 == 0, "invalid source")
    raw = shake_256(b"ds4:v232/" + key + count.to_bytes(4, "little")).digest(2 * count)
    x = np.frombuffer(raw, "<i2").astype("<f4").reshape(-1, 32) * np.float32(2**-10)
    x[0::19] = 0
    x[0::19, ::2] = -0.0
    for i, peak in enumerate(
        (
            np.float32(2.0**-149),
            np.float32(2.0**-126),
            np.nextafter(LIMIT, np.float32(0)),
            LIMIT,
            np.nextafter(LIMIT, np.float32(1)),
            np.float32(2.0**-121),
        ),
        1,
    ):
        # Both endpoints of each group must be signed. Alternate the peak lane.
        group = x[i::19]
        group[:] = 0
        group[:, i * 4] = peak
        group[:, 31 - i * 4] = -peak
        group[:, (i + 1) % 4] = peak / np.float32(2)
    x[7::19, :5] = [127, 0.5, -0.5, 1.5, -1.5]
    x[8::19] = np.float32(-0.125)
    x[9::19] = np.float32(0.125)
    return x.ravel()


def inputs(image):
    for tokens, padded, actual, scatter in CASES:
        size = tokens * 8
        salt = bytes.fromhex(image) + bytes([tokens, scatter])
        keys = shake_256(salt).digest(8 * size)
        ids = np.frombuffer(keys, "<u8").argsort(kind="stable").astype("<i4")
        count = tokens if scatter else size
        # The shaping below works even if the last row is not a full group.
        total = count * actual
        x = stimuli(image, (total + 31) // 32 * 32)[:total].reshape(count, actual)
        yield ids, x, padded, scatter


def menu(image):
    return (
        b"".join(ids.tobytes() + x.tobytes() for ids, x, _, _ in inputs(image))
        + stimuli(image, 2048).tobytes()
    )


def quantize(groups):
    need(
        groups.dtype == np.dtype("<f4")
        and groups.ndim == 2
        and groups.shape[1] == 32
        and np.all(np.isfinite(groups))
        and np.max(np.abs(groups)) <= 1024,
        "outside input contract",
    )
    peak = np.max(np.abs(groups), axis=1)
    tiny = (peak > 0) & (peak <= LIMIT)
    # Normalize tiny groups by their *individual* exponent. This does not depend
    # on the emitter's fixed lift. Use direct arithmetic for all defined inputs.
    shift = np.where(tiny, -np.frexp(peak)[1], 0)
    normalized = np.ldexp(groups, shift[:, None])
    maximum = np.ldexp(peak, shift)
    inv = np.divide(
        np.float32(127), maximum, where=maximum != 0, out=np.zeros_like(peak)
    )
    d = np.ldexp(
        np.divide(np.float32(1), inv, where=inv != 0, out=np.zeros_like(inv)), -shift
    )
    v = normalized * inv[:, None]
    base = np.trunc(np.abs(v))
    q = np.copysign(base + (np.abs(v) - base >= 0.5), v)
    need(np.all(np.isfinite(q)) and np.max(np.abs(q)) <= 127, "nonfinite conversion")
    summed = q.astype(np.int32).sum(axis=1).astype(np.float32) * d
    ds = np.stack([d, summed], axis=1).astype("<f2")
    need(np.all(np.isfinite(ds)), "nonfinite metadata")
    return (
        q.astype("i1"),
        ds,
        {
            "zero": int(np.sum(peak == 0)),
            "tiny": int(np.sum(tiny)),
            "regular": int(np.sum(peak > LIMIT)),
        },
    )


def regular(ids, x, padded, scatter):
    need(
        ids.dtype == np.dtype("<i4")
        and ids.ndim == 1
        and len(ids) == len(x) * (8 if scatter else 1)
        and np.array_equal(np.sort(ids), np.arange(len(ids))),
        "invalid row map",
    )
    a = np.pad(x, ((0, 0), (0, padded - x.shape[1])))
    q, ds, hist = quantize(a.reshape(-1, 32))
    blocks = np.concatenate(
        [ds.view("u1").reshape(len(x), -1, 16), q.view("u1").reshape(len(x), -1, 128)],
        axis=2,
    )
    order = np.argsort(ids) // 8 if scatter else ids
    ordered = np.ascontiguousarray(blocks[order].swapaxes(0, 1)).reshape(-1, 144)
    return b"".join(sha256(b).digest() for b in ordered), hist


def interleave(x):
    """Independent 16-byte vector coordinates, eight columns per group."""
    q, ds, hist = quantize(x.reshape(-1, 32))
    need(len(q) == 64, "few columns")
    payload = np.empty((4, 8, 4, 4, 4), dtype="u1")
    metadata = np.empty((4, 4, 2, 2, 4), dtype="u1")
    for col in range(8):
        for g in range(8):
            row = 8 * col + g
            for i in range(8):
                payload[g // 2, col, i % 4, 2 * (g % 2) + i // 4] = q[row].view("u1")[
                    4 * i : 4 * i + 4
                ]
            metadata[col // 2, g // 2, g % 2, col % 2] = ds[row].view("u1")
    return payload.tobytes() + metadata.tobytes(), hist


def audit(data, image):
    need(
        type(data) is bytes
        and len(data) == EXTENT
        and data[:8] == b"DS4v231\n"
        and data[-8:] == b"DONE231\n",
        "damaged envelope",
    )
    offset = 8
    results = []
    for ids, x, padded, scatter in inputs(image):
        expected, hist = regular(ids, x, padded, scatter)
        actual = data[offset : offset + len(expected)]
        offset += len(expected)
        differences = int(
            np.count_nonzero(
                np.frombuffer(actual, "V32") != np.frombuffer(expected, "V32")
            )
        )
        results.append(
            {
                "rows": len(x),
                "k": x.shape[1],
                "padded": padded,
                "scatter": scatter,
                "groups": hist,
                "blocks": len(expected) // 32,
                "different": differences,
                "expected": sha(expected),
                "actual": sha(actual),
            }
        )
    packed, hist = interleave(stimuli(image, 2048))
    need(offset + len(packed) + 8 == len(data), "tail length")
    errors = sum(x != y for x, y in zip(packed, data[offset:-8], strict=True))
    return {
        "regular": results,
        "different_blocks": sum(r["different"] for r in results),
        "few_bytes": len(packed),
        "few_different_bytes": errors,
        "few_groups": hist,
        "gpu_executed": False,
        "service_labels": 0,
        "qualifies": False,
    }
