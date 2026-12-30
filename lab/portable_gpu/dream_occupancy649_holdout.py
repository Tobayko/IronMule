"""Independent exact-integer operands, unrelated to the candidate's forecasts.

Use a separate seed for each descriptor and arithmetic problem. Answers
are computed before serialization with integer arithmetic. Both floating
reference orders must agree with the integer answer after unpacking.
"""

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_chain248 as fused
from . import dream_lanes500_oracle as codes
from . import dream_pairs493_data as routing
from .dream_match import need

PLAN = "bd6987e40e562f84447cf1736e57daead7022c54a310eb7034c34f7c22107657"
HELD = (
    2,
    4,
    5,
    6,
    7,
    8,
    10,
    12,
    15,
    16,
    20,
    22,
    23,
    24,
    26,
    29,
    31,
    32,
    34,
    38,
    52,
    54,
    55,
    57,
    66,
    72,
    74,
    82,
    84,
    96,
    106,
    108,
    110,
    116,
    128,
    132,
    133,
    138,
    172,
    180,
    186,
    196,
    218,
    232,
    240,
    256,
)
ENDPOINTS = (-128, 127, -127, 126)
L1 = 128 + 31 * 3
MAX_TOTAL = 64 * L1 * (15 * 63 + 63)
WIDTHS = (3, 4) * 17 + (1, 2, 5, 6, 7, 8, 3, 4, 5, 9, 10, 11, 15, 16)
SLAB = 589824


def _random(name):
    key = int(sha(encode([PLAN, name])), 16)
    return np.random.Generator(np.random.PCG64(key))


def panel(excluded):
    need(
        type(excluded) is tuple
        and all(type(n) is int for n in excluded)
        and excluded == HELD,
        "different input history",
    )
    pool = [n for n in range(17, 256) if n not in excluded]
    sizes = _random("lengths").permutation(pool)[: len(WIDTHS)].tolist()
    need(
        len(sizes) == len(set(sizes)) == 48 and not set(sizes).intersection(excluded),
        "repeated training length",
    )
    output = []
    for i, (width, n) in enumerate(zip(WIDTHS, sizes, strict=True)):
        rng = _random(["geometry", i])
        lo = (
            i // 2
            if i < 32
            else (8 * n - width if i < 34 else int(rng.integers(16, 8 * n - width)))
        )
        e = 0 if lo == 0 else 255 if i in (32, 33) else int(rng.integers(8, 248))
        first = (0, 1, 2, n + 255)[(i // 2 + i) % 4]
        second = (first + 1) % (n + 256) if width > 8 else routing.MISSING
        labels = tuple(rng.choice(8 * n, width, replace=False).tolist())
        c = routing.Case(n, e, lo, first, second, labels, -1, i, i in (40, 41, 42))
        c.header()
        output.append(c)
    return tuple(output)


def fixture(c):
    need(
        type(c) is routing.Case
        and type(c.layer) is int
        and c.layer in range(48)
        and c == panel(HELD)[c.layer],
        "unknown arithmetic challenge",
    )
    rng = _random(["operands", c.layer, sha(c.header())])
    scales = rng.integers(0, 64, (1024, 8, 8), dtype=np.uint8)
    minimum = rng.integers(0, 64, (1024, 8, 8), dtype=np.uint8)
    x = rng.integers(0, 16, (1024, 8, 8, 32), dtype=np.uint8)
    n = c.width
    y = rng.integers(-3, 4, (n, 64, 32), dtype=np.int8)
    j, h = np.indices(y.shape[:2])
    which = (j + 3 * h + c.layer) % 4
    y[j, h, (11 * j + 13 * h + c.layer) % 32] = np.asarray(ENDPOINTS, dtype=np.int8)[
        which
    ]
    need(
        MAX_TOTAL < 2**24 and np.max(np.abs(y.astype(np.int16)).sum(axis=-1)) <= L1,
        "accumulator may round",
    )
    logical = x.astype(np.int16) * scales[..., None] - minimum[..., None]
    truth = y.reshape(n, -1).astype(np.int32) @ logical.reshape(1024, -1).T
    need(
        np.max(np.abs(truth)) <= MAX_TOTAL and len(set(map(bytes, truth))) == n,
        "bad integer dot",
    )
    encoded = np.empty((1024, 8, 144), np.uint8)
    encoded[..., :4] = (0, 60, 0, 60)
    encoded[..., 4:16] = codes.pack(scales, minimum)
    encoded[..., 16:] = (x[:, :, ::2] | (x[:, :, 1::2] << 4)).reshape(1024, 8, 128)
    activation = np.empty((16, n, 144), np.uint8)
    stripe = y.reshape(n, 16, 4, 32).transpose(1, 0, 2, 3)
    metadata = activation[..., :16].view("<f2")
    metadata[..., ::2] = 1
    metadata[..., 1::2] = stripe.sum(axis=-1)
    activation[..., 16:] = stripe.reshape(16, n, 128).view(np.uint8)
    return c.header() + encoded.tobytes() + activation.tobytes(), truth.astype(
        "<f4"
    ).tobytes()


def cross(c, packet, answer):
    header = c.header()
    n = c.width
    need(
        type(packet) is type(answer) is bytes
        and len(answer) == 4096 * n
        and packet.startswith(header)
        and len(packet) == len(header) + 2 * SLAB + n * 16 * 144,
        "wrong problem or length",
    )
    a, b = len(header), len(header) + 2 * SLAB
    raw = np.frombuffer(packet[b:], "u1").reshape(16, n, 144).transpose(1, 0, 2)
    y = raw[..., 16:].view("i1").reshape(n, 64, 32)
    meta = raw[..., :16].view("<f2").reshape(n, 64, 2)
    need(
        np.all(meta[..., 0] == 1)
        and np.array_equal(y.sum(axis=-1), meta[..., 1])
        and np.all(np.abs(y.astype(np.int16)).sum(axis=-1) <= L1),
        "invalid Q8 compensation",
    )
    planes = [fused.decode(packet[k : k + SLAB], 4) for k in (a, a + SLAB)]
    results = np.concatenate(
        [fused.project(bank, (y, meta, raw)) for bank in planes], axis=1
    )
    need(
        results.shape == (n, 1024, 2)
        and results[..., 0].tobytes() == results[..., 1].tobytes() == answer,
        "unpacked result differs from integer reference",
    )
    return sha(encode([c.info(), sha(packet), sha(answer)]))
