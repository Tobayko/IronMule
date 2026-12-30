"""Independent packed data and reference outputs for the narrow reader.

These are deliberately synthetic edge cases, not prompts or traffic.
Only the ordered gate and up vectors before a nonlinear operation count.
"""

from struct import pack, unpack_from

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_chain248 as oracle
from . import dream_pairs493_data as rows
from .dream_match import need

SLAB = 589824
ALL = 255
WIDTHS = (1, 2)
HEADER = 92
FRAME = 12
DIMS = (2, 3, 7, 9, 13, 16, 37, 53, 191, 254, 255, 256)


def check(c):
    need(
        type(c) is rows.Case
        and type(c.n)
        is type(c.first)
        is type(c.second)
        is type(c.e)
        is type(c.low)
        is int
        and type(c.graph) is type(c.layer) is int
        and type(c.labels) is tuple
        and c.width in WIDTHS
        and c.legacy is False
        and c.second == rows.MISSING
        and len({label // 8 for label in c.labels}) == c.width,
        "wrong narrow geometry",
    )
    data = c.header()
    need(
        len(data) == HEADER and all(type(i) is int for i in c.labels),
        "bad routing choices",
    )
    return data


def order(mask):
    need(type(mask) is int and 1 <= mask <= ALL, "invalid source mask")
    return tuple(i for i in range(8) if mask >> i & 1)


def frame(cases, records, mask=ALL):
    order(mask)
    need(
        type(cases) is type(records) is tuple and 1 <= len(cases) == len(records) <= 12,
        "expert batch extent",
    )
    for c, v in zip(cases, records, strict=True):
        head = check(c)
        need(
            type(v) is bytes
            and len(v) == HEADER + 2 * SLAB + 2304 * c.width
            and v.startswith(head),
            "wrong narrow operands",
        )
    return pack("<4sII", b"NS99", len(cases), mask) + b"".join(records)


def reframe(cases, data, mask=ALL):
    need(
        type(data) is bytes
        and 8 <= len(data) <= 15_000_000
        and type(cases) is tuple
        and 1 <= len(cases) <= 12
        and data[:8] == pack("<4sI", b"PG93", len(cases)),
        "different prior frame",
    )
    at = 8
    groups = []
    for c in cases:
        check(c)
        stop = at + HEADER + SLAB * 2 + c.width * 2304
        groups.append(data[at:stop])
        at = stop
    need(at == len(data), "extra bytes in prior operands")
    return frame(cases, tuple(groups), mask)


def plan(cases, answers, payload):
    need(
        type(payload) is bytes
        and 12 <= len(payload) <= 15_000_000
        and type(cases) is type(answers) is tuple
        and 1 <= len(cases) == len(answers) <= 12,
        "invalid expected program",
    )
    magic, count, mask = unpack_from("<4sII", payload)
    need(magic == b"NS99" and count == len(cases), "bad candidate batch")
    masks = order(mask)
    claimed = []
    at = FRAME
    offsets = []
    stop = 0
    for c, answer in zip(cases, answers, strict=True):
        need(
            check(c) == payload[at : at + HEADER]
            and type(answer) is bytes
            and len(answer) == c.width * 4096
            and np.isfinite(np.frombuffer(answer, "<f4")).all(),
            "missing exact reference",
        )
        at += HEADER + SLAB * 2 + 2304 * c.width
        for arm in masks:
            claimed.append(answer)
            offsets.append([arm, stop, stop + len(answer)])
            stop += len(answer)
    need(at == len(payload), "unverified payload size")
    return {
        "size": at,
        "input": sha(payload),
        "count": count,
        "mask": mask,
        "order": sha(b"".join(check(c) for c in cases)),
        "shape": [c.width for c in cases],
        "answers": sha(b"".join(answers)),
        "offsets": offsets,
        "bytes": stop,
        "words": stop // 4,
        "output": sha(b"".join(claimed)),
    }


def verify(cases, answers, payload, expected, actual):
    forecast = plan(cases, answers, payload)
    need(
        type(actual) is bytes
        and len(actual) == forecast["bytes"]
        and type(expected) is dict
        and encode(forecast) == encode(expected),
        "changed source, input, arm or response size",
    )
    cursor = 0
    for answer in answers:
        for _ in order(forecast["mask"]):
            stop = cursor + len(answer)
            need(actual[cursor:stop] == answer, "narrow preactivation mismatch")
            cursor = stop
    need(
        cursor == len(actual) and sha(actual) == forecast["output"],
        "incomplete exact comparison",
    )
    return forecast["words"]


def _case(i):
    n = DIMS[i]
    width = 1 + i % 2
    low = (0, 8 * n - width, max(0, 4 * n - 1))[i % 3]
    expert = (0, 255, 1, 254, 63, 64, 127, 128, 255, 0, 254, 173)[i]
    first = (0, n + 255, (n + 256) // 2)[i % 3]
    labels = [i % 8, (n - 1) * 8 + 7 - i % 8][:width]
    if i % 4 == 3:
        labels.reverse()
    if i % 4 == 2:
        labels[0] = 8 * n - 1
    return rows.Case(n, expert, low, first, rows.MISSING, tuple(labels), -1, i)


def _values(i):
    c = _case(i)
    rng = np.random.Generator(np.random.PCG64(4600600 + i))
    x = rng.integers(0, 256, (2, 512, 8, 144), dtype=np.uint8)
    y = rng.integers(0, 256, (c.width, 16, 144), dtype=np.uint8)
    xm = x[..., :4].view("<f2")
    ym = y[..., :16].view("<f2")
    # Use integer bit patterns so the generator is independent of libm.
    fields = np.array(
        [
            0x0000,
            0x8000,
            0x0001,
            0x03FF,
            0x0400,
            0x2801,
            0x2DFF,
            0x3001,
            0x33FF,
            0x3400,
            0x3801,
            0x3BFF,
            0x3C00,
            0x3C01,
            0x3FFF,
            0x4155,
            0x43FF,
            0xB7FF,
            0xBF00,
            0xC001,
        ],
        "<u2",
    ).view("<f2")
    xm[...] = rng.choice(fields, xm.shape)
    ym[...] = rng.choice(fields, ym.shape)
    if i in (0, 1):
        xm.fill(1)
        ym.fill(1)
        x[..., 4:16] = 255
        x[0, ..., 16:] = 255
        x[1, ..., 16:] = 0xF0
        y[..., 16:] = 128
        if c.width == 2:
            y[1, ..., 16:] = 127
    elif i in (2, 3):
        x[..., 4:16] = np.resize(
            np.array(
                [1, 0x3F, 0x40, 0x80, 0xC0, 0xFE, 0x09, 0x61, 0xAF, 0x55, 0xEE, 0x3C],
                "u1",
            ),
            (12,),
        )
        for column in range(c.width):
            y[column, :, 16:] = np.roll(np.arange(128, dtype="u1"), column + 5) ^ (
                128 * column
            )
    elif i in (4, 5):
        x[..., 16:] = 0
        for p in range(2):
            for r in range(512):
                # Isolate all 256 individual nibbles in both banks.
                j = (r + 23 * p) % 256
                x[p, r, :, 16 + 32 * (j // 64) + j % 32] = (1 + r % 15) << (
                    4 * ((j // 32) % 2)
                )
    elif i in (6, 7):
        y[:, 1::2, 16:] = 0
        y[:, 1::2, :16] = 0
    elif i in (8, 9):
        x[1, :256, ..., 4:16] = 0
        x[0, 256:, ..., 4:16] = 0
    return c, x, y


def reference(x, y):
    need(
        x.shape == (2, 512, 8, 144)
        and y.shape[1:] == (16, 144)
        and len(y) in WIDTHS
        and x.dtype == y.dtype == np.dtype("u1"),
        "wrong test extent",
    )
    meta = y[..., :16].view("<f2").reshape(len(y), 64, 2)
    values = y[..., 16:].view("i1").reshape(len(y), 64, 32)
    need(np.isfinite(meta).all(), "nonfinite activation")
    projections = []
    for bank in x:
        a = oracle.decode(bank.tobytes(), 4)
        vector = oracle.project(a, (values, meta, y))
        projections.append(vector)
    exact = np.concatenate(projections, axis=1)
    need(
        exact.shape == (len(y), 1024, 2) and exact.dtype == np.dtype("<f4"),
        "wrong projection",
    )
    return exact[..., 1].tobytes(), oracle.changes(exact[..., 0], exact[..., 1])


def diagnostic():
    cases = []
    data = []
    truth = []
    split = []
    for i in range(len(DIMS)):
        c, x, y = _values(i)
        got, different = reference(x, y)
        cases.append(c)
        split.append(different)
        data.append(check(c) + x.tobytes() + y.transpose(1, 0, 2).tobytes())
        truth.append(got)
    need(sum(split) > 0 and len(set(truth)) == len(cases), "missing precision contrast")
    cases, truth = tuple(cases), tuple(truth)
    payload = frame(cases, tuple(data))
    return (
        cases,
        truth,
        payload,
        {
            "forecast": plan(cases, truth, payload),
            "split": split,
            "synthetic": True,
            "device": False,
            "grant": False,
            "service": False,
        },
    )
