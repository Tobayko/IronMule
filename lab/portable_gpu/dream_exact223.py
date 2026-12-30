"""Generate logical operands and a separate packed wire image for the x86 probe."""

import hashlib
from dataclasses import dataclass
from struct import pack, unpack

from . import dream_round221 as old
from .dream_match import need

NC = (8, 16, 24, 40, 64)
NB = (1, 2, 3, 5, 8)
SPECIAL = ("fma", "order", "convert", "minimum")


@dataclass(frozen=True)
class Weight:
    d: float
    dmin: float
    scale: bytes
    minimum: bytes
    q: bytes


@dataclass(frozen=True)
class Activation:
    d: float
    q: tuple


@dataclass(frozen=True)
class Case:
    kind: str
    order: int
    weights: tuple
    rows: tuple

    def header(self, index):
        return [
            index,
            len(self.rows),
            len(self.weights),
            len(self.rows[0]),
            self.order,
            int(len(self.rows) == 4 and self.kind != "replay"),
        ]


def binary(v, form="f"):
    return unpack("<" + form, pack("<" + form, v))[0]


def constant(scale=1, minimum=0, value=1):
    return Weight(
        1.0,
        1.0 if minimum else 0.0,
        bytes([scale]) * 8,
        bytes([minimum]) * 8,
        bytes([value]) * 256,
    )


def activation(d, pairs):
    values = [0] * 256
    for i, v in pairs:
        values[i] = v
    return Activation(binary(d), tuple(values))


def replay(which, order):
    """Same ordered operands as V221. No second call to the old GEMM here."""
    rows = []
    inv = -1 if which else 1
    for i in old.ORDERS[order]:
        seq = [activation(0, ())] * 8
        entries = (
            [(64, -3)]
            if i == 2
            else [(0, -127), (1 if i == 3 else 64, -3), (2 if i == 3 else 128, 127)]
        )
        seq[7 * which] = activation(
            inv * (-0.125 if i == 1 else -0.1), [(j, x * inv) for j, x in entries]
        )
        rows.append(tuple(seq))
    return Case("replay", order, ((constant(),) * 8,) * 256, tuple(rows))


def directed(kind):
    need(kind in SPECIAL, "unknown witness")
    one = constant()
    weights = {
        "fma": (one, one),
        "order": (one, one, one),
        "convert": (one, constant(63, 0, 15)),
        "minimum": (one, constant(0, 1), one),
    }[kind]
    rows = []
    for k in (1, -1, 2, 0):

        def unit(d, v=1, factor=k):
            return activation(d, [(0, factor * v)])

        if kind == "fma":
            row = (unit(0.3), unit(0.1, -3))
        elif kind == "order":
            row = (unit(1), unit(2**-24), unit(-1))
        elif kind == "minimum":
            row = (unit(1), unit(1), unit(2**-24))
        else:
            factor = 1 if k == 2 else k
            row = (
                unit(30722896, -1, factor),
                Activation(1.0, (factor * 126,) + (factor * 127,) * 255),
            )
            if k == 2:
                row = (unit(0), Activation(1.0, (-128,) * 256))
        rows.append(row)
    return Case(kind, SPECIAL.index(kind) % 2, (weights,) * 16, tuple(rows))


def blind(image, index):
    """Unseen constructed values tied to the exact linked object, never model data."""
    need(
        isinstance(image, str)
        and len(image) == 64
        and bytes.fromhex(image).hex() == image
        and type(index) is int
        and 0 <= index < 20,
        "unbound holdout",
    )
    group, row = divmod(index, 4)
    cols = NC[(group + row) % 5]
    blocks = NB[group]
    seed = b"x86-panel-v223\0" + bytes.fromhex(image) + bytes([index])
    stream = iter(hashlib.shake_256(seed).digest(blocks * (cols * 280 + 4 * 264)))
    edges = (0, 1, 15, 16, 31, 32, 62, 63)

    def weight(c, b):
        d = binary((1 + next(stream)) / 1391, "e")
        dm = binary((1 + next(stream)) / 331, "e")
        scales = bytes(
            edges[(i + c) % 8] if b == 0 else next(stream) & 63 for i in range(8)
        )
        mins = bytes(
            edges[(7 - i + c) % 8] if b == 0 else next(stream) & 63 for i in range(8)
        )
        return Weight(d, dm, scales, mins, bytes(next(stream) & 15 for _ in range(256)))

    def vector(i, b):
        d = binary((1 + next(stream)) / 625 * ((-1) ** (i + b)))
        x = [next(stream) - 128 for _ in range(256)]
        x[i], x[127 + i] = -128, 127
        return Activation(d, tuple(x))

    return Case(
        "held",
        (group + row) % 2,
        tuple(tuple(weight(c, b) for b in range(blocks)) for c in range(cols)),
        tuple(tuple(vector(i, b) for b in range(blocks)) for i in range(row + 1)),
    )


def cases(image):
    return (
        [replay(w, o) for w in (0, 1) for o in (0, 1)]
        + [directed(k) for k in SPECIAL]
        + [blind(image, i) for i in range(20)]
    )


def tile(cols):
    """Group eight logical channels by ggml superblock with 8-byte interleave."""
    need(
        len(cols) == 8
        and all(
            len(w.scale) == len(w.minimum) == 8
            and max(w.scale + w.minimum) <= 63
            and len(w.q) == 256
            and max(w.q) <= 15
            for w in cols
        ),
        "weight outside Q4_K",
    )
    data = bytearray(pack("<16e", *(w.d for w in cols), *(w.dmin for w in cols)))
    for g in range(8):
        s = [w.scale[g] for w in cols]
        m = [w.minimum[g] for w in cols]
        for x in (s, m):
            data.extend(x[c] | ((x[4 + c] >> 4) << 6) for c in range(4))
        data.extend((s[c] & 15) | ((m[c] & 15) << 4) for c in range(4, 8))
    for j in range(0, 256, 64):
        for off in range(j, j + 32, 8):
            for col in cols:
                data.extend(col.q[i] + 16 * col.q[i + 32] for i in range(off, off + 8))
    need(len(data) == 1152, "weight extent")
    return bytes(data)


def payload(case, index):
    args = case.header(index)
    _, rows, cols, blocks, order, _ = args
    need(
        1 <= rows <= 4
        and order in (0, 1)
        and 8 <= cols <= 256
        and cols % 8 == 0
        and 1 <= blocks <= 8
        and all(len(a) == blocks for a in case.rows + case.weights),
        "invalid shape",
    )
    data = bytearray(pack("<6I", *args))
    for c in range(0, cols, 8):
        for b in range(blocks):
            data.extend(tile([w[b] for w in case.weights[c : c + 8]]))
    for row in case.rows:
        for v in row:
            need(
                len(v.q) == 256 and -128 <= min(v.q) <= max(v.q) <= 127,
                "activation outside Q8_K",
            )
            data.extend(
                pack(
                    "<f256b16h",
                    v.d,
                    *v.q,
                    *(sum(v.q[j : j + 16]) for j in range(0, 256, 16)),
                )
            )
        data.extend(bytes((8 - blocks) * 292))
    return bytes(data)


def schedule(items):
    return pack("<I", len(items)) + b"".join(
        payload(case, i) for i, case in enumerate(items)
    )
