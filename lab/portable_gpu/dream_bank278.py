"""Reproducible pre-GLU challenge drawn after freezing the five SM86 images.

Rebuild the V88 compact destinations from CPU routes and the V276 hook.
Do not export frames, weights or individual activations. The numeric oracle
works in logical coordinates, without a warp or a shared-memory model.
"""

import hashlib
import os
import stat
from struct import pack

import numpy as np

from ironmule._experience_store import sha

from . import dream_bank276_verify as observation
from . import dream_chain246 as weights
from . import dream_chain248 as oracle
from . import dream_mma234 as compact
from .dream_match import need

SEED = "126d67aed7e989037dcfa76b4b1b2782ba40695a73c956e232ddde7629379d9f"
LENGTHS = (
    2,
    10,
    19,
    23,
    30,
    39,
    47,
    51,
    58,
    66,
    79,
    85,
    91,
    103,
    112,
    119,
    128,
    150,
    155,
    167,
    198,
    213,
    250,
    256,
)
REAL = 48
CASES = REAL + len(LENGTHS)
DIM = 2048
BYTES = 512 * 8 * 144


def salt(i):
    need(type(i) is int and 0 <= i < CASES, "bad slot")
    return bytes.fromhex(SEED) + pack("<I", i)


def artificial(i):
    """Shift the hot expert across rank and token positions, including tails."""
    need(type(i) is int and REAL <= i < CASES, "bad challenge")
    n = LENGTHS[i - REAL]
    live = i % 8 + 1
    expert = (0, 255)[i % 2] if i < REAL + 8 else salt(i)[i % 32]
    key = hashlib.shake_256(salt(i) + b"table").digest(2 * n + 2)
    shift = int.from_bytes(key[-2:], "little") % n
    count = live + 8 * ((n - live) // 8) if i >= REAL + 8 else live
    ranks = bytearray()
    for t in range(n):
        step = (1, 16, 43)[(i - REAL) // 8]
        start = (key[t] + t * 31) % 255
        row = [(expert + 1 + (start + j * step) % 255) % 256 for j in range(8)]
        if (t + shift) % n < count:
            row[key[t + n] % 8] = expert
        ranks.extend(row)
    buf = hashlib.shake_256(salt(i) + b"hidden").digest(n * DIM * 2)
    hidden = np.frombuffer(buf, "<i2").astype("<f4").reshape(n, DIM) * np.float32(
        2**-13
    )
    # Include groups which round to zero, and signed boundary values.
    hidden[:, ::128] = -0.0
    hidden[::2, :32] = 0.0
    hidden[1::2, :5] = [127, 0.5, -0.5, 1.5, -1.5]
    return bytes(ranks), expert, hidden


def choose(i, ids, force=None):
    key = salt(i)
    need(
        (i < REAL and force is None)
        or (i >= REAL and type(force) is int and 0 <= force < 256),
        "wrong intervention",
    )
    _, (_, table, dst, _) = compact.mapping(ids)

    def score(j):
        _, lo, hi, _ = table[j]
        return abs(hi - lo - 1 - i % 8), sha(key + pack("<I", j))

    choices = [
        j
        for j, (e, lo, hi, _) in enumerate(table)
        if hi > lo and (force is None or force == e)
    ]
    need(choices, "missing tile")
    j = min(choices, key=score)
    expert, lo, hi, _ = table[j]
    # Check token/rank association without compact order.
    slots = [s for s, e in enumerate(ids) if e == expert]
    selected = dst[lo:hi]
    start = slots.index(selected[0])
    need(
        0 < hi - lo <= 8
        and start % 8 == 0
        and slots[start : start + 8] == selected
        and len({s // 8 for s in selected}) == hi - lo
        and (force is None or hi - lo == i % 8 + 1),
        "different grid",
    )
    return {
        "expert": expert,
        "slot": j,
        "offset": lo,
        "width": hi - lo,
        "dst": selected,
    }


def maps(report, archives, frames):
    positions = observation.check(report, archives, frames)
    inputs = observation.routes.unpack(*archives[:2])
    need(len(positions) == REAL, "missing route map")
    for mode, a, b, rep, layer, n, at in positions:
        x = np.frombuffer(frames, "<f4", n * DIM, at).reshape(n, DIM)
        yield [mode, a, b, rep], layer, inputs[mode, a, b, rep][layer], None, x
    for i in range(REAL, CASES):
        ids, force, x = artificial(i)
        yield ["synthetic", i - REAL], i % 3, ids, force, x


def reference(inputs, path, directory):
    """Return a private vector stream, direct answer and redacted receipt."""
    descriptor = weights.layout(directory)
    vectors = bytearray(pack("<4sI", b"IM78", CASES))
    expecting = bytearray()
    rows = []
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        first = os.fstat(fd)
        need(
            stat.S_ISREG(first.st_mode)
            and first.st_size == weights.weights.SIZE
            and hashlib.file_digest(f, "sha256").hexdigest() == weights.weights.EXCERPT
            and os.pread(fd, len(descriptor), 10943439) == descriptor,
            "wrong model",
        )
        for i, (tag, layer, ids, force, x) in enumerate(inputs):
            need(
                type(layer) is int
                and 0 <= layer < 3
                and x.dtype == np.dtype("<f4")
                and x.shape == (len(ids) // 8, DIM)
                and np.isfinite(x).all(),
                "input layout",
            )
            row = choose(i, ids, force)
            tokens = [v // 8 for v in row["dst"]]
            y = oracle.quantize(x[tokens])
            # (K/128, live, 144 bytes), exactly one contiguous expert tile.
            packed = y[2].transpose(1, 0, 2).tobytes()
            need(len(packed) == row["width"] * 2304, "DS4 extent")
            up, gate, _ = weights.host.OFFSETS[layer]
            bank = [
                os.pread(fd, BYTES, base + row["expert"] * BYTES) for base in (gate, up)
            ]
            out = np.concatenate(
                [oracle.project(oracle.decode(raw, 4), y) for raw in bank], axis=1
            )
            need(
                out.shape == (row["width"], 1024, 2) and out.dtype == np.dtype("<f4"),
                "invalid response",
            )
            piece = out.tobytes()
            vectors += pack("<I", row["width"]) + b"".join(bank) + packed
            expecting += piece
            rows.append(
                dict(
                    **row,
                    tag=tag,
                    layer=layer,
                    tokens=len(x),
                    routes=sha(ids),
                    hidden=sha(x.tobytes()),
                    ds4=sha(packed),
                    weights=list(map(sha, bank)),
                    output=sha(piece),
                    split_fma_changes=oracle.changes(out[..., 0], out[..., 1]),
                )
            )
        end = os.fstat(fd)
        need(
            all(
                getattr(first, p) == getattr(end, p)
                for p in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
            ),
            "changed during read",
        )
    need(
        len(rows) == CASES and {r["width"] for r in rows[REAL:]} == set(range(1, 9)),
        "case coverage",
    )
    return (
        bytes(vectors),
        bytes(expecting),
        receipt(rows, bytes(vectors), bytes(expecting)),
    )


def receipt(rows, program, expected):
    return {
        "records": rows,
        "seed": SEED,
        "model": weights.weights.EXCERPT,
        "vectors": sha(program),
        "length": len(program),
        "answer": sha(expected),
        "bytes": len(expected),
        "device": False,
        "qualified": False,
    }
