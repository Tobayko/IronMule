"""Independent, ordered per-block checks. Trace receipts never authorize timing."""

import hashlib
import json
import struct
import uuid
from io import BytesIO

import numpy as np

from ironmule._experience_store import sha

from . import dream_dispatch_codegen as code
from . import dream_tile_memory as memory
from .dream_match import need

SHAPE = (3, 6, 8, 405, 10)
FRAME = 3 * 405 * 16
OUTPUT = 2384 * 512 * 4
TRACE = 405 * 8 * 10 * 4
WIRE = 52 + 3 * (6 * OUTPUT + 6 * TRACE + 36)
CHANNELS = ("count", "epoch", "mode", "width", "owner", "offsets")
GROUPS = ((0,), (1,), (2,), (3,), (4, 5, 6), (7, 8, 9))


def fixture(raw, index):
    need(
        sha(raw) == memory.PINS["reader.json"]
        and type(index) is int
        and index in (0, 5),
        "unrecognized routing data",
    )
    row = json.loads(raw)[index]
    memory.review.audit.verify(("copy", index, index, "stock", 0), row, True)
    tables = [memory.predict.table(x)[0] for x in memory.predict.copy(row["streams"])]
    return np.array(tables, dtype="<i4").tobytes()


def challenge(index):
    need(type(index) is int and index in (0, 5), "unknown fixture")
    return hashlib.sha256(f"IronMule-dispatch-91:{index}".encode()).digest()


def tables(frame):
    need(type(frame) is bytes and len(frame) == FRAME, "table format")
    data = np.frombuffer(frame, "<i4").reshape(3, 405, 4)
    covered = set()
    for table in data:
        end = table[149:, 2].tolist()
        n = 0
        expected = [None] * 405
        for e, hi in enumerate(end):
            need(n <= hi <= min(n + 298, 2384), "invalid count")
            while min(n + 16, hi) > (seam := (n + 15) // 16) * 16:
                top = min(n + 16, hi)
                need(expected[seam] is None, "duplicate seam")
                expected[seam] = [e, n, top, 0]
                n = top
            expected[149 + e] = [e, n, hi, 0]
            n = hi
        need(n == 2384 and expected == table.tolist(), "invalid tile order")
        widths = set(map(int, table[:, 2] - table[:, 1]))
        need(
            {0, 1, 8, 16} <= widths and any(8 < x < 16 for x in widths),
            "incomplete host controls",
        )
        covered.update(widths)
    need(covered == set(range(17)), "panel misses a width")
    return data


def epoch(nonce, t, phase):
    need(
        type(nonce) is bytes
        and len(nonce) == 32
        and any(nonce)
        and type(t) is int
        and 0 <= t < 3
        and type(phase) is int
        and 0 <= phase < 6,
        "invalid challenge",
    )
    idx = t * 6 + phase
    return int.from_bytes(
        bytes([idx + 1, nonce[idx], nonce[idx + 7], nonce[idx + 14]]), "little"
    )


def expected(mode, frame, nonce):
    need(mode in code.MODES, "unknown diagnostic")
    out = np.zeros(SHAPE, dtype="<u4")
    for t, table in enumerate(tables(frame)):
        shift = 1 + (nonce[29 + t] + 97 * t) % 404
        for phase in (0, 2, 3, 4, 5):
            now = np.roll(table, -shift, axis=0) if phase == 3 else table
            e, lo, hi, _ = now.T
            wide = hi - lo
            active = wide > 0
            j = np.where(active, np.where((wide <= 8) & mode.endswith("8"), 8, 16), 0)
            for y, words in enumerate(out[t, phase]):
                words[:, :3] = [1, epoch(nonce, t, phase), code.TAGS[mode]]
                words[:, 3] = j
                words[:, 4:7] = now[:, :3]
                words[:, 7] = np.where(active, 4096 * e + 512 * y, 0)
                words[:, 8] = np.where(active, lo * 36, 0)
                words[:, 9] = active * (64 * y)
        need(
            not np.array_equal(out[t, 2, :, :, 3], out[t, 3, :, :, 3]),
            "uninformative rotation",
        )
    return out


def decode(blob):
    need(
        type(blob) is bytes and len(blob) == 3 * 6 * TRACE,
        "truncated or extended trace",
    )
    return np.frombuffer(blob, "<u4").reshape(SHAPE)


def compare(blob, reference):
    seen = decode(blob)
    need(
        reference.shape == SHAPE and reference.dtype == np.dtype("<u4"),
        "wrong trace oracle",
    )
    changed = np.any(seen != reference, axis=(0, 1, 2, 3))
    return tuple(any(bool(changed[i]) for i in channel) for channel in GROUPS)


def verify(blob, mode, frame, nonce):
    faults = compare(blob, expected(mode, frame, nonce))
    need(
        not any(faults),
        "trace mismatch "
        + ",".join(k for k, f in zip(CHANNELS, faults, strict=True) if f),
    )
    return sha(blob)


def scatter(t, phase, nonce):
    dest = (37 * np.arange(2384) + 97 * t) % 2384
    if phase == 4:
        group = dest // 16
        step = 1 + (np.frombuffer(nonce, "u1").astype(int)[group % 32] + t) % 15
        dest = group * 16 + (dest + step) % 16
    return dest


def validate_output(raw, dest, reference, direct):
    need(type(raw) is bytes and len(raw) == OUTPUT, "output size")
    values = np.frombuffer(raw, "<f4").reshape(2384, 512)[dest]
    need(
        np.isfinite(values).all()
        and np.allclose(values, reference, rtol=3e-5, atol=2e-7),
        "device scatter or value",
    )
    logical = values.tobytes()
    need(direct is None or logical == direct, "nonidentical replay")
    return logical


def parse(raw, mode, frame, nonce, hardware, reference):
    """Check a trusted local worker receipt. Never infer hardware from this payload."""
    need(type(raw) is bytes and len(raw) == WIRE, "wrong packet size")
    wanted = expected(mode, frame, nonce)
    # A host-only sensitivity panel is not necessarily a device qualification fixture.
    for table in tables(frame):
        need(
            {0, 1, 8, 9, 16} <= set(map(int, table[:, 2] - table[:, 1])),
            "insufficient device branch boundaries",
        )
    stream = BytesIO(raw)
    device = "GPU-" + str(uuid.UUID(bytes=stream.read(16)))
    need(
        sha(device.encode()) == hardware
        and stream.read(4) == struct.pack("<I", 0x57443131)
        and stream.read(32) == nonce,
        "device or challenge",
    )
    need(
        reference.shape == (3, 2384, 512) and np.isfinite(reference).all(),
        "reference shape",
    )
    traces = []
    results = []
    for t in range(3):
        host = np.frombuffer(stream.read(OUTPUT), "<f4").reshape(2384, 512)
        need(np.allclose(host, reference[t], rtol=1e-6, atol=1e-8), "host arithmetic")
        direct = None
        for phase in range(6):
            row = stream.read(TRACE)
            need(row == wanted[t, phase].tobytes(), "wrong trace")
            traces.append(row)
            if phase == 1:
                need(
                    struct.unpack("<9I", stream.read(36))
                    == (code.TAGS[mode], 2, *code.gen.pair.GRID),
                    "wrong capture",
                )
            else:
                direct = validate_output(
                    stream.read(OUTPUT), scatter(t, phase, nonce), reference[t], direct
                )
        results.append(sha(direct))
    need(not stream.read(), "extra output")
    return {
        "trace": sha(b"".join(traces)),
        "logical": results,
        "arm": mode,
        "diagnostic_only": True,
        "timing_eligible": False,
        **memory.p.plan.DENY,
    }
