"""Fixed full-length packed operands for the paired-column numerical diagnostic."""

from hashlib import shake_256
from struct import pack

import numpy as np

from ironmule._experience_store import sha

from . import dream_ds232 as ds
from . import dream_mma234 as plan
from . import dream_mma235 as fragment
from . import dream_mma236 as archive
from .dream_match import need

RANGES = {
    "mmq.cuh": (444, 457, 527, 576, 976, 1008),
    "mmq-load-tiles.cuh": (736, 743, 774, 820, 886, 943),
    "mmq-vec-dot.cuh": (390, 435),
    "mma.cuh": (239, 264, 1091, 1097),
    "quantize.cu": (501, 521, 543, 550),
    "CMakeLists.txt": (197, 201),
}
PINS = {
    **fragment.PINS,
    "quantize.cu": "57f9d28b6c41d98119b4ff54c5d2ebdfe827b8d8e580156ebdf2f233fa06172a",
    "CMakeLists.txt": "ea76b54425e6c2e5a22c2378fcf3b337729c7e472cc439a1a7ce75b9d5d1a129",
}
# One independent raw panel per expert. The diagnostic serializes the two
# projection arguments Gate first, Up second. MMA uses the reverse layout.
FORMATS = {4: (8, 144, 110), 5: (2, 176, 880)}
NCASES = 14


def extract(root):
    sections = {}
    for name, ranges in RANGES.items():
        raw = (root / name).read_bytes()
        need(sha(raw) == PINS[name], "changed stock")
        lines = raw.decode().splitlines()
        it = iter(ranges)
        sections[name] = [
            "\n".join(lines[lo - 1 : hi]) for lo, hi in zip(it, it, strict=True)
        ]
    return sections


def cases(ranks, proof):
    for tag, ids in archive.cases(ranks, proof):
        if tag[1:3] == (1, 1) or tag in (("synthetic", 0), ("synthetic", 1)):
            yield tag, ids


def bank(image, bits):
    need(
        type(bits) is int
        and bits in FORMATS
        and type(image) is str
        and len(image) == 64
        and bytes.fromhex(image).hex() == image,
        "panel contract",
    )
    blocks, step, n = FORMATS[bits]
    seed = b"full238/" + bytes([bits]) + bytes.fromhex(image)

    def draw(label, n):
        return shake_256(seed + label).digest(n)

    size = 256 * 16 * blocks
    w = np.frombuffer(draw(b"W", size * step), "u1").reshape(size, step).copy()
    # Restrict d and dmin to positive normal half values, retaining all ten
    # mantissa bits. Leave every packed 6-bit field and Q5 high plane intact.
    w[:, 1] = (w[:, 1] & 3) | 0x10
    w[:, 3] = (w[:, 3] & 3) | 0x1C
    raw = np.frombuffer(draw(b"Y", n * blocks * 256 * 2), "<i2").astype("<f4")
    raw[:32] = 0
    q, meta, hist = ds.quantize(raw.reshape(-1, 32) * np.float32(2**-14))
    need(hist["zero"] == 1 and not hist["tiny"], "unexpected range")
    y = np.concatenate(
        (meta.view("u1").reshape(-1, 16), q.view("u1").reshape(-1, 128)), axis=1
    )
    return w.tobytes(), y.tobytes()


def prepare(image, ranks, proof):
    data = bytearray()
    for bits in FORMATS:
        w, y = bank(image, bits)
        data += w + y
    rows = []
    for i, (tag, ids) in enumerate(cases(ranks, proof)):
        _, packet = plan.mapping(ids)
        jobs = plan.group(packet[1])
        entry = plan.certify(ids, packet, jobs)
        data += pack("<3i", i, len(ids), len(jobs)) + ids
        for job in jobs:
            data += pack("<4i", *job[:4])
        data += pack(f"<{len(ids)}i", *packet[2])
        rows.append({"tag": list(tag), **entry})
    need(
        len(rows) == NCASES == len({tuple(r["tag"]) for r in rows})
        and len(data) < 8 << 20,
        "incomplete study",
    )
    return bytes(data), rows
