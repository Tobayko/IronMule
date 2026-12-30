"""Synthetic diagnostic fixtures. No generated clock can authorize a measurement."""

import struct
from functools import lru_cache

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_bind126 as binding

SAMPLES = ((26, 8), (55, 8), (110, 8), (110, 8), (98, 8), (122, 8), (127, 8), (298, 16))


def simulation():
    hw = {
        "gpu": "NVIDIA RTX A6000",
        "cc": "8.6",
        "vram_mib": 48000,
        "device_sha256": sha(b"simulation"),
        "cpu": "synthetic",
        "driver": "synthetic",
        "arch": "synthetic",
    }
    objects = {
        k: sha(k.encode())
        for k in (
            "backend/CUDA",
            "ggml_init",
            "llama_backend_init",
            "ggml_backend_reg_count",
        )
    }
    return binding.identity(
        hw, objects, sha(b"synthetic-diagnostic-only"), kind="simulation"
    )


def slot(n, width, ordinal, offset):
    """Make top-eight sets by rotating a seeded permutation of expert labels."""
    stride = (8, 9, 16, 19)[ordinal % 4]
    labels = np.arange(8 * n).reshape(n, 8)
    pool = (8, 9, 57, 127, 253, 256)[ordinal % 6]
    groups = ((labels + ordinal * 3) % pool * 37 + offset + ordinal) % 256
    padded = np.full((n, stride), -777, dtype="<i4")
    padded[:, :8] = groups
    flat = groups.ravel()
    dst = np.lexsort((np.arange(n * 8), flat)).astype("<i4")
    inverse = np.argsort(dst).astype("<i4")
    seams = (8 * n + width - 1) // width
    table = np.full((seams + 256, 4), -1, dtype="<i4")
    start = 0
    for e, count in enumerate(np.bincount(flat, minlength=256).tolist()):
        end = start + count
        table[seams + e] = e, end, end, 0
        for a in range(start, end, width):
            b = min(end, a + width)
            j = (a + width - 1) // width
            table[j if j * width < b else seams + e] = e, a, b, 0
        start = end
    return stride, table.tobytes() + dst.tobytes() + inverse.tobytes(), padded


@lru_cache(maxsize=3)
def bodies(n, width, offset):
    return [slot(n, width, i, offset) for i in range(39)]


def packet(n, width, key, offset=0):
    """Independently encode packed and padded forms for a byte comparison."""
    host = bytearray()
    compact = bytearray()
    challenge = bytes.fromhex(key)
    for i, (stride, maps, padded) in enumerate(bodies(n, width, offset)):
        host.extend(
            challenge + struct.pack("<3i", n, width, stride) + maps + padded.tobytes()
        )
        header = struct.pack(
            "<8I",
            binding.MAGIC,
            i,
            n,
            width,
            stride,
            256 + (n * 8 + width - 1) // width,
            8 * n,
            binding.words(n, width),
        )
        compact.extend(header + challenge + maps + padded[:, :8].tobytes())
    return bytes(host), bytes(compact)


def host_check():
    fixture = bytearray(struct.pack("<I", len(SAMPLES)))
    expected = bytearray()
    result = []
    for j, (n, width) in enumerate(SAMPLES):
        key = sha(encode(["synthetic", j, n, width]))
        data, raw = packet(n, width, key, j)
        fixture.extend(data)
        expected.extend(raw)
        rows = binding.unpack(raw, n, width, key)
        result.append({"n": n, "width": width, "slots": len(rows), "digest": sha(raw)})
    return bytes(fixture), bytes(expected), result
