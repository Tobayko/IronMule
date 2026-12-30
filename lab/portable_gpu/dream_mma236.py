"""Check integer lane and routing equivalence. No endorsement of device execution."""

import json
from hashlib import sha256, shake_256
from struct import pack, unpack_from

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_mma234 as plan
from . import dream_support201 as archive
from .dream_match import need

EXTENT = 16 + 54 * 4 * 128


def cases(ranks, proof):
    selections = archive.unpack(ranks, json.loads(proof))
    for (mode, a, b, slot), panels in selections.items():
        if mode in ("equal", "mixed"):
            for layer, ids in enumerate(panels):
                yield (mode, a, b, slot, layer), ids
    examples = plan.contrast()
    for n, e, t, p in (
        (110, 110, 110, 0),
        (110, 256, 334, 78),
        (110, 97, 194, 97),
        (29, 19, 33, 12),
    ):
        counts = plan.witness(n, e, t, p)
        rows = plan.earlier.packet(n, counts)[0]
        examples.append(bytes(v for row in rows for v in row))
    for index, data in enumerate(examples):
        yield ("synthetic", index), data


def weights(image):
    need(
        type(image) is str and len(image) == 64 and bytes.fromhex(image).hex() == image,
        "image identity",
    )
    return shake_256(b"mma:235/weights" + bytes.fromhex(image)).digest(256 * 16 * 32)


def operands(image, index, ids):
    raw = bytearray(
        shake_256(b"mma:235/inputs" + bytes.fromhex(image) + pack("<I", index)).digest(
            len(ids) * 32
        )
    )
    raw[0:4] = bytes([128, 127, 255, 0])
    return bytes(raw)


def prepare(image, ranks, proof):
    data = bytearray(weights(image))
    rows = []
    for i, (tag, ids) in enumerate(cases(ranks, proof)):
        _, packet = plan.mapping(ids)
        jobs = plan.group(packet[1])
        entry = plan.certify(ids, packet, jobs)
        data += pack("<3i", i, len(ids), len(jobs)) + ids
        for job in jobs:
            data += pack("<4i", *job[:4])
        data += pack(f"<{len(ids)}i", *packet[2]) + operands(image, i, ids)
        rows.append({"tag": list(tag), **entry})
    need(
        len(rows) == 54 and len({tuple(r["tag"]) for r in rows}) == 54, "missing panel"
    )
    return bytes(data), rows


def expected(bank, ids, values, bits):
    # Reference in the original destination order. No knowledge of compact IDs,
    # lane coordinates, pairing or simulator packing is needed.
    x = np.frombuffer(bank, "u1").reshape(256, 16, 32) & ((1 << bits) - 1)
    w = x[np.frombuffer(ids, "u1")].astype("<i4")
    y = np.frombuffer(values, "i1").reshape(len(ids), 32, 1).astype("<i4")
    result = (w @ y).astype("<i4")
    return sha256(result.tobytes()).digest()


def audit(raw, image, ranks, proof, rows):
    need(
        type(raw) is bytes
        and len(raw) == EXTENT
        and raw[:8] == b"J8v235.\n"
        and raw[-8:] == b"DONE235\n",
        "response framing",
    )
    bank = weights(image)
    offset = 8
    groups = {}
    for i, ((tag, ids), row) in enumerate(zip(cases(ranks, proof), rows, strict=True)):
        need(row["tag"] == list(tag) and row["ranks"] == sha(ids), "different ranks")
        group = groups.setdefault(
            tag[0],
            {
                "cases": 0,
                "positions": 0,
                "differences": 0,
                "tiles": 0,
                "pairs": 0,
                "remote": 0,
                "jobs": 0,
            },
        )
        group["cases"] += 1
        for old, new in (
            ("active", "tiles"),
            ("pairs", "pairs"),
            ("remote", "remote"),
            ("jobs", "jobs"),
        ):
            group[new] += row[old]
        for bits in (4, 5):
            direct = expected(bank, ids, operands(image, i, ids), bits)
            for order in range(2):
                info = unpack_from("<8i", raw, offset)
                need(
                    info[:-1]
                    == (
                        i,
                        bits,
                        order,
                        len(ids),
                        row["jobs"],
                        row["active"],
                        16 * len(ids),
                    ),
                    "dispatch mismatch",
                )
                offset += 32
                a, b, aa = (raw[offset + k : offset + k + 32] for k in (0, 32, 64))
                offset += 96
                need(a == direct == aa, "wrong single reference")
                need(
                    0 <= info[-1] <= info[-2] and (b == a) == (info[-1] == 0),
                    "wrong error counter",
                )
                group["positions"] += info[-2]
                group["differences"] += info[-1]
    need(offset == len(raw) - 8, "incomplete response")
    return groups


def diagnosis(rows, groups):
    controlled = rows[48:50]
    keys = ("busy", "active", "peak", "square_sum", "full", "shared")
    need(
        all(controlled[0][k] == controlled[1][k] for k in keys)
        and [r["pairs"] for r in controlled] == [34, 54],
        "different contrast",
    )
    need(
        [r["pairs"] for r in rows[50:53]] == [0, 78, 97] and rows[51]["active"] == 334,
        "extreme coverage",
    )
    support = {}
    for mode in ("equal", "mixed"):
        cells = [r for r in rows if r["tag"][0] == mode]
        need(len(cells) == 24, "missing rank sample")
        support[mode] = {
            k: [min(c[k] for c in cells), max(c[k] for c in cells)]
            for k in ("active", "busy", "pairs", "remote")
        }
    return {
        "groups": groups,
        "cpu_support": support,
        "design": sha(encode(rows)),
        "synthetic_contrast": controlled,
        "conditional_examples": [
            plan.accounting(r["active"], r["pairs"]) for r in rows[48:53]
        ],
        "recorded_gpu_pairs": None,
        "device_speed": None,
        "training_labels": 0,
        "qualifies": False,
    }
