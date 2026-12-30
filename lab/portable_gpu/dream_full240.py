"""Independent destination-first full K oracle. No lane simulator or pairing."""

from hashlib import sha256
from struct import unpack_from

import numpy as np

from . import dream_full238 as plan
from . import dream_quant227 as exact
from .dream_match import need

EXTENT = 16 + plan.NCASES * 4 * 128


def unpack(bits, packed):
    blocks, size, n = plan.FORMATS[bits]
    w, y = packed
    need(
        type(w) is bytes
        and type(y) is bytes
        and len(w) == 256 * 16 * blocks * size
        and len(y) == n * blocks * 288,
        "panel size",
    )
    # Work in raw argument order. The first eight Q4 rows are Gate.
    rows = np.frombuffer(w, "u1").reshape(256, 16, blocks, size)
    half = rows[..., :4].view("<f2").astype("<f4")
    s, m, t = np.split(rows[..., 4:16], 3, axis=-1)
    sc = np.concatenate((s % 64, s // 64 * 16 + t % 16), axis=-1)
    mi = np.concatenate((m % 64, m // 64 * 16 + t // 16), axis=-1)
    scale = (half[..., 0, None] * sc).reshape(256, 16, -1)
    minimum = (-half[..., 1, None] * mi).reshape(256, 16, -1)
    low = rows[..., -128:].reshape(256, 16, blocks, 4, 32)
    q = np.stack((low % 16, low // 16), axis=-2).reshape(256, 16, blocks, 8, 32)
    if bits == 5:
        planes = np.unpackbits(rows[..., 16:48, None], axis=-1, bitorder="little")
        q += 16 * planes.swapaxes(-1, -2)
    a = np.frombuffer(y, "u1").reshape(n, blocks * 2, 144)
    meta = a[..., :16].view("<f2").astype("<f4").reshape(n, blocks * 8, 2)
    b = a[..., 16:].view("i1").reshape(n, blocks * 8, 32)
    need(
        all(np.all(np.isfinite(v)) for v in (scale, minimum, meta))
        and np.all(meta[..., 0] >= 0)
        and np.all(b >= -127),
        "invalid metadata",
    )
    return q.reshape(256, 16, blocks * 8, 32), scale, minimum, b, meta


def expected(bank, ids, bits):
    need(type(ids) is bytes and len(ids) in (416, 880), "invalid panel")
    q, sc, mn, b, meta = bank
    n = len(ids)
    e = np.frombuffer(ids, "u1")
    owners = np.arange(n) // (8 if bits == 4 else 1)
    v = b[owners]
    c = np.einsum("drkt,dkt->drk", q[e], v, dtype=np.int32, casting="safe")
    need(np.max(np.abs(c)) <= 32 * 127 * ((1 << bits) - 1), "dot overflow")
    scales = sc[e]
    minima = mn[e]
    d = meta[owners, None, :, 0]
    sy = meta[owners, None, :, 1]

    def half(x):
        return x.astype("<f2").astype("<f4")

    a = half(scales) * d
    bias = half(minima) * sy

    def accum(weights, correction, reverse=False):
        out = np.zeros((n, 16), dtype="<f4")
        for k in range(c.shape[2] - 1, -1, -1) if reverse else range(c.shape[2]):
            out += weights[:, :, k] * c[:, :, k].astype("<f4")
            out += correction[:, :, k]
        return out

    split = accum(a, bias)
    # A product of two finite binary16 inputs here has at most 22 bits
    # of precision and fits exactly in binary32. Only (a*C)+acc needs FMA.
    fused = np.zeros_like(split)
    for k in range(c.shape[2]):
        fused = exact.fused(c[:, :, k], a[:, :, k], fused)
        fused += bias[:, :, k]

    def changes(other):
        return int(np.count_nonzero(split.view("<u4") != other.view("<u4")))

    stale = half(v.sum(axis=-1, dtype=np.int32).astype("<f4")[:, None, :] * d)
    effects = {
        "fma_vs_split": changes(fused),
        "reverse": changes(accum(a, bias, True)),
        "late_half": changes(accum(scales * d, minima * sy)),
        "no_min": changes(accum(a, np.zeros_like(bias))),
        "rounded_ds_sum": changes(accum(a, half(minima) * stale)),
    }
    if bits == 4:
        effects["swapped"] = changes(np.roll(split, 8, axis=1))
    result = np.stack((fused, split), axis=-1)
    need(np.all(np.isfinite(result)), "nonfinite result")
    return sha256(result.tobytes()).digest(), effects


def audit(raw, image, ranks, proof, rows):
    need(
        type(raw) is bytes
        and len(raw) == EXTENT
        and raw[:8] == b"J8v239.\n"
        and raw[-8:] == b"DONE239\n",
        "response framing",
    )
    banks = {k: unpack(k, plan.bank(image, k)) for k in plan.FORMATS}
    groups = {}
    offset = 8
    for i, ((tag, ids), row) in enumerate(
        zip(plan.cases(ranks, proof), rows, strict=True)
    ):
        _, packet = plan.plan.mapping(ids)
        jobs = plan.plan.group(packet[1])
        need(
            row == {"tag": list(tag), **plan.plan.certify(ids, packet, jobs)},
            "unverified routing",
        )
        for bits, bank in banks.items():
            info = groups.setdefault(
                f"{tag[0]}_q{bits}",
                {
                    "cases": 0,
                    "pairs": 0,
                    "values": 0,
                    "checked": 0,
                    "differences": 0,
                    "sensitivity": {},
                },
            )
            ref, effects = expected(bank, ids, bits)
            info["cases"] += 1
            info["pairs"] += row["pairs"]
            info["values"] += 16 * len(ids)
            for k, count in effects.items():
                info["sensitivity"][k] = info["sensitivity"].get(k, 0) + count
            for order in range(2):
                count = 32 * len(ids)
                header = unpack_from("<8i", raw, offset)
                need(
                    header[:-1]
                    == (i, bits, order, len(ids), row["jobs"], row["active"], count),
                    "dispatch mismatch",
                )
                offset += 32
                a, b, aa = (raw[offset + j : offset + j + 32] for j in (0, 32, 64))
                offset += 96
                need(a == aa == ref, "invalid direct controls")
                need(
                    0 <= header[-1] <= count and (a == b) == (header[-1] == 0),
                    "invalid paired result",
                )
                info["checked"] += count
                info["differences"] += header[-1]
    need(offset == len(raw) - 8 and len(groups) == 6, "missing results")
    return groups


def diagnosis(rows, groups):
    return {
        "cases": len(rows),
        "groups": groups,
        "qualifies": False,
        "device_time": None,
        "model_answers": None,
        "training_labels": 0,
        "input_scope": "one_synthetic_panel_per_expert_cpu_routes_or_constructed",
        "output_scope": "gate_up_operands_and_separate_down_no_glu",
    }
