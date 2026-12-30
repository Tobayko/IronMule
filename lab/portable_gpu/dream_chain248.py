"""Private source-order reference. The transferable result contains only counts and hashes."""

from collections import Counter

import numpy as np

from ironmule._experience_store import sha

from . import dream_ds232 as ds
from . import dream_quant227 as arithmetic
from .dream_match import need


def decode(raw, bits):
    need(
        bits in (4, 5)
        and type(raw) is bytes
        and len(raw) == (589824 if bits == 4 else 720896),
        "incorrect slab",
    )
    n, k = (512, 8) if bits == 4 else (2048, 2)
    x = np.frombuffer(raw, "u1").reshape(n, k, -1)
    h = x[..., :4].view("<f2").astype("<f4")
    s, m, hi = np.split(x[..., 4:16], 3, axis=-1)
    scale = np.concatenate([s & 63, (s >> 6) * 16 + (hi & 15)], axis=-1)
    minimum = np.concatenate([m & 63, (m >> 6) * 16 + (hi >> 4)], axis=-1)
    b = x[..., -128:].reshape(n, k, 4, 32)
    q = np.stack((b & 15, b >> 4), axis=-2).reshape(n, k, 8, 32)
    if bits == 5:
        q += 16 * np.unpackbits(
            x[..., 16:48, None], axis=-1, bitorder="little"
        ).swapaxes(-1, -2)

    def rounded(v):
        need(np.isfinite(v).all() and np.max(np.abs(v)) < 65504, "invalid metadata")
        return v.astype("<f2").astype("<f4").reshape(n, k * 8)

    return (
        q.reshape(n, k * 8, 32),
        rounded(h[..., 0, None] * scale),
        rounded(-h[..., 1, None] * minimum),
    )


def quantize(x):
    q, meta, _ = ds.quantize(x.reshape(-1, 32))
    n = len(x)
    packed = np.concatenate(
        [meta.view("u1").reshape(n, -1, 16), q.view("u1").reshape(n, -1, 128)], axis=-1
    )
    return q.reshape(n, -1, 32), meta.reshape(n, -1, 2), packed


def project(bank, data):
    q, d, m = bank
    y, meta, _ = data
    need(q.shape[1:] == y.shape[1:], "different K")
    dot = np.einsum("mkt,nkt->nmk", q, y, dtype=np.int32, casting="safe")
    need(np.max(np.abs(dot)) <= 32 * 31 * 127, "dot overflow")
    left = np.zeros(dot.shape[:2], dtype="<f4")
    right = np.zeros_like(left)
    for k in range(dot.shape[-1]):
        scale = d[None, :, k] * meta[:, None, k, 0].astype("<f4")
        bias = m[None, :, k] * meta[:, None, k, 1].astype("<f4")
        left += scale * dot[:, :, k].astype("<f4")
        left += bias
        right = arithmetic.fused(dot[:, :, k], scale, right)
        right += bias
    need(np.isfinite(left).all() and np.isfinite(right).all(), "invalid accumulator")
    return np.stack((left, right), axis=-1)


def changes(x, y):
    need(
        x.shape == y.shape and x.dtype == y.dtype == np.dtype("<f4"), "different output"
    )
    return int(np.count_nonzero(x.view("<u4") != y.view("<u4")))


def compare(states):
    base = states[0]
    result = {}
    for i, (x, (q, meta, _), down) in enumerate(states):
        result[str(2 * i)] = {
            "activation": changes(base[0], x),
            "q8": int((base[1][0] != q).sum()),
            "scale": int(
                (base[1][1][..., 0].view("<u2") != meta[..., 0].view("<u2")).sum()
            ),
            "sum": int(
                (base[1][1][..., 1].view("<u2") != meta[..., 1].view("<u2")).sum()
            ),
            "down": changes(base[2][..., 0], down[..., 0]),
        }
        result[str(2 * i + 1)] = {
            **result[str(2 * i)],
            "down": changes(base[2][..., 0], down[..., 1]),
        }
    return result


def trace(bank, x):
    need(
        x.dtype == np.dtype("<f4") and 0 < len(x) <= 16 and x.shape == (len(x), 2048),
        "input geometry",
    )
    gate, up, down = bank
    q = quantize(x)
    gate = project(decode(gate, 4), q)
    up = project(decode(up, 4), q)
    slab = decode(down, 5)
    stages = [q[2], np.concatenate((gate, up), axis=1)]
    states = []
    # Q4 contraction is bit 2, the artificial exponent step bit 1 and
    # Q5 contraction bit 0. In each projection slot zero means split.
    for i in range(2):
        g, u = gate[..., i], up[..., i]
        need(np.max(np.abs(g)) < 80, "outside finite exp contract")
        y = np.exp(-g.astype("<f8")).astype("<f4")
        for t in (y, np.nextafter(y, np.float32("inf"))):
            active = u * (g / (np.float32(1) + t))
            data = quantize(active)
            out = project(slab, data)
            stages.extend((active, data[2], out))
            states.append((active, data, out))
    doc = {
        "stages": [sha(v.tobytes()) for v in stages],
        "gate": changes(gate[..., 0], gate[..., 1]),
        "up": changes(up[..., 0], up[..., 1]),
        "arms": compare(states),
    }
    return doc, np.stack([v[2][..., j] for v in states for j in (0, 1)], axis=0)


def merge(values, prob):
    need(
        values.shape == (8, 16, 2048)
        and prob.shape == (2, 8)
        and values.dtype == prob.dtype == np.dtype("<f4"),
        "merge layout",
    )
    a = values.reshape(8, 2, 8, 2048)
    y = a[:, :, 0] * prob[None, :, 0, None]
    for i in range(1, 8):
        y += a[:, :, i] * prob[None, :, i, None]
    need(np.all(np.isfinite(y)), "nonfinite merge")
    return {
        "changes": [changes(y[0], v) for v in y],
        "sha": [sha(v.tobytes()) for v in y],
    }


def reference(rows, samples):
    records = []
    decoded = {}
    for row, (bank, x, prob) in zip(rows, samples, strict=True):
        doc, result = trace(bank, x)
        records.append(doc)
        if row["tag"][0] == "decode":
            key = str(row["tag"][1])
            if key not in decoded:
                decoded[key] = (np.empty((8, 16, 2048), "<f4"), prob, Counter())
            out, weight, used = decoded[key]
            need(prob.tobytes() == weight.tobytes(), "mixed frames")
            out[:, row["slots"]] = result
            used.update(row["slots"])
        else:
            need(prob is None, "misplaced router weights")
    totals = {}
    for key, (out, prob, used) in decoded.items():
        need(used == Counter(range(16)), "missing rank")
        totals[key] = merge(out, prob)
    return {"records": records, "weighted": totals}
