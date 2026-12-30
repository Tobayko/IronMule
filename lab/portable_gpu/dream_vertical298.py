"""Reproduce the original CPU panels and add disjoint, untuned challenges.

All activations are synthetic. A concatenation is a controlled routing stressor,
never a trace of a request or proof of the effect of an arrival schedule.
"""

import hashlib
from collections import Counter
from struct import pack, unpack_from

import numpy as np
from ironmule._experience_store import encode, sha

from . import dream_bit268 as old
from .dream_match import need

plan = old.plan
STUDY = "e856655f82bc510478b4ccff9bca8531c4f7c9444b1dddb97d8244648a619b4f"
BOOK = "6508f85012aaddd92e492e62ac635378503d70f320ca67bc8504ffc374d41124"
PRIOR = "4d8b6a8c6947b78b4d18f4f335cd53ea15ae82b6a47526d6d836c3dc394c75ce"
COUNT = 96
WEIGHTS = 3 * 256 * 32 * 8 * 144
TRAIN = tuple(range(36)) + tuple(range(48, 72))
SEEN = tuple(range(36, 48))
NEW = tuple(range(72, COUNT))
NAMES = ("spread", "shift", "local", "burst")


def layouts(banks):
    """External oracle; two contiguous 16-row strips, no padding."""
    need(len(banks) == WEIGHTS, "weight extent")
    x = np.frombuffer(banks, "<u4").reshape(-1, 16, 8, 36)
    y = x.transpose(0, 2, 3, 1).copy(order="C")
    need(y.transpose(0, 3, 1, 2).tobytes() == banks, "not invertible")
    return sha(y.tobytes())


def shape(ids):
    """Predictor inputs available before computation. No labels or case IDs."""
    n = len(ids) // 8
    need(
        type(ids) is bytes
        and len(ids) == 8 * n
        and 2 <= n <= 256
        and all(len(set(ids[i : i + 8])) == 8 for i in range(0, len(ids), 8)),
        "invalid expert assignment",
    )
    counts = Counter(ids)
    hist = [0] * 8
    for v in counts.values():
        whole, tail = divmod(v, 8)
        hist[7] += whole
        if tail:
            hist[tail - 1] += 1
    need(sum(c * j for j, c in enumerate(hist, 1)) == len(ids), "lost slots")
    return {"experts": len(counts), "max": max(counts.values()), "live": hist}


def unpack(book, payload):
    need(
        sha(encode(book) + b"\n") == BOOK
        and sha(payload) == book["vectors"]
        and unpack_from("<4i", payload) == (267, old.COUNT, 32, 3),
        "unknown panel or worker input",
    )
    cursor = 16 + WEIGHTS
    ranks = {}
    for i, row in enumerate(book["panels"]):
        n = row["tokens"]
        need(unpack_from("<3i", payload, cursor) == (i, row["layer"], n), "prefix")
        cursor += 12
        ids = payload[cursor : cursor + 8 * n]
        cursor += 8 * n
        y = payload[cursor : cursor + 16 * 144 * n]
        cursor += len(y)
        need(sha(ids) == row["ids"] and sha(y) == row["ds4"], "rank or activation")
        ranks[row["tag"]] = ids
    need(cursor == len(payload) and len(ranks) == old.COUNT, "incomplete old panel")
    return ranks


def challenges(ranks):
    for rep in range(2):
        for layer in range(3):
            a = ranks[f"equal-11-{rep}-{layer}"]
            b = ranks[f"mixed-11-{rep}-{layer}"]
            need(len(a) == 110 * 8 and len(b) == 52 * 8, "pair length")
            yield f"join-{rep}-{layer}", layer, a[: 55 * 8] + b[-26 * 8 :]
    used = {len(row) // 8 for row in ranks.values()} | {81}
    for i in range(18):
        d = hashlib.shake_256(bytes.fromhex(STUDY) + bytes([i])).digest(512)
        if i < 6:
            n = 110 if i < 3 else 52
        else:
            lo, hi = ((2, 50), (51, 125), (126, 256))[i % 3]
            n = next(
                lo + k % (hi - lo + 1) for k in d if lo + k % (hi - lo + 1) not in used
            )
            used.add(n)
        pos = 1 + d[15] % (n - 1)
        mode = (i - 6) % 4
        ids = bytearray()
        for t in range(n):
            start = (
                8 * t,
                11 * t if t < pos else d[4] + t // 3,
                17 * (t // 9) + t % 4,
                d[16 + t] if t % 17 < 3 else (t // 17) * 7,
            )[mode]
            ids.extend((d[6] + (start + j) * (d[7] | 1)) & 255 for j in range(8))
        yield f"{NAMES[mode]}-{i}-{n}", i % 3, bytes(ids)


def extend(book, payload):
    ranks = unpack(book, payload)
    banks = payload[16 : 16 + WEIGHTS]
    need(sha(banks) == book["banks"], "unknown bank")
    decoded = plan.decode(banks)
    output = bytearray(pack("<4i", 298, COUNT, 32, 3) + payload[16:])
    rows = [{**r, **shape(ranks[r["tag"]])} for r in book["panels"]]
    for tag, layer, ids in challenges(ranks):
        n = len(ids) // 8
        _, _, info = plan.rules.oracle(ids)
        y = plan.activation(tag, n)
        packed = y[2].tobytes()
        bank = tuple(v[layer] for v in decoded)
        result = plan.reference(bank, y, ids)
        pos = (len(rows) * 29 + 19) % len(ids)
        control = plan.oracle.project(
            tuple(v[ids[pos]] for v in bank),
            tuple(v[pos // 8 : pos // 8 + 1] for v in y),
        )
        need(control[0, :, 0].tobytes() == result[pos].tobytes(), "crosscheck")
        output += pack("<3i", len(rows), layer, n) + ids + packed
        rows.append(
            {
                "tag": tag,
                "set": "joined" if tag.startswith("join-") else "novel",
                "layer": layer,
                "tokens": n,
                "ids": sha(ids),
                "tiles": info["active"],
                "pairs": info["pairs"],
                "ds4": sha(packed),
                "crosscheck": pos,
                "outputs": sha(result.tobytes()),
                **shape(ids),
            }
        )
    need(
        len(rows)
        == len({r["ids"] for r in rows})
        == len({r["ds4"] for r in rows})
        == COUNT
        and all(sum(r["live"]) == r["tiles"] for r in rows),
        "duplicate or invalid panel",
    )
    return bytes(output), {
        **book,
        "study": 298,
        "parent": BOOK,
        "panels": rows,
        "vectors": sha(output),
        "bytes": len(output),
        "packed": layouts(banks),
        "packing_bytes": WEIGHTS,
    }
