"""Independent model of the Q4_K weight path in a J=8 K=2048 CTA.

Count a region once per warp and *instruction*. L1/L2 hits, replay,
transactions, DRAM traffic and wall time are not observable here.
"""

from collections import Counter

import numpy as np

from ironmule import expert_sector_layout as layout
from ironmule._experience_store import encode, sha

from .dream_match import need
from .dream_pairs494_counters import same

OLD_H = ((4096, 4096), (18432, 7680))
LOW_H = ((2048, 512), (16384, 4096))
SHADOW = {"grant": False, "service": False, "device": False, "performance": None}


def stream(shape):
    """Build the physical stream by transposition, without using the index formula."""
    need(type(shape) is layout.Stripe, "invalid layout")
    rows, k = shape.rows, shape.depth
    values = np.arange(36864, dtype="<u4").reshape(512 // rows, rows, 8 // k, k, 9)
    groups = values.transpose(0, 2, 3, 1, 4).reshape(-1, k * rows, 9)
    h = groups[:, :, 0]
    q = groups[:, :, 1:].reshape(len(h), -1)
    return np.concatenate((h, q) if shape.first else (q, h), axis=1).ravel()


def bijection(shape):
    inverse = stream(shape)
    physical = np.empty_like(inverse)
    physical[inverse] = np.arange(36864, dtype="<u4")
    actual = np.fromiter(map(shape.forward, range(36864)), dtype="<u4", count=36864)
    reverse = np.fromiter(map(shape.inverse, range(36864)), dtype="<u4", count=36864)
    need(
        np.array_equal(inverse, reverse)
        and np.array_equal(physical, actual)
        and np.array_equal(reverse[actual], np.arange(36864)),
        "non-invertible address",
    )
    whole = actual.reshape(512, 8, 9).astype(np.int64)
    need(np.all(np.diff(whole[:, :, 1:], axis=-1) == 1), "split payload")
    change = (whole[:, 1::2] - whole[:, ::2]) * 16
    head, body = shape.odd_bytes
    need(
        np.all(change[:, :, 0] == head) and np.all(change[:, :, 1:] == body),
        "nonlocal displacement",
    )
    return physical, sha(inverse.tobytes())


def _touched(address, unit):
    cells = np.sort(address // unit, axis=-1)
    return cells.shape[0] + int(np.count_nonzero(np.diff(cells, axis=-1)))


def _requests(address, repeat):
    need(address.shape[-1] == 32 and repeat in (1, 2, 4), "missing warp lane")
    # Discard repeated lanes only after checking that they are identical.
    if repeat > 1:
        need(
            np.array_equal(np.repeat(address[:, ::repeat], repeat, axis=1), address),
            "different broadcast",
        )
    return [_touched(address, 2), _touched(address, 8)]


def warps(physical, paired):
    """Each row site denotes 16 bytes. Keep planes disjoint in the index."""
    need(
        physical.dtype == np.dtype("<u4")
        and physical.shape == (36864,)
        and type(paired) is bool,
        "bad plane",
    )
    height, ctas = (32, 16) if paired else (64, 8)
    tid = np.arange(256).reshape(1, 1, 8, 32)
    k = np.arange(8).reshape(1, 8, 1, 1)
    row0 = height * np.arange(ctas).reshape(ctas, 1, 1, 1)

    def lookup(plane, r, p):
        logical = ((row0 + r) * 8 + k) * 9 + p
        need(np.all((logical >= 0) & (logical < 36864)), "escaping expert")
        return (physical[logical] + plane * 36864).reshape(-1, 32)

    # A CTA loads metadata independently for each half of a Q4 block.
    # In a pair, two disjoint warp panels access the same X rows.
    slot = tid % 128 if paired else tid
    h = lookup((slot >> 1) & 1, slot // 4, 0)
    # Each payload warp issues four adjacent rows, across 8 chunks each.
    loads = []
    for step in range(2 if paired else 4):
        r = tid // 8 + 32 * step
        loads.append(lookup((r >> 3) & 1, 8 * (r // 16) + (r & 7), 1 + tid % 8))
    q = np.concatenate(loads)
    need(h.size == 16384 * (1 + int(paired)) and q.size == 65536, "lost instruction")
    counts = np.bincount(np.concatenate([h.ravel(), q.ravel()]), minlength=73728)
    need(
        len(counts) == 73728
        and Counter(counts.tolist())
        == Counter({1: 65536, 2 * (1 + int(paired)): 8192}),
        "lost, duplicated or aliased packet",
    )
    return h, q


def estimate(physical, paired, misalignment):
    need(
        type(misalignment) is int and misalignment in range(0, 128, 16),
        "nonpacket offset",
    )
    h, q = warps(physical, paired)
    return (_requests(h + misalignment // 16, 2), _requests(q + misalignment // 16, 1))


def prove(shape):
    physical, order = bijection(shape)
    exact = layout.prices(shape)
    evidence = []
    for paired in (False, True):
        h, q = warps(physical, paired)
        aligned = (_requests(h, 2), _requests(q, 1))
        expected = tuple(
            [v * (4 if paired and j == 0 else 2) for v in group]
            for j, group in enumerate(exact)
        )
        need(aligned == expected, "two estimators disagree")
        rates = []
        for phase in range(8):
            pair = (_requests(h + phase, 2), _requests(q + phase, 1))
            need(
                pair[0][0] >= 4096 * (1 + int(paired)) and pair[1][0] >= 32768,
                "impossible lower bound",
            )
            rates.append(pair)
        evidence.append(rates)
    return exact, {
        "layout": shape.wire(),
        "identity": shape.identity(),
        "stream": order,
        "phases": evidence,
    }


def logical(width):
    need(type(width) is int and width in range(17), "unsupported shape")
    if not width:
        return {
            "header": 0,
            "payload": 0,
            "activation": 0,
            "ids": 0,
            "descriptor": 2 * 4 * 256 * 8,
        }
    ctas = 16 if width > 8 else 8
    return {
        "header": ctas * 8 * 256 * 16,
        "payload": 2 * 512 * 8 * 128,
        "activation": ctas * width * 16 * 144,
        "ids": 4 * width * ctas,
        "descriptor": 3 * 4 * 256 * ctas,
    }


def layer(record):
    widths = record["widths"]
    need(
        len(widths) == 17 and all(type(n) is int and n >= 0 for n in widths),
        "missing widths",
    )
    singles, pairs = sum(widths[1:9]), sum(widths[9:])
    weights = Counter()
    for i, n in enumerate(widths):
        weights.update({k: v * n for k, v in logical(i).items()})
    writer = record["writer"]["global_input"]
    need(
        weights.total() + writer == record["after"]["global_input"],
        "unexplained requested byte",
    )
    result = {
        "single": singles,
        "pair": pairs,
        "empty": widths[0],
        "requested": dict(weights),
        "writer": writer,
        "unique_per_group_sum": (singles + pairs) * 2 * layout.PLANE,
    }
    for label, unit in (("current", OLD_H), ("resident", LOW_H)):
        parts = [2 * (singles + 2 * pairs), 2 * (singles + pairs)]
        fields = {
            k: {"sectors": parts[j] * unit[j][0], "segments": parts[j] * unit[j][1]}
            for j, k in enumerate(("header", "payload"))
        }
        result[label] = fields
    return result


def census(records):
    for i in range(17):
        key = ("single" if i < 9 else "pair") + str(i)
        need(
            sum(logical(i).values())
            == records["prices"][key]["current"]["global_input"],
            "incorrect source cost",
        )
    rows = [layer(x) for x in records["layers"]]
    need(len(rows) == 246, "missing recorded group")
    result = {}
    for key, lo, hi in (
        ("primary", 0, 9),
        ("initial", 0, 66),
        ("repeat", 66, 87),
        ("original", 0, 87),
        ("expanded", 87, 246),
        ("all", 0, 246),
    ):
        scope = rows[lo:hi]
        totals = Counter()
        for row in scope:
            for field in ("single", "pair", "empty", "unique_per_group_sum", "writer"):
                totals[field] += row[field]
            totals.update(row["requested"])
            for state in ("current", "resident"):
                for rates in row[state].values():
                    totals.update({state + "_" + k: v for k, v in rates.items()})
        before = totals["current_sectors"]
        after = totals["resident_sectors"]
        need(
            before - after == 8192 * totals["single"] + 12288 * totals["pair"]
            and totals["unique_per_group_sum"] + 131072 * totals["pair"] == 32 * after,
            "weight region accounting",
        )
        result[key] = dict(totals)
    return result, rows


def search(records):
    measured = {}
    proof = []
    for item in layout.candidates():
        price, record = prove(item)
        proof.append(record)
        measured[item] = price
    selected = layout.select(measured)
    need(
        measured[layout.ORIGINAL] == OLD_H
        and layout.FLOOR == LOW_H
        and len(proof) == 80,
        "baseline conflict",
    )
    need(set(selected) == {v for v in measured if v.rows >= 8}, "unexpected optimum")
    same(len(selected), 56)
    need(len({p["stream"] for p in proof}) == 80, "aliased reward")
    counts, layers = census(records)
    return (
        dict(
            options=[v.wire() for v in selected],
            counts=counts,
            programs=sha(encode(proof)),
            layers=sha(encode(layers)),
            trials=len(measured),
            contract="aligned128_16B_packet_32B_sector_128B_segment_by_instruction",
            **SHADOW,
        ),
        proof,
        layers,
    )
