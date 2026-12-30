"""Standard library reconstruction of synthetic ranks, DS4 and scatter buffers."""

import hashlib
import struct
from collections import Counter

from . import dream_device284 as d

need = d.need


def ranks(i, hist):
    """Only expert counts cross from CPU observations. Never replay a user's input."""
    n = d.LENGTHS[i]
    if i < 8:
        need(
            type(hist) is list
            and len(hist) == 256
            and all(type(x) is int and 0 <= x <= n for x in hist)
            and sum(hist) == 8 * n,
            "bad histogram",
        )
        rows = [[] for _ in range(n)]
        pos = 0
        for e, count in enumerate(hist):
            for slot in range(pos, pos + count):
                rows[slot % n].append(e)
            pos += count
        rows = [d.rank(rows[j], ["rank", i, j]) for j in d.rank(range(n), ["token", i])]
    else:
        need(hist is None, "foreign holdout data")
        style = (i - 8) % 4
        bits = hashlib.shake_256(d.salt(["control", i])).digest(n * 2)
        rows = []
        for j in range(n):
            start = bits[j]
            if style == 0:
                row = [0, 255, *[1 + (start + 13 * k) % 254 for k in range(6)]]
            elif style == 1:
                row = [(j * 17 + 65 * k) % 256 for k in range(8)]
            elif style == 2:
                row = [(32 * (j // 11) + (start % 6) + k) % 256 for k in range(8)]
            else:
                row = [(start + (bits[n + j] | 1) * k) % 256 for k in range(8)]
            rows.append(d.rank(row, ["shuffle", i, j]))
    need(
        len(rows) == n and all(len(r) == len(set(r)) == 8 for r in rows),
        "duplicate or missing rank",
    )
    return bytes(x for row in rows for x in row)


def scatter(ids):
    """Rebuild each CUDA seam using compact row ownership, then fill tail descriptors."""
    need(
        type(ids) is bytes and 16 <= len(ids) <= 2048 and not len(ids) % 8, "bad ranks"
    )
    groups = [[] for _ in range(256)]
    for j, e in enumerate(ids):
        need(not groups[e] or groups[e][-1] // 8 < j // 8, "expert twice")
        groups[e].append(j)
    dst = [j for group in groups for j in group]
    table = []
    lo = 0
    bounds = []
    for group in groups:
        hi = lo + len(group)
        bounds.append((lo, hi))
        lo = hi
    for pos in range(0, len(ids), 8):
        e = ids[dst[pos]]
        lo, hi = bounds[e]
        first = lo + (pos - lo) // 8 * 8
        table.append([e, first, min(hi, first + 8), 0])
    for e, (lo, hi) in enumerate(bounds):
        if hi > lo:
            j = (hi - 1) // 8
            if table[j][0] == e:
                lo = table[j][2]
        table.append([e, lo, hi, 0])
    cover = bytearray(len(ids))
    for e, lo, hi, pad in table:
        need(
            0 <= lo <= hi <= len(ids)
            and hi - lo <= 8
            and pad == 0
            and all(ids[dst[j]] == e for j in range(lo, hi)),
            "unsafe tile",
        )
        for j in range(lo, hi):
            cover[j] += 1
    need(cover == bytes([1]) * len(ids), "write-set does not partition output")
    return table, dst


def signed(i):
    """Each nonzero group contains a signed peak. Power-of-two scales are exact."""
    n = d.LENGTHS[i]
    buf = hashlib.shake_256(d.salt(["ds4", i])).digest(n * 64 * 33)
    for j in range(n * 64):
        block = buf[33 * j : 33 * j + 33]
        if (j + i) % 173 == 0:
            yield 0.0, bytes(32)
        else:
            scale = 2.0 ** (-8 + (block[0] % 3))
            digits = bytearray(block[1:].replace(b"\x80", b"\x81"))
            digits[(j + i) % 32] = 127 if j % 2 else 129
            yield scale, bytes(digits)


def ds4(i, dst):
    n = d.LENGTHS[i]
    need(len(dst) == 8 * n and sorted(dst) == list(range(8 * n)), "bad destination")
    it = iter(signed(i))
    token = []
    for _ in range(n):
        slabs = []
        for _ in range(16):
            raw = bytearray()
            meta = bytearray()
            for _ in range(4):
                scale, values = next(it)
                total = sum(struct.unpack("<32b", values))
                meta.extend(struct.pack("<ee", scale, total * scale))
                raw.extend(values)
            slabs.append(bytes(meta + raw))
        token.append(slabs)
    return b"".join(token[col // 8][k] for k in range(16) for col in dst)


def panel(i, hist):
    need(type(i) is int and 0 <= i < len(d.LENGTHS), "bad shape")
    ids = ranks(i, hist)
    table, dst = scatter(ids)
    y = ds4(i, dst)
    ids_dst = struct.pack(f"<{len(dst)}i", *dst)
    desc = b"".join(struct.pack("<4i", *tile) for tile in table)
    need(
        len(y) == len(dst) * 2304 and len(desc) == (d.LENGTHS[i] + 256) * 16,
        "extent mismatch",
    )
    # The upstream stock reads eight destination indices even for one live column.
    data = (y + bytes(8 * 144), ids_dst + bytes(32), desc)
    active = [tile for tile in table if tile[1] < tile[2]]
    widths = Counter(hi - lo for _, lo, hi, _ in active)
    summary = {
        "panel": i,
        "n": d.LENGTHS[i],
        "source": "cpu-counts" if i < 8 else "held-out",
        "ranks": d.digest(ids),
        "buffers": [d.digest(piece) for piece in data],
        "busy": len(set(ids)),
        "tiles": len(active),
        "widths": [widths[j] for j in range(1, 9)],
    }
    return data, summary, ids, table, dst


def challenge(i, table, dst):
    """Two active experts with contrasting widths, including partial tiles."""
    active = [t for t in table if t[2] > t[1]]

    def key(t):
        return (t[2] - t[1], d.digest(d.salt([i, t])))

    first = max(active, key=key)
    last = min((t for t in active if t[0] != first[0]), key=key)
    return [(e, dst[lo:hi]) for e, lo, hi, _ in (first, last)]
