"""Invert the dense rank-to-writer relation before injecting post-map faults."""

import struct
from collections import Counter

import numpy as np

from ironmule._experience_store import sha

from . import dream_vectors182 as vectors
from .dream_match import need

WIRE = "dcaffe61000456e53071045bcdacdc2072868f92f7a6c32c02e0703f08693b44"
# case, down, fault, cells, writes, holes, repeated hits, rejected, wrong payload
FRAME = struct.Struct("<9I")
FAULTS = ("original", "swap", "duplicate", "extend", "gate_or_half", "alias", "outside")


def inverse(picks, width):
    """No scatter input. Compute each owner's tile and column by occurrence."""
    need(
        type(picks) is bytes
        and type(width) is int
        and (len(picks), width) in ((880, 8), (2384, 16))
        and all(len(set(picks[i : i + 8])) == 8 for i in range(0, len(picks), 8)),
        "bad ranks",
    )
    counts = Counter(picks)
    ends = np.cumsum([counts[e] for e in range(256)]).tolist()
    seams = (len(picks) + width - 1) // width
    used = Counter()
    owners = []
    for e in picks:
        chunk, j = divmod(used[e], width)
        used[e] += 1
        low = ends[e] - counts[e] + chunk * width
        boundary = (-low) % width
        # The first alignment boundary inside the interval names a seam.
        # Only a final short fragment may need the expert's overflow slot.
        tile = (low + boundary) // width if low + boundary < ends[e] else seams + e
        owners.append((tile, j))
    return np.asarray(owners, dtype="<i4")


def extra():
    """Distinct top-8 selections with full, boundary and empty J16 tiles."""
    # Eight separate expert ranges receive the same multiplicities.
    sizes = [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 41, 43, 45]
    need(sum(sizes) == 298, "boundary size")
    return bytes(
        32 * rank + e
        for e, count in enumerate(sizes)
        for _ in range(count)
        for rank in range(8)
    )


def inputs(data):
    _, wire, groups = vectors.vectors(data)
    need(sha(wire) == WIRE, "V182 wire changed")
    native = [o for a, u, d, o in vectors.cases(data) if a == 0 and u == d == o]
    need(len(native) == 12, "missing native input")
    spare = vectors.spare(298, 16)[0][0]
    offset = 0
    for i, group in enumerate(groups):
        n, j = group["n"], group["width"]
        end = offset + 78 * 4 * vectors.dual.words(n, j)
        if i != 1:
            _, tables, ds, picks = vectors.dual.decode(
                wire[offset:end], n, j, group["key"]
            )
            for index, original in enumerate(native if i == 0 else [spare]):
                pos = 2 * index
                need(
                    all(
                        bytes(picks[p].astype("u1")) == original for p in (pos, pos + 1)
                    )
                    and np.array_equal(ds[pos], ds[pos + 1])
                    and np.array_equal(tables[pos], tables[pos + 1]),
                    "unpaired records",
                )
                yield original, j, tables[pos], ds[pos]
        offset = end
    picks = extra()
    yield picks, 16, *vectors.arrays(picks, 16)


def bind(picks, width, table, dst):
    size = len(picks)
    owners = inverse(picks, width)
    need(
        table.shape == ((size + width - 1) // width + 256, 4)
        and dst.shape == (size,)
        and table.dtype == dst.dtype == np.dtype("<i4")
        and sorted(dst.tolist()) == list(range(size)),
        "invalid layout",
    )
    active = 0
    pair = short = None
    for jt, (e, low, high, reserved) in enumerate(table.tolist()):
        need(
            0 <= e < 256
            and 0 <= low <= high <= size
            and high - low <= width
            and not reserved,
            "invalid span",
        )
        if high == low:
            continue
        active += high - low
        need(
            all(
                picks[d] == e and tuple(owners[d]) == (jt, j)
                for j, d in enumerate(dst[low:high])
            ),
            "wrong owner",
        )
        if (
            pair is None
            and high - low >= 2
            and (size != 880 or dst[low] < 440 <= dst[high - 1])
        ):
            pair = jt
        if short is None and high - low < width and high < size:
            short = jt
    need(active == size and pair is not None and short is not None, "missing control")
    return owners, pair, short


def prepare(data):
    wire = bytearray(struct.pack("<I", 14))
    predictions = []
    for case, (picks, width, table, dst) in enumerate(inputs(data)):
        owners, pair, short = bind(picks, width, table, dst)
        total = len(picks)
        high = table[short, 2]
        next_tile = int(owners[dst[high], 0])
        need(next_tile != short, "overlap")
        wire.extend(struct.pack("<5I", total, width, len(table), pair, short))
        wire.extend(table.tobytes() + dst.tobytes() + owners.tobytes())
        for down, stride in enumerate((512, 2048)):
            cells = total * stride
            for fault in range(len(FAULTS)):
                if width == 8 and fault == 5:
                    continue
                # A duplicate keeps the first writer. The extension sees the
                # next valid id, which may have already been written.
                wrong = [
                    0,
                    2,
                    0,
                    int(short < next_tile),
                    total,
                    int((owners[:, 1] >= 8).sum()),
                    0,
                ][fault]
                predictions.append(
                    [
                        case,
                        down,
                        fault,
                        cells,
                        cells + stride * int(fault == 3),
                        stride * int(fault in (2, 6)),
                        stride * int(fault in (2, 3)),
                        stride * int(fault == 6),
                        wrong * stride,
                    ]
                )
    need(
        len(predictions) == 172 and max(row[-1] for row in predictions) > 0,
        "incomplete predictions",
    )
    return bytes(wire), b"".join(FRAME.pack(*row) for row in predictions)
