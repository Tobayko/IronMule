"""Decode the two mapping directions independently. The final join is exact."""

import numpy as np

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_bind126 as wire
from .dream_match import need

MAGIC = 0x494D00B5
PAIRS = wire.LAYERS
PROJECTIONS = 2 * PAIRS
LAYOUT = ((1, 1, 2048, 512), (8, 8, 512, 2048))


def ticket(scope, label, index, ref):
    need(
        type(scope) is str
        and DIGEST.fullmatch(scope)
        and scope != "0" * 64
        and type(label) is str
        and 0 < len(label) <= 100
        and type(index) is int
        and 0 <= index < len(ref["full_shapes"]),
        "foreign marker",
    )
    shape = ref["full_shapes"][index]
    need(shape["prompt"] > 0 and not shape["decode"], "decode has no route ticket")
    return sha(
        encode(
            ["dual181", scope, label, index, ref["prompt_sha256"], ref["width"], shape]
        )
    )


def words(n, width):
    return wire.words(n, width) + 4


def forward(dst, stride):
    """CPU arithmetic for the general eight-channel *source* map."""
    need(type(stride) is int and 8 <= stride <= 4096, "source stride")
    return dst // 8 * stride + dst % 8


def decode(raw, n, width, key):
    """Stage one validates each projection separately, including down-only faults."""
    length = words(n, width)
    need(
        type(raw) is bytes
        and len(raw) == 4 * PROJECTIONS * length
        and type(key) is str
        and DIGEST.fullmatch(key)
        and key != "0" * 64,
        "unbound payload",
    )
    cells = np.frombuffer(raw, "<i4").reshape(PROJECTIONS, length)
    size = 8 * n
    tiles = (length - 20 - 3 * size) // 4
    for i, slot in enumerate(cells):
        need(
            slot[:8].tolist() == [MAGIC, i, n, width, 256, tiles, size, length]
            and slot[8:16].tobytes() == bytes.fromhex(key)
            and slot[16:20].tolist() == list(LAYOUT[i % 2]),
            "foreign slot or stride",
        )
    start = 20 + tiles * 4
    tables = cells[:, 20:start].reshape(PROJECTIONS, tiles, 4)
    dst = cells[:, start : start + size]
    source = cells[:, start + size : start + 2 * size]
    picks = cells[:, start + 2 * size :].reshape(PROJECTIONS, n, 8)
    need(
        np.all((0 <= picks) & (picks < 256))
        and np.all(np.diff(np.sort(picks, axis=-1), axis=-1) > 0),
        "invalid top eight",
    )
    selected = picks.reshape(PROJECTIONS, size)
    need(
        np.array_equal(dst, np.argsort(selected, axis=1, kind="stable")),
        "scatter differs from picks",
    )
    need(
        np.all(np.take_along_axis(source[::2], dst[::2], axis=1) == np.arange(size)),
        "invalid inverse",
    )
    # Dense down has sis1=8, so the two arrays must agree there. This is
    # not independent evidence that the two projections chose the same rows.
    need(
        np.array_equal(source[1::2], forward(dst[1::2], LAYOUT[1][1])),
        "invalid forward",
    )
    for role in (0, 1):
        wire.routes._validate(tables[role::2], dst[role::2], n, width)
    ends = np.stack([np.cumsum(np.bincount(line, minlength=256)) for line in selected])
    need(np.array_equal(tables[:, -256:, 2], ends), "route histogram")
    return cells, tables, dst, picks


def compare(decoded):
    cells, tables, dst, picks = decoded
    result = []
    for i in range(PAIRS):
        up = 2 * i
        down = up + 1
        same_rows = np.all(picks[up] == picks[down], axis=1)
        result.append(
            {
                "layer": i,
                "up": sha(cells[up].tobytes()),
                "down": sha(cells[down].tobytes()),
                "routing": sha(picks[up].tobytes()),
                "changed_rows": int(np.count_nonzero(~same_rows)),
                "table_matches": np.array_equal(tables[up], tables[down]),
                "scatter_matches": np.array_equal(dst[up], dst[down]),
            }
        )
    return result


def unpack(raw, n, width, key):
    results = compare(decode(raw, n, width, key))
    need(
        all(
            r["table_matches"] and r["scatter_matches"] and not r["changed_rows"]
            for r in results
        ),
        "projection disagreement",
    )
    return results
