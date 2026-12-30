"""Dense Q8_0 geometry from a pinned Qwen GGUF prefix, never from latency."""

import struct
from collections import Counter
from math import ceil

from ironmule._experience_store import encode, sha

from . import dream_cost119 as cost
from . import dream_expert_shape as header
from .dream_match import need

# K, M. Each layer has dense shared experts. Under the standard graph the
# final FFN sees only the requested logits after the pre-NextN crop.
SHARED = {
    "ffn_down_shexp": (512, 2048),
    "ffn_gate_shexp": (2048, 512),
    "ffn_up_shexp": (2048, 512),
}
RECURRENT = {
    "attn_gate": (2048, 4096),
    "attn_qkv": (2048, 8192),
    "ssm_alpha": (2048, 32),
    "ssm_beta": (2048, 32),
    "ssm_out": (4096, 2048),
}
FULL = {
    "attn_q": (2048, 8192),
    "attn_k": (2048, 512),
    "attn_v": (2048, 512),
    "attn_output": (4096, 2048),
}


def projections():
    for layer in range(40):
        attention = RECURRENT if (layer + 1) % 4 else FULL
        for role, shape in (attention | SHARED).items():
            yield f"blk.{layer}.{role}.weight", shape, layer == 39 and role in SHARED


def descriptors(raw):
    proof = header.inspect(raw)
    # First descriptor in this exact prefix. Re-read all records, including
    # non-Q8 tensors, and require the complete table to end on the final byte.
    pos = 10_943_439
    found = {}
    seen = set()
    for _ in range(733):
        (length,) = struct.unpack_from("<Q", raw, pos)
        pos += 8
        name = raw[pos : pos + length].decode()
        pos += length
        (rank,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        dims = struct.unpack_from("<" + "Q" * rank, raw, pos)
        pos += rank * 8
        dtype, offset = struct.unpack_from("<IQ", raw, pos)
        pos += 12
        need(name not in seen and offset % 4 == 0, "descriptor table")
        seen.add(name)
        if dtype == 8:
            found[name] = dims
    expected = {key: shape for key, shape, _ in projections()}
    need(
        pos == len(raw) and found == expected | {"token_embd.weight": (2048, 248320)},
        "unexpected dense map",
    )
    return {
        "header": proof["header"],
        "q8": len(found),
        "map": sha(encode(found)),
        "omitted": [key for key, _, crop in projections() if crop]
        + ["token_embd.weight"],
    }


def widths(fallback):
    return (
        (8, 16, 32, 64, 128)
        if fallback
        else (8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128)
    )


def config(n, k, m):
    """Pinned SM86 source, single sample and channel, no fusion, K aligned."""
    need(
        all(type(v) is int and 0 < v <= 8192 for v in (n, k, m)) and k % 256 == 0,
        "unsupported shape",
    )
    j = min(widths(m % 128 != 0), key=lambda x: ceil(n / x))
    tiles = ceil(m / 128) * ceil(n / j)
    grid = (
        tiles
        if 100 * tiles // (84 * ceil(tiles / 84)) >= 90
        else min(84, tiles * (k // 256))
    )
    return j, tiles, grid


def ownership(n, k, m, j, grid):
    """Invert the partition. Assign each chunk to its producer, then check
    the exact element footprint. No source-level backwards reduction walk.
    """
    need(
        all(type(v) is int and v > 0 for v in (n, k, m, j, grid))
        and k % 256 == 0
        and j in widths(m % 128 != 0)
        and grid <= 1024
        and max(n, k, m) <= 8192,
        "unsupported partition",
    )
    columns = ceil(n / j)
    tiles = ceil(m / 128) * columns
    chunks = k // 256
    work = tiles * chunks
    need(work <= 65536, "partition size")
    # Chunk c belongs to the first block whose exclusive stop exceeds c.
    owners = [((c + 1) * grid - 1) // work for c in range(work)]
    active = []
    produced = set()
    writes = useful = with_output = 0
    for tile in range(tiles):
        series = list(dict.fromkeys(owners[tile * chunks : (tile + 1) * chunks]))
        if len(series) == 1:
            continue
        sink, *sources = reversed(series)
        need(not produced.intersection(sources), "multiple partial tiles per producer")
        produced.update(sources)
        active.append([sink, tile, sources])
        it, jt = divmod(tile, columns)
        rows = min(128, m - it * 128)
        cells = rows * min(j, n - jt * j)
        writes += cells
        useful += cells * len(sources)
        with_output += ceil(rows / 32)
    need(len({r[0] for r in active}) == len(active), "duplicate reducer")
    return {
        "ctas": grid * 4,
        "reducing": 4 * len(active),
        "writing": with_output,
        "tiles": tiles,
        "split": len(active),
        "partials": len(produced),
        "read_elements": len(produced) * 128 * j,
        "contributing_elements": useful,
        "written_elements": writes,
        "routes": active,
    }


def cases():
    return Counter(shape for _, shape, crop in projections() if not crop)


def schedules():
    for n in sorted(cost.WIDTHS):
        for k, m in sorted(cases()):
            j, tiles, grid = config(n, k, m)
            need(tiles % grid != 0, "unexpected tiling without fixup")
            yield n, k, m, j, grid
    # Synthetic branch controls. Include empty producers, an unsplit grid,
    # K=256, a multi-tile span with a tail and thin row/column boundary cases.
    yield from (
        (13, 256, 32, 16, 7),
        (8, 512, 256, 8, 2),
        (27, 512, 129, 16, 11),
        (131, 768, 257, 64, 5),
        (117, 1024, 383, 128, 9),
        (83, 512, 4096, 96, 33),
    )


def schedule():
    return "".join(" ".join(map(str, c)) + "\n" for c in schedules()).encode()
