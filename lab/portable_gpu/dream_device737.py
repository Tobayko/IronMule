"""Make a single SM86 image exercise five controlled routing decisions.

This module only constructs validated descriptors and checks existing cubins.
It does not initialize CUDA, time the GPU or authorize a serving change.
The 512 output rows are partitioned by CTA and, for paired owners, by
row half. Counting tag bits alone cannot prove this partition.
"""

from __future__ import annotations

import itertools
import struct
from collections import Counter

from . import dream_device284 as stock
from . import dream_device284_vectors as vectors

need = stock.need
POLICIES = ("legacy", "narrow", "pair", "both", "native")
TILE = struct.Struct("<4i")
SHARED = 18_720
SYMBOLS = {
    "routed": (
        "_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb1ELb0EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD_",
        "5b659f028fdbbfe7aea3aa9f378f91e1dbb6a8c5d28c176afcd665645a3b8339",
        "8df0ba255416529d16f6906c0e8a180d993dbae31cdc6b85275f9c53e886d617",
        140,
        stock.SMEM["routed"],
    ),
    "columns": (
        "_Z15im_columns631_7ILi8EEvPKcS1_PKiS3_PK25ggml_cuda_mm_id_tile_specPfi11ggml_glu_opf",
        "b91281db863cf6bbee169e9930f30feea683eb130b3ca0e75a190d3cbf51b890",
        "33e3f05700caf3c2d9741309a0d1cf2840e522188477260205ef74384e865484",
        118,
        SHARED,
    ),
}


def arguments(kind, n, pointers):
    """Use exactly the stock input buffers including the original spare lanes."""
    need(kind in SYMBOLS and type(n) is int and 2 <= n <= 256, "unsupported entry")
    args = stock.args("routed" if kind == "routed" else "expanded", n, pointers)
    extents = (
        stock.BANK,
        stock.BANK,
        8 * n * 2304 + 8 * 144,
        32 * n + 32,
        (256 + n) * TILE.size,
        8 * n * 512 * 4,
    )
    spans = sorted((p, p + s) for p, s in zip(pointers, extents, strict=True))
    need(
        spans[-1][1] <= 1 << 64
        and all(a[1] <= b[0] for a, b in itertools.pairwise(spans)),
        "aliased or wrapping allocation",
    )
    return args


def signature(kind, raw):
    """Decode the binary symbol and parameter records, including the stock ABI."""
    need(
        kind in SYMBOLS and type(raw) is bytes and 0 < len(raw) <= 4 << 20,
        "unexpected image",
    )
    name, image, code, regs, shared = SYMBOLS[kind]
    need(stock.digest(raw) == image, "changed cubin")
    params = arguments(kind, 256, tuple(i << 30 for i in range(1, 7)))
    rec = stock.signature(raw, name, [w for w, _ in params])
    need(
        rec["image"] == image and rec["code"] == code and rec["registers"] == regs,
        "unexpected entry",
    )
    return dict(**rec, dynamic=shared)


def _tag(expert, decision):
    need(
        type(expert) is type(decision) is int
        and 0 <= expert < 256
        and 0 <= decision <= 16,
        "unrepresentable owner",
    )
    payload = expert + (decision << 8)
    return ((8191 - payload) << 13) | payload


def decision(start, end, low):
    """The V480 suffix rule with the V487 field encoding."""
    remain = end - low
    if not remain:
        return 0
    if ((remain - 1) // 8) & 1:
        return min(8, remain - 8)
    return 8 + min(8, remain) if low >= start + 8 else 0


def prepare(ranks, policy):
    """Change only the last word of the canonical table."""
    need(policy in POLICIES, "unknown policy")
    table, _ = vectors.scatter(ranks)
    counts = Counter(ranks)
    bounds = {}
    cursor = 0
    for e in range(256):
        bounds[e] = (cursor, cursor + counts[e])
        cursor += counts[e]
    raw = bytearray()
    for e, lo, hi, pad in table:
        paired = decision(*bounds[e], lo)
        # When pairing is disabled, an isolated tail can itself use the fold.
        if policy == "native" or paired and policy in ("pair", "both"):
            pad = _tag(e, paired)
        elif policy in ("narrow", "both") and 0 < hi - lo <= 4:
            pad = _tag(e, 0)
        raw += TILE.pack(e, lo, hi, pad)
    return bytes(raw)


def _read(word, e):
    if not word:
        return None
    payload = word & 8191
    need(
        payload & 255 == e and word >> 13 == payload ^ 8191 and payload >> 8 <= 16,
        "bad owner or complement",
    )
    return payload >> 8


def _verify_group(active, policy):
    """Independent derivation by partitioning sorted tiles from the end."""
    want = [0] * len(active)
    if policy in ("pair", "both", "native"):
        for second in range(len(active) - 1, 0, -2):
            lo, hi, _ = active[second]
            a, b, _ = active[second - 1]
            need(b - a == 8 and b == lo, "unmatched suffix")
            want[second - 1] = hi - lo
            want[second] = 8 + hi - lo
    counts = Counter()
    for (lo, hi, tag), code in zip(active, want, strict=True):
        fold = policy in ("narrow", "both", "native") and hi - lo <= 4
        required = code if code or fold or policy == "native" else None
        need(tag == required, "missing peer or wrong dispatch")
        counts[
            "pair" if tag else "fold" if tag == 0 and hi - lo <= 4 else "single"
        ] += 1
    return counts


def audit(ranks, destinations, raw, policy):
    """Prove every output range has exactly one owner in each half of a row."""
    need(
        policy in POLICIES
        and type(ranks) is bytes
        and 16 <= len(ranks) <= 2048
        and len(ranks) % 8 == 0,
        "bad census",
    )
    cols = len(ranks)
    n = cols // 8
    need(
        type(raw) is bytes and len(raw) == (n + 256) * TILE.size,
        "wrong descriptor count",
    )
    need(
        type(destinations) is bytes
        and len(destinations) == 4 * cols + 32
        and destinations[-32:] == bytes(32),
        "wrong destinations",
    )
    ids = struct.unpack_from(f"<{cols}i", destinations)
    expected = sorted(range(cols), key=ranks.__getitem__)
    need(
        list(ids) == expected
        and all(len(set(ranks[i : i + 8])) == 8 for i in range(0, cols, 8)),
        "changed rank order or destination",
    )
    groups = [[] for _ in range(256)]
    ownership = bytearray(cols)
    inactive = 0
    boundary = 0
    for i, (e, lo, hi, word) in enumerate(TILE.iter_unpack(raw)):
        need(
            0 <= e < 256 and 0 <= lo <= hi <= cols and hi - lo <= 8, "unsafe descriptor"
        )
        tag = _read(word, e)
        if i < n:
            need(lo <= i * 8 < hi, "changed seam")
        else:
            need(e == i - n and hi == boundary + ranks.count(e), "changed tail")
            boundary = hi
        if lo == hi:
            need(
                tag == (0 if policy == "native" else None), "noncanonical inactive tag"
            )
            inactive += 1
            continue
        groups[e].append((lo, hi, tag))
        if not tag:
            start, end, mask = lo, hi, 3
        elif tag <= 8:
            need(hi - lo == 8, "short first half")
            start, end, mask = lo, hi + tag, 1
        else:
            need(hi - lo == tag - 8, "short second half")
            start, end, mask = lo - 8, hi, 2
        need(0 <= start < end <= cols, "peer out of range")
        for j in range(start, end):
            need(
                ranks[ids[j]] == e and not ownership[j] & mask,
                "foreign expert or duplicate owner",
            )
            ownership[j] |= mask
    need(boundary == cols and all(v == 3 for v in ownership), "hole in output")
    tally = Counter()
    next_column = 0
    for e, group in enumerate(groups):
        end = next_column + ranks.count(e)
        for lo, hi, _ in group:
            need(
                lo == next_column and hi == min(next_column + 8, end), "broken sequence"
            )
            next_column = hi
        need(next_column == end, "missing tile")
        tally.update(_verify_group(group, policy))
    need(
        next_column == cols
        and sum(tally.values()) + inactive == n + 256
        and tally["pair"] % 2 == 0,
        "changed work extent",
    )
    return {
        "n": n,
        "fold": tally["fold"],
        "single": tally["single"],
        "paired_owners": tally["pair"],
        "empty": inactive,
        "descriptors": stock.digest(raw),
        "output_words": cols * 512,
    }
