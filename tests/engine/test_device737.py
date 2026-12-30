"""An expert assigned to a pair owns only half of each output stripe."""

import struct

import pytest

from ironmule import expert_tiles
from lab.portable_gpu import dream_device737 as v


def _panel(n):
    # Every active expert owns n destinations, with the largest ID at a seam.
    ranks = bytes((0, 1, 2, 3, 7, 128, 203, 255)) * n
    table, dst = v.vectors.scatter(ranks)
    return ranks, table, struct.pack(f"<{len(dst)}i", *dst) + bytes(32)


def test_device737_suffix_matches_backward_pairs_at_every_group_length():
    for length in range(257):
        start = 23
        tags = [
            v.decision(start, start + length, low)
            for low in range(start, start + length, 8)
        ]
        widths = [min(8, length - i) for i in range(0, length, 8)]
        expected = []
        while len(widths) >= 2:
            last = widths.pop()
            assert widths.pop() == 8
            expected[:0] = [last, 8 + last]
        assert tags == [0] * len(widths) + expected
    for n in (2, 4, 5, 8, 9, 12, 16, 17, 25, 33, 255, 256):
        ranks, table, dst = _panel(n)
        assert tuple(tuple(row[:3]) for row in table) == expert_tiles.descriptors(
            expert_tiles.from_ranks(ranks)
        )
        for label in v.POLICIES:
            raw = v.prepare(ranks, label)
            x = v.audit(ranks, dst, raw, label)
            assert x["output_words"] == 8 * n * 512
            assert x["empty"] + x["single"] + x["fold"] + x["paired_owners"] == n + 256
            assert x["paired_owners"] == (
                16 * ((n + 7) // 16) if label in ("pair", "both", "native") else 0
            )
            if label == "legacy":
                assert not x["fold"] and raw == b"".join(
                    v.TILE.pack(*row) for row in table
                )


def test_device737_bad_peer_recomputed_check_bits_and_destinations():
    ranks, _, dst = _panel(26)
    good = v.prepare(ranks, "native")
    cells = list(v.TILE.iter_unpack(good))
    first = next(i for i, row in enumerate(cells) if (row[3] & 8191) >> 8 == 2)
    e, lo, hi, tag = cells[first]
    for replacement in [
        (e, lo, hi, 0),
        (e, lo, hi, tag ^ 1),
        (e, lo, hi, v._tag(e, 3)),
        (e, lo, hi, v._tag(e ^ 1, 2)),
        (e ^ 1, lo, hi, v._tag(e ^ 1, 2)),
        (e, lo + 1, hi, tag),
        (e, lo, hi - 1, tag),
        (e, lo, hi + 1, tag),
    ]:
        broken = bytearray(good)
        v.TILE.pack_into(broken, first * v.TILE.size, *replacement)
        with pytest.raises(ValueError):
            v.audit(ranks, dst, bytes(broken), "native")
    with pytest.raises(ValueError):
        v.audit(ranks, dst[:4] + dst[:4] + dst[8:], good, "native")
    with pytest.raises(ValueError):
        v.audit(ranks, dst[:-4] + struct.pack("<i", len(ranks)), good, "native")
    with pytest.raises(ValueError):
        v.audit(ranks, dst, good, "both")


def test_device737_addresses_match_the_correct_interface():
    ptr = tuple(i << 30 for i in range(1, 7))
    assert len(v.arguments("routed", 110, ptr)) == 29
    assert len(v.arguments("columns", 110, ptr)) == 9
    for addr in [
        ptr[:5] + (ptr[4] + 16,),
        ptr[:5] + ((1 << 64) - 16,),
        ptr[:5] + (ptr[-1] + 1,),
    ]:
        with pytest.raises(ValueError):
            v.arguments("columns", 110, addr)
    for entry in v.SYMBOLS:
        with pytest.raises(ValueError, match="changed cubin"):
            v.signature(entry, b"unverified image")
