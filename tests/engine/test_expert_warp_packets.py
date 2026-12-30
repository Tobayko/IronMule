"""Prevent duplicate packet programs and any unpaid shared or global work."""

from dataclasses import replace
from itertools import product

import pytest

from ironmule import expert_warp_packets as warp
from lab.portable_gpu import dream_sparse599_integer as lower
from lab.portable_gpu import dream_sparse599_proof as proof


def test_disjoint_head_layout_and_packet_addresses():
    doc = warp.manifest()
    assert doc["definitions"] == 320 and doc["distinct"] == 264
    assert (
        doc["conflicts"][0] == [0, 70]
        and sum(row[1] for row in doc["conflicts"]) == 264
    )
    classic, split = warp.layouts()
    for r in range(128):
        assert (classic.slot(r, 0), split.slot(r, 0)) == (9 * r + 8, 1024 + r)
        for k in range(8):
            assert classic.slot(r, k + 1) == 9 * r + k
            assert split.slot(r, k + 1) == 8 * r + (k ^ (r % 8))
    assert doc["used_bytes"] == 18448 <= doc["shared_bytes"] == 18720
    for v in ((-1, 2), (0, 9), (128, 0), (True, 1)):
        with pytest.raises(ValueError):
            classic.slot(*v)
    with pytest.raises(ValueError):
        replace(classic, shift=True)


def test_separate_proof_checker_covers_warp_and_output_and_counts_all_bytes():
    proofs = proof.prove()
    assert {tuple(p.wire()) for p in warp.programs()} == set(
        product((0, 1), (0, 1), (1, 2))
    )
    for p in warp.programs():
        result = proofs[p.key]
        assert result["integer"]["bounds"] == [-61440, 60960]
        for width in (1, 2):
            law = result["widths"][str(width)]
            global_read = 1179648 + 24576 + 32 * width + 18432 * width * (4 // p.planes)
            assert law["waves"] == 144 * (width + 1)
            assert law["work"]["global_input"] == global_read < 1335296 + 18464 * width
            assert law["work"]["global_output"] == 2048 * width
            assert law["work"]["shared_write"] == 1179648 + 32 * width
            assert law["work"]["shared_read"] == (1179648 + 2048) * width
        with pytest.raises(ValueError):
            proof.packets(p, 3)
        with pytest.raises(ValueError):
            replace(p, planes=True)


def test_total_is_a_permutation_of_all_32_products_and_same_rounded_order():
    for p in warp.programs():
        src = lower.core(p)
        for before, after in [
            ("c.x,", "c.y,"),
            ("b.x >>", "a.x >>"),
            ("4u*(g%2)", "4u*(g/2)"),
            ("0x0f0f0f0fu", "0x0f0f0fffu"),
            ("meta.x", "meta.y"),
            ("dm.y,meta.y", "dm.y,meta.x"),
            ("total),sum", "total),0.0f"),
        ]:
            mutation = src.replace(before, after, 1)
            assert mutation != src
            with pytest.raises(ValueError):
                proof.integer(p, mutation)
