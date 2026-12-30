"""Prevent deleting a diverging issue or a live tail from a forecast."""

import pytest

from lab.portable_gpu import dream_tensor636_trace as pricing


def test_reject_a_single_lost_lane_or_issue_in_every_removed_setup_position():
    n = pricing.prior.ir.VIEW["single"]
    for width in range(9):
        cell = pricing.FULL if width else pricing.EMPTY
        raw = [cell] * n
        assert pricing.shrink("single", width, raw) == [cell] * (n - 18)
        for i in range(185, 203):
            for j in range(4):
                bad = raw.copy()
                bad[i] = tuple(x ^ int(j == t) for t, x in enumerate(cell))
                with pytest.raises(ValueError):
                    pricing.shrink("single", width, bad)


def test_alignment_must_be_unvisited_and_signature_cannot_cover_wrong_operands():
    raw = [pricing.FULL] * 797 + [pricing.EMPTY] * 6
    assert pricing.shrink("fold", 1, raw) == [pricing.FULL] * 797
    for i in range(797, 803):
        bad = raw.copy()
        bad[i] = (1, 0, 0, 1)
        with pytest.raises(ValueError):
            pricing.shrink("fold", 2, bad)
    for key in (
        ("legacy", 9, 0),
        ("pair", 2, 0),
        ("single", 1, 1),
        ("pair", 16, 2),
        ("legacy", 0, True),
    ):
        with pytest.raises(ValueError):
            pricing.signature(key, (bytes(176), b""))
    with pytest.raises(ValueError):
        pricing.shrink("pair", 10, [pricing.FULL] * 1033)
