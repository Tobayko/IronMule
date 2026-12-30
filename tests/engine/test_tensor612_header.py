"""Reject nonlinear address rewrites and verify all even/odd displacements."""

import pytest

from ironmule import expert_header_tile as tile
from lab.portable_gpu import dream_tensor612_header as header


def test_synthesized_mapping_rejects_a_single_wrong_thread():
    source = tuple(tile.nominal(i) for i in range(256))
    assert tile.synthesize(source) == tile.HeaderTile(1, ((252, 1),))
    for k in range(256):
        a, b = source[k]
        for q in ((a ^ 1, b), (a, b ^ 8)):
            with pytest.raises(ValueError):
                tile.synthesize(source[:k] + (q,) + source[k + 1 :])
    assert header.proof()["addresses"] == 4194304


def test_adjacent_address_never_applies_twice():
    assert tile.coefficient_masks() == (3, 6, 9, 12)
    for a in header.arms():
        for odd in (0, 1):
            code = header._address(a, odd)
            displaced = odd and a.adjacent
            assert code.count("[%4+144]") == int(displaced)
            assert code.count("index459") == int(displaced)
            assert code.count("kb0") == 1 - int(displaced)
            assert code.count("ld.global.v4.u32") == 1
