"""Refuse every different table and cross-check lane masks word by word."""

import pytest

from lab.portable_gpu import dream_tensor620_logic as logic


def test_truth_table_is_unique_even_for_complementary_inactive_lanes():
    for value in range(256):
        if value != 0x2E:
            with pytest.raises(ValueError):
                logic.proof(value)
    p = logic.proof(0x2E)
    assert p["bits"] == [0, 1, 1, 1, 0, 1, 0, 0]
    assert p["lanes"] == [t // 8 + (0 if t % 2 else 4) for t in range(32)]


def test_all_32_bits_have_the_same_lop3_order():
    for i in range(32):
        for b in range(8):
            a, c, d = [(b >> j & 1) << i for j in (2, 1, 0)]
            assert logic.ternary(46, a, c, d) == (((46 >> b) & 1) << i)
    # From the PTX convention for x,y,z packed at bit index 4*x+2*y+z.
    for lut in range(256):
        assert (
            logic.ternary(lut, 0xF0F0F0F0, 0xCCCCCCCC, 0xAAAAAAAA) == lut * 0x01010101
        )
