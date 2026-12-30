"""An address below 4 GiB can point at an odd block above 4 GiB."""

import pytest

from ironmule import expert_displacement as select


def test_each_offset_handles_all_k_steps_and_an_unaligned_high_word():
    count, legal = select.solve()
    assert count == 1331 and [r.record() for r in legal] == [[0, 16, 160], [16, 0, 144]]
    for expr in legal:
        proof = select.witness(expr)
        assert proof["vectors"] == 20480 and proof["carry"] > 0
        for index in range(8):
            for lane in range(8):
                x, y = expr.packet(index, lane)
                for anchor in ((1 << 32) - 352, (37 << 32) - 96, (1 << 63) - 1024):
                    assert anchor + x + y == anchor + 144 * index + 16 * (lane + 1)
                    assert 0 <= (x % 288) <= 128


def test_outside_anchor_and_foreign_width_cannot_enter_the_fixed_recipe():
    for args in [(32, 0, 128), (16, 0, 160), (0, 16, 144)]:
        item = select.Displacement(*args)
        assert not item.legal(144, 16)
        with pytest.raises(ValueError):
            item.packet(0, 0)
    _, alternate = select.solve(192, 32)
    assert len(alternate) == 3
    with pytest.raises(ValueError):
        select.witness(alternate[0])
    for args in [(False, 16, 160), (0, -16, 160), (0, 16, 161), (0, 16, 2048)]:
        with pytest.raises(ValueError):
            select.Displacement(*args)
    with pytest.raises(ValueError):
        select.solve(4096, 16)
