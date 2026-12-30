"""Guard both 64-bit planes and the domain for narrow block arithmetic."""

import pytest

from ironmule import expert_tile_index as tiles


@pytest.mark.parametrize(
    "layout",
    [
        tiles.Layout(),
        tiles.Layout(16, 256, 1, 16, 2, 192),
        tiles.Layout(512, 256, 16, 64, 16, 80),
        tiles.Layout(128, 128, 4, 8, 8, 32),
    ],
)
def test_bit_runs_transfer_to_unseen_layouts_and_preserve_pointer_carry(layout):
    program = tiles.discover(layout)
    proof = tiles.proof(layout, program)
    assert proof["identities"] == 2 * layout.end
    starts = ((1 << 32) - 16, (7 << 32) - 112)
    for expert, row in [
        (0, 0),
        (1, layout.tile),
        (layout.experts - 1, layout.rows - layout.tile),
    ]:
        tile = (expert * layout.rows + row) * layout.depth
        for r in range(layout.tile * 2):
            plane, code = program.row(r)
            stripe = layout.stripe
            base = starts[r // stripe % 2]
            physical = r // (2 * stripe) * stripe + r % stripe
            for k in range(layout.depth):
                reference = base + (tile + physical * layout.depth + k) * layout.width
                assert (
                    reference
                    == starts[plane] + (tile | code | k) * layout.width
                    == starts[plane] + (tile + code + k) * layout.width
                )
    if layout == tiles.Layout():
        assert program.record() == [8, [[7, 3], [48, 2]]]
        assert proof["max_byte"] == 150994943


def test_mask_alias_non_disjoint_layout_or_overflow_is_not_an_index_proof():
    for overrides in [
        {"tile": 48},
        {"experts": 4096},
        {"depth": True},
        {"width": 144.0},
        {"stripe": 64},
    ]:
        with pytest.raises(ValueError):
            tiles.Layout(**overrides)
    for runs in [((8, 2),), ((2, 2), (4, 1)), ((1, -1),), ((7, 3), (3, 2))]:
        with pytest.raises(ValueError):
            tiles.Index(8, runs)
    for bad in [
        tiles.Index(8, ((7, 3),)),
        tiles.Index(8, ((7, 4), (48, 3))),
        tiles.Index(4, ((3, 3), (56, 2))),
    ]:
        with pytest.raises(ValueError):
            tiles.proof(tiles.Layout(), bad)
