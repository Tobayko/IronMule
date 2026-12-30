"""An affine address must preserve masked lanes too, including a 32-bit carry."""

from dataclasses import replace

import pytest

from ironmule import expert_address as search


def test_independent_byte_addresses_on_new_widths():
    expr, stats = search.synthesize()
    assert stats["examined"] == 15625 and len(stats["legal"]) == 2
    assert search.prove(expr) == {"valid": 14400, "masked": 4032}
    for size in (1, 7, 9, 29, 71, 72, 73, 137, 251):
        for other in (0, 1, size // 2, size):
            for col in range(size):
                root = (7 << 32) - 16 * col - 16
                anchor = root + col * 16
                assert anchor < (7 << 32)
                actual = root + 16 * expr.index(col, size, col < other)
                assert actual == (root + 16 * (size + col) if col < other else root)
                if col < other:
                    assert actual >= 7 << 32


def test_masked_source_must_still_point_to_the_row_origin():
    result, _ = search.synthesize()
    # Leaving a masked address parked on the first column of this lane would
    # preserve the zero fill but violate the worker's pointer contract.
    mutant = replace(result, missing=search.Offset(0, 0))
    assert mutant.index(71, 72, True) == result.index(71, 72, True)
    assert mutant.index(71, 72, False) != 0 == result.index(71, 72, False)
    with pytest.raises(ValueError):
        search.prove(mutant)


def test_illegal_anchor_cannot_hide_behind_an_exact_final_sum():
    bad = search.Address(
        search.Offset(1, 1), search.Offset(0, 0), search.Offset(-1, -1)
    )
    assert bad.index(71, 72, False) == 0
    with pytest.raises(ValueError):
        search.prove(bad)
    with pytest.raises(ValueError):
        search.Offset(True, 0)
    with pytest.raises(ValueError):
        search.plan({"labels": {}, "device": False})
