"""Safety properties for arithmetic deduplication before any native work."""

from itertools import product

import pytest

from ironmule.row_reuse import Packing, bounds, partition


def test_all_binary_patterns_and_request_boundaries():
    # A merged operator may process multiple logical requests. Never return
    # a sibling's row, even when the complete operands happen to match.
    for n in range(2, 9):
        for values in product(range(2), repeat=n):
            labels = [values.index(v) for v in values]
            for split in range(1, n):
                plan = partition((split, n - split), labels, labels)
                expected = tuple(
                    values.index(v, 0 if j < split else split)
                    for j, v in enumerate(values)
                )
                assert plan.source == expected
                assert tuple(plan.rows[k] for k in plan.scatter) == expected
                assert tuple(values[k] for k in plan.source) == values


def test_output_equality_is_not_an_authorization():
    plan = partition((3,), [0, 1, 2], [0, 0, 0])
    assert plan.rows == (0, 1, 2)
    with pytest.raises(ValueError):
        partition((3,), [0, 0, 2], [0, 1, 2])


def test_foreign_forward_unresolved_and_boolean_references_fail():
    for source in ((0, 1, 0, 3), (0, 1, 3, 3), (0, 1, 2, True), (0, 1, 2, -1)):
        with pytest.raises(ValueError):
            Packing((2, 2), source)
    for invalid in ([0, 0, 1], [1, 1, 2], [0, 1, False], [0, 1], (0, 1, 2)):
        with pytest.raises(ValueError):
            partition((3,), invalid, [0, 0, 0])
    for lengths in [(True,), (0,), (-1,), (4097,), (1,) * 17, [3]]:
        with pytest.raises(ValueError):
            partition(lengths, [0, 1, 2], [0, 1, 2])


def test_disjoint_envelopes_expose_tile_rounding_and_upper_limit():
    a = Packing((8,), (0, 1, 2, 1, 2, 2, 2, 1))
    b = Packing((8,), (0, 1, 2, 3, 4, 5, 6, 6))
    result = bounds(100, [(0, 43, a), (50, 84, b)], width=6)
    assert result == {
        "wall_ns": 100,
        "operators_ns": 77,
        "residual_ns": 23,
        "eligible_ns": 43,
        "tile_scenario_ns": 21,
        "rows": 16,
        "kept": 10,
        "tiles": 4,
        "remaining": 3,
        "measured_saving_ns": None,
        "adopt": False,
    }
    for faulty in [
        [],
        [(1, 12, a), (11, 18, b)],
        [(20, 10, a)],
        [(1, 1, b)],
        [(0, 101, a)],
        [(False, 50, b)],
        [(0, 1, object())],
    ]:
        with pytest.raises(ValueError):
            bounds(100, faulty, width=6)
    for invalid in [True, 0, 1025, 4.0]:
        with pytest.raises(ValueError):
            bounds(100, [(0, 50, a)], width=invalid)
