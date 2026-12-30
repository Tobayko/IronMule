"""Detect wrong Y ownership even for bijective, bank-safe operand changes."""

from itertools import combinations, permutations, product

import pytest

from ironmule.expert_column_order import ColumnOrder, solve
from lab.portable_gpu.dream_tensor610_relation import prove


def test_synthesized_mapping_rejects_all_physical_swaps():
    a, b = solve()
    assert a.table() == (0, 4, 1, 5, 2, 6, 3, 7)
    assert b.table() == (4, 0, 5, 1, 6, 2, 7, 3)
    for order in a, b:
        assert prove(order)["slots"] == 1280
        for i, j in combinations(range(32), 2):
            with pytest.raises(ValueError):
                prove(order, edit=(i, j))


def test_single_parity_solvers_cover_all_demands_with_unmodified_rows():
    count = 0
    for p, x, q in product(permutations(range(3)), range(8), range(2)):
        order = ColumnOrder(p, x, q)
        if order not in solve():
            with pytest.raises(ValueError):
                prove(order)
            continue
        masks, flip = order.network()
        for lane in range(32):
            idx = sum((lane & m) << k if k >= 0 else (lane & m) >> -k for k, m in masks)
            assert order.packet(lane) == (idx ^ flip)
        count += 1
    assert count == 2
