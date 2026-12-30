"""A hindsight oracle can diagnose but must never choose an unpaid cell."""

from itertools import permutations

import pytest

from lab.portable_gpu.dream_performance_regret import split


def test_all_paid_orders_and_picks_partition_search_and_ranking_including_ties():
    costs = [4.0, 0.0, 1.0, 1.0, 0.0, 8.0]
    for n in range(4):
        for tail in permutations(range(1, 6), n):
            order = [0, *tail]
            for i in order:
                row = split(costs, order, i)
                missing = min(costs[k] for k in order)
                assert row["search"] == missing
                assert row["ranking"] == costs[i] - missing
                assert row["ranking"] + row["search"] == row["total"] == costs[i]
                assert row["can_win"] == (1 in order or 4 in order)
                assert row["won"] == (i in (1, 4))
    for ids, pick in [
        ([1], 1),
        ([0, 2, 2], 2),
        ([0], 1),
        ([0, 1], True),
        ([0, 6], 0),
        ([0, 1, 2, 3, 4], 1),
    ]:
        with pytest.raises(ValueError):
            split(costs, ids, pick)
    for t in (True, -1, None, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            split([*costs[:5], t], [0, 2], 2)
