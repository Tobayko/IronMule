"""Verify the pruning cost against exhaustive legal warp subsets, including partial warps."""

from itertools import product

import pytest

from ironmule.expert_issue_floor import IssueFloor, Region


def test_floor_does_not_prune_the_cheapest_execution():
    for spine in (0, 1, 7):
        for x, y in product(
            (Region(1, 1), Region(7, 3), Region(11, 2), Region(8, 7)), repeat=2
        ):
            bound = IssueFloor(spine, (x, y))
            schedule = {}
            for n, m in product(range(9), repeat=2):
                dots = n * x.dots + m * y.dots
                work = max(n, m) * spine + n * x.instructions + m * y.instructions
                schedule[dots] = min(schedule.get(dots, work), work)
            for active in (1, 31, 32, 33, 125, 155, 255, 256):
                oracle = min(w for k, w in schedule.items() if k * 32 >= active)
                f = bound.estimate(active)
                assert f["minimum"] <= oracle
                assert f["minimum"] >= f["warp_dots"] == (active + 31) // 32
    assert IssueFloor(1, (Region(3, 3),)).estimate(97)["minimum"] == 6


def test_ambiguous_capacity_is_rejected():
    for a, b in [(0, 1), (3, 0), (False, 1), (2, 0.5), (4097, 2)]:
        with pytest.raises(ValueError):
            Region(a, b)
    for t in ([], (), (Region(4096, 1),), (0,)):
        with pytest.raises(ValueError):
            IssueFloor(1, t)
    for val in (0, True, 0.1, -1, 1 << 52):
        with pytest.raises(ValueError):
            IssueFloor(0, (Region(8, 8),)).estimate(val)
