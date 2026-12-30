"""Protect duration inference under uncertain CPU clock placement."""

from itertools import product

import pytest

from lab.portable_gpu import dream_charge117 as charge


def test_brackets_match_exhaustive_monotone_trajectories():
    # Tightening the endpoints with an interior sample can rule out zero.
    for a, b, c in product(range(3), repeat=3):
        data = [(10, 4, 10 + a), (13, 6, 13 + b), (16, 7, 16 + c)]
        values = [
            [t - cpu for t in range(left, right + 1)] for left, cpu, right in data
        ]
        possible = [z - x for x, y, z in product(*values) if x <= y <= z]
        assert charge.bound(data) == [min(possible), max(possible)]
    assert charge.bound([(1, 1, 2), (4, 5, 6)]) == [0, 1]


def test_cross_sample_and_nonlocal_clock_inconsistency_fail_closed():
    # Each adjacent pair admits some placement, but no joint placement.
    bad = [(10, 1, 10), (11, 4, 13), (15, 7, 15)]
    assert charge.bound(bad[:2]) and charge.bound(bad[1:])
    for malformed in (
        bad,
        [(1, 4, 2), (2, 3, 7)],
        [(1, 1, 3), (2, 2, 6)],
        [(True, 1, 2), (3, 2, 4)],
    ):
        with pytest.raises(ValueError):
            charge.bound(malformed)


def test_overlapped_worker_and_barrier_states_are_mutually_exclusive():
    a = [(2, 1, 2, 8, 7, 8, 10, 9, 10)]
    b = [(2, 1, 2, 5, 4, 5, 10, 9, 10)]
    state = charge.joint([a, b], 1, 12)
    assert state == {
        "outside": 3,
        "two_nodes": 3,
        "node_boundary": 3,
        "two_boundaries": 2,
        "bracket": 0,
        "transition": 0,
    }
    assert charge.joint([[], []], 1, 12)["outside"] == 11
    assert charge.worker(a, 11)["charge_ns"] == 8
    assert charge.worker(b, 11)["cpu_ns"]["boundary"] == 5
