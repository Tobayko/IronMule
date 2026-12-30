"""Cross-check conditional bounds independently of all native timings."""

from itertools import product

import pytest

from lab.portable_gpu import dream_slab_cost as audit
from lab.portable_gpu.dream_worker_cost import Window, feasibility


def test_a_clock_read_may_fall_anywhere_in_the_outer_intervals():
    # Enumerate feasible thread traces, including preemption on either side.
    for left, length, right in product(range(3), range(1, 5), range(3)):
        span = left + length + right
        possible = {}
        for bits in product(range(2), repeat=span):
            possible.setdefault(sum(bits), set()).add(sum(bits[left : left + length]))
        for cpu, ticks in possible.items():
            w = Window(11, 11 + left, 11 + left + length, 11 + span, 7, 7 + cpu)
            assert w.bounds() == [min(ticks), max(ticks)]
            assert set(range(min(ticks), max(ticks) + 1)) == ticks


def test_equal_to_either_control_loses_even_after_perfect_load_balancing():
    for a, b, target in product(range(8), range(8), range(1, 9)):
        windows = tuple(Window(0, 0, 9, 9, 1, 1 + v) for v in (a, b))
        result = feasibility(windows, (target + 2, target))
        dist = range(a + b + 1)
        fixed = min(
            a + b - left - right
            for left in range(a + 1)
            for right in range(b + 1)
            if max(left, right) < target
        )
        repacked = min(
            a + b - left - right
            for left in dist
            for right in dist
            if left + right <= a + b and max(left, right) < target
        )
        assert result["assigned"]["necessary_charge_cut_ns"] == fixed
        assert result["balanced"]["necessary_charge_cut_ns"] == repacked
        assert (result["balanced"]["lower_ns"] >= target) == (repacked > 0)
        assert (result["assigned"]["lower_ns"] >= target) == (fixed > 0)


def test_one_missing_lane_or_inconsistent_clocks_cannot_claim_a_work_limit():
    valid = Window(0, 1, 5, 7, 1, 4)
    bad = Window(0, 1, 5, 7, 1, 9)
    result = feasibility((valid, bad), (5, 5))
    assert not result["feasible_clock"]
    assert result["balanced"] is result["assigned"] is None
    for args in (
        ((), (5, 5)),
        ((valid, None), (5, 5)),
        ((valid,), (True, 1)),
        ((valid,), (3,)),
        ((valid,), (0, 3)),
    ):
        with pytest.raises(ValueError):
            feasibility(*args)
    for args in (
        (1, 1, 1, 2, 1, 2),
        (0, 2, 3, 4, 3, 2),
        (1, 0, 3, 5, 1, 2),
        (0, 1, 3, 5, 0, True),
    ):
        with pytest.raises(ValueError):
            Window(*args).bounds()


def test_worker_and_elapsed_deltas_are_not_interchangeable():
    def obs(t, delta):
        return {
            "won": False,
            "usable": True,
            "failure_vs_both": t == delta,
            "drift_ns": t,
            "delta_ns": delta,
            "partition_ns": [-1, delta + 1, 0],
            "work_necessary_ns": 0,
            "fixed_assignment_blocks": True,
            "fixed_work_blocks": False,
        }

    result = audit.stats([obs(50, 50), obs(11, 12)])
    assert result["failed"] == result["blocked_at_fixed_assignment"] == 2
    assert result["blocked_at_fixed_cost"] == result["more_overlap_ns"] == 0
    assert result["exceeds_spread"] == result["lost_to_both"] == 1


def test_forward_evidence_cannot_be_substituted_by_a_second_calibration():
    with pytest.raises(ValueError, match="foreign historical"):
        audit.diagnose({k: b"fake" for k in audit.FILES})
