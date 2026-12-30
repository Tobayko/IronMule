"""Use tiny exact integer traces to check attribution independently of real timing."""

from itertools import combinations_with_replacement, product

import pytest

from ironmule.trial_attribution import CATEGORIES, Lane, comparison, partition


def test_disjoint_wall_phases_equal_a_tick_oracle_even_at_tied_edges():
    phases = [
        (a, b, c) for a, b, c in combinations_with_replacement(range(3, 9), 3) if b < c
    ]
    for x, y in product(phases, repeat=2):
        lanes = (Lane(1, *x, 0, 1), Lane(2, *y, 1, 2))
        end = max(x[2], y[2])
        result = partition(0, 10, lanes)
        tally = dict.fromkeys(CATEGORIES, 0)
        for t in range(1, end):
            setup = any(a <= t < b for a, b, _ in (x, y))
            workers = sum(b <= t < c for _, b, c in (x, y))
            event = ("gap", "one_body", "parallel_body")[workers]
            if setup:
                event = "mixed" if workers else "preparing"
            tally[event] += 1
        assert tally == result["wall"]
        assert sum(tally.values()) == result["measured_ns"] == end - 1
        assert sum(result["outer_ns"]) == 10 - (end - 1)
        assert result["preparation_lane_ns"] == sum(b - a for a, b, _ in (x, y))
        assert result["body_lane_ns"] == sum(c - b for _, b, c in (x, y))
        assert result["charged_ns"] == 2
        assert result["free_preparation_fixed_start_saving_ns"] == end - max(
            a + c - b for a, b, c in (x, y)
        )
        assert result == partition(0, 10, tuple(reversed(lanes)))


def test_charge_bounds_cover_every_possible_cpu_schedule_and_omit_inconsistent_clocks():
    # Earliest and latest CPU clock reads are bracketed by arrival and return.
    for pattern in product((0, 1), repeat=7):
        total = sum(pattern)
        if not total:
            continue
        lane = Lane(1, 2, 4, 7, 10, 10 + total)
        record = partition(0, 8, (lane,))
        a, b = record["body_charge_bounds_ns"]
        assert a <= sum(pattern[3:6]) <= b
    late = Lane(1, 2, 4, 7, 10, 18)
    assert partition(0, 8, (late,))["body_charge_bounds_ns"] is None


def test_never_select_a_new_control_to_explain_a_lost_window():
    def event(t, wall, cpu, prep):
        return (
            t,
            t + wall + 2,
            (Lane(t + 1, t + 1, t + 1 + prep, t + 1 + wall, 1, 1 + cpu),),
        )

    a = event(31, 11, 1, 0)
    b = event(0, 10, 7, 2)
    aa = event(46, 8, 8, 0)
    x = comparison(a, b, aa)
    assert x["control"] == 2 and x["measured_delta_ns"] == 2
    assert sum(x["wall_delta_ns"].values()) == 2
    assert x["charged_delta_ns"] == -1
    assert x["setup_alone_insufficient_fixed_starts"] and not x["causal"]
    assert not comparison(a, event(0, 10, 7, 3), aa)[
        "setup_alone_insufficient_fixed_starts"
    ]
    with pytest.raises(ValueError):
        comparison(a, b, a)
    with pytest.raises(ValueError):
        partition(0, 40, (Lane(1, 2, 3, 33, 1, 8), Lane(3, 4, 5, 39, 1, 23)))
    with pytest.raises(ValueError):
        Lane(True, 2, 3, 4, 0, 2)
