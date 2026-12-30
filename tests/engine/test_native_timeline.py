"""Synthetic timestamps isolate explicit barrier overlap and counter corruption."""

import pytest

from ironmule.native_timeline import Mark, Pair, Sync, analyze


def _pair(name, a, b, c, d):
    return Pair(name, (Mark(a, b, 100 + a, 100 + b), Mark(c, d, 200 + c, 200 + d)))


def _events():
    return (_pair("q4", 10, 40, 12, 50), _pair("q8", 60, 69, 62, 68)), (
        Sync(0, False, _pair("inner", 20, 28, 25, 29)),
        Sync(0, True, _pair("graph", 41, 57, 53, 58)),
    )


def test_one_worker_waits_while_the_other_computes():
    nodes, events = _events()
    o = analyze(0, 80, nodes, events, covered=((14, 35, 0, "old"),))
    assert o["elapsed"] == 80
    assert o["wall_ns"] == {
        "dual_work": 25,
        "solo_work": 6,
        "work_and_barrier": 15,
        "dual_barrier": 7,
        "solo_barrier": 4,
        "uncovered": 23,
    }
    assert o["cpu_ns"] == {
        "nodes_outside_barriers": 71,
        "barriers_inside_nodes": 12,
        "barriers_between_nodes": 21,
    }
    assert o["both_or_one_barrier_ns"] == 26 and o["barrier_lane_ns"] == 33
    assert o["barrier_without_observed_work_ns"] == 11
    assert o["families_ns"] == {"other": 59, "old": 21}
    assert o["detail_ns"]["old"] == {"barriers": 3, "q4": 18}
    assert o["barrier_removable_ns"] is None


def test_reject_crossed_threads_missing_fence_and_double_charge():
    nodes, events = _events()
    for changed in (
        events[:1],
        events[::-1],
        events + events[-1:],
        (Sync(0, False, _pair("inner", 20, 54, 30, 31)), events[1]),
    ):
        with pytest.raises(ValueError):
            analyze(0, 80, nodes, changed)
    with pytest.raises(ValueError):
        Sync(0, True, _pair("split", 41, 46, 53, 58))
    with pytest.raises(ValueError):
        analyze(0, 80, nodes, events, covered=((10, 20, 0, "x"), (19, 40, 0, "y")))
    with pytest.raises(ValueError):
        analyze(0, 80, nodes, events, covered=((19, 40, 1, "x"),))
    swapped = Pair("q8", (Mark(60, 69, 130, 137), nodes[1].lanes[1]))
    with pytest.raises(ValueError):
        analyze(0, 80, (nodes[0], swapped), events)
