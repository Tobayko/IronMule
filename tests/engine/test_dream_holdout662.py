"""Protect the host critical path and the fixed-capacity ownership comparison."""

from fractions import Fraction

import pytest

from lab.portable_gpu import dream_holdout662_clocks as clocks
from lab.portable_gpu import dream_holdout662_learning as trial


def test_double_buffered_work_is_not_added_to_host_wall():
    def stamp(t):
        return [t, t, 2 * t, t + 2, t + 3]

    rows = []
    for i in range(20):
        marks = [stamp(1000 + i * 500 + j * 40) for j in range(7)]
        rows.append({"marks": marks, "calls": [marks[3][4], marks[4][0]]})
    job = {
        "doc": {"role": "AA", "records": rows, "tokenization": [stamp(10), stamp(300)]},
        "begin": {"start": 1},
        "end": {"stamp": 12003, "monitor": {"elapsed_ns": 12000}},
    }
    report = clocks.report(job)
    assert sum(report["monitor_breakdown_ns"].values()) == 12000
    assert report["calls_continuous_ns"] == 9743
    assert report["sampled_process_ns"] == 2 * (10500 + 240 - 10)
    calls = report["disjoint_calls"]
    assert calls["active_wall_ns"] == 20 * 3 * 37
    assert calls["ideal_elision"]["joint"]["max_speed_ratio"] == [3, 1]
    assert calls["ideal_elision"]["fill"]["max_speed_ratio"] == [3, 2]
    assert report["cohorts"]["delayed"]["active_wall_ns"] * 2 == calls["active_wall_ns"]
    job["doc"]["role"] = "B"
    observed = clocks.report(job)
    assert all(r["ideal_elision"] is None for r in observed["cohorts"].values())
    assert observed["disjoint_calls"]["ideal_elision"] is None
    job["doc"]["records"][19]["calls"][1] -= 1
    with pytest.raises(ValueError):
        clocks.report(job)


def test_owner_price_before_and_after_a_full_suffix_pair():
    groups = []
    matrix = []
    expected = 0
    for i, row in enumerate(trial.scope.WIDTHS):
        for n in row:
            values, base = trial._benefits([[n] * 8 + [0] * 248 for _ in range(3)])
            pairs = (n + 7) // 16
            singles = (n + 7) // 8 - 2 * pairs
            expected += 24 * (pairs * 12288 + singles * 8192)
            assert base == 24 * (pairs * 53248 + singles * 45056)
            groups.append(i)
            matrix.append(values)
    review, top = trial._cross(matrix, groups, {"recent": list(range(64))})
    assert len(top) == 64 and set(top) >= {0, 256, 512}
    best = review["hindsight_bound"]["metrics"]
    recent = review["recent"]["metrics"]
    assert best["warm_regions"] == [expected, 1]
    assert recent["warm_regions"] == [expected // 3, 1]
    assert best["cold_net_regions"] == [expected - 4718592, 1]
    assert Fraction(*review["uniform_mean"]["metrics"]["warm_regions"]) == Fraction(
        expected, 12
    )
    assert all(
        sum(x[0] for x in r["calls"]) == r["metrics"]["warm_regions"][0]
        for k, r in review.items()
        if k != "uniform_mean"
    )
