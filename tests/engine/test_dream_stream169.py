"""Contracts for work equality, clock uncertainty, scope and blind forecasts."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_stream169 as test
from lab.portable_gpu import dream_stream170 as gate
from lab.portable_gpu import dream_stream171 as study
from lab.portable_gpu import dream_stream171_scope as scope


def test_identical_work_across_distinct_physical_sequences():
    seed, n, d = test.CASES["check"][0]
    values = [gate.identity(seed, n, d, m) for m in "ABHD"]
    assert len({x[0] for x in values}) == 4 and len({x[1] for x in values}) == 1
    assert values[0] == (9528005944856691388, 13673473597711046338)
    assert sha(Path(test.__file__).with_suffix(".cpp").read_bytes()) == test.SOURCE


def test_permuted_outputs_are_checked_in_each_jobs_logical_order():
    case = test.CASES["check"][1]
    assert gate.identity(*case, "A")[1] == 16012888394799106602
    assert gate.identity(*case, "B")[1] == 8932268248565459498
    for arm in "HD":
        with pytest.raises(ValueError, match="unregistered"):
            gate.identity(*case, arm)


def test_disjoint_seeds_complete_orders_prime_and_measured():
    seeds = []
    for name in ("fit", "blind"):
        for i, (seed, _, d, s) in enumerate(test.plan(name)):
            seeds.append(seed)
            assert s[::2] == s[1::2]
            blocks = list(test.triples(i, d))
            assert [(k, j) for k, j, _ in sorted(blocks)] == list(
                product("X" if d else "BDH", (0, 1))
            )
            for k, j, a in blocks:
                b = "B" if k == "X" else k
                assert a == ("A" + b + "A" if j == 0 else b + "AA")
    assert len(seeds) == len(set(seeds)) == 12
    assert set(seeds).isdisjoint(x[0] for x in test.CASES["check"])


def test_charge_envelope_separates_start_offset_and_pause():
    a = ([10, 1, 10], [19, 9, 19])
    b = ([15, 1, 15], [22, 7, 22])
    timing = gate.window(9, 24, [a, b])
    assert timing["wall"] == 12 and timing["aligned"] == [8, 8]
    assert timing["observed"] == [11, 11] and timing["unexplained"] == [1, 1]
    assert timing["before"] + timing["wall"] + timing["after"] == 15
    with pytest.raises(ValueError, match="escaped"):
        gate.window(9, 21, [a, b])


def test_inconsistent_cpu_reading_never_creates_a_faster_result():
    lane = ([10, 10, 12], [20, 23, 21])
    sample = gate.window(9, 22, [lane, lane])
    assert sample["wall"] == 8 and sample["aligned"] is None

    def example(t, c):
        return {"trial": 0, "wall": t, "aligned": c, "observed": c, "unexplained": c}

    a = example(22, [21, 22])
    row = study.assess([a, example(8, None), a])
    assert row["ratio"] is None and row["strict_direction"] == 0 and row["faster_both"]
    assert study.predict([None] * 8) is None


def test_charge_ratio_and_forecast_errors_enclose_every_realization():
    inputs = [[2, 6], [1, 3], [3, 4]]
    calc = study.ratio(inputs)
    values = [
        F(2 * b, a + c) for a, b, c in product(*(range(x, y + 1) for x, y in inputs))
    ]
    assert calc == [min(values), max(values)]
    pred = [F(1, 2), F(2, 3)]
    lower, upper = study.loss(pred, calc)
    assert lower == 0 and all(
        lower <= abs(v - p) <= upper for p in pred for v in values
    )
    assert study.deviation([4, 5], [5, 10]) == [0, F(6, 7)]
    assert study.deviation([4, 5], [8, 10]) == [F(6, 13), F(6, 7)]
    with pytest.raises(ValueError, match="denominator"):
        study.ratio([[0, 1], *inputs[1:]])


def test_forecast_does_not_choose_best_order_or_omit_a_missing_trial():
    tests = [[F(1, 4), F(1, 2)]] * 4 + [[F(3, 4), F(1)]] * 4
    assert study.predict(tests) == [F(1, 2), F(3, 4)]
    with pytest.raises(ValueError):
        study.predict(tests[:-1])
    groups = [
        {"seed": i, "orders": [{"ratio": ["3/4", "3/4"]}, {"ratio": ["1", "1"]}]}
        for i in range(4)
    ]
    scores = study.score(groups, [F(3, 4)] * 2)
    assert not scores["lower_error"] and not scores["higher_error"]
    assert scores["null_error_sum"] == scores["prediction_error_sum"] == ["1", "1"]
    groups[0]["orders"][0]["ratio"] = None
    assert study.score(groups, [F(3, 4)] * 2)["prediction_error_sum"] is None


def test_expert_contiguity_bound_counts_empty_and_singleton_buckets():
    d = scope.locality([[0, 6], [1, 3], [4, 2], [9, 1]])
    assert d == {
        "occupied": 6,
        "visits": 20,
        "adjacent": 14,
        "potential_extra_adjacent": 0,
        "in_four_visit_runs": 8,
        "peak": 9,
    }
    with pytest.raises(ValueError):
        scope.locality([[0, 2]])
    with pytest.raises(ValueError):
        scope.inspect(b"not the measured operator")
