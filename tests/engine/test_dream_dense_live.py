"""A fast matrix must not be enough to pass an in-engine comparison."""

from copy import deepcopy

import pytest

from lab.portable_gpu import dream_dense_live as worker
from lab.portable_gpu import dream_dense_live_study as assessment

verify = assessment.live


def sample(mark, delay, dense, calls=4):
    # Synthetic accounting only. Never feed these data to the learner.
    return {
        "n": 2,
        "ns": {
            "wall": mark + 70,
            "first": mark,
            "finish": mark + 60,
            "prefill": mark - 10,
            "first0": delay,
            "first1": mark,
            "finish0": mark + 59,
            "finish1": mark + 60,
        },
        "cpu": mark,
        "outer": 10,
        "checks": 30,
        "decode": 40,
        "clocks": {"dense": dense, "thread": dense},
        "projections": calls,
    }


def test_both_control_orders_and_crossover_independent_of_runner():
    assert verify.CASES == worker.CASES and verify.PARTS == worker.PARTS
    assert [i for group in verify.PARTS for i in group] == list(range(16))
    for cycle in range(3):
        for i in range(16):
            schedule = verify.schedule("timed", i, cycle)
            assert worker.sequence("timed", i, cycle) == schedule
            assert schedule.count(worker.ARM) == 4
            assert {schedule[0], schedule[6]} == {0, -2}
            for offset in (0, 6):
                a = schedule[offset]
                assert schedule[offset : offset + 6] == [a, 3, a, 3, a, a]


def test_clocks_subtract_a_single_control_and_refuse_missing_execution():
    data = [sample(100, 50, 45), sample(93, 49, 31), sample(120, 51, 39)]
    case = assessment.comparison(0, 0, "shadow", 0, data, 0.07)
    assert case["saving"]["dense"] == pytest.approx(1 - 31 / 39)
    assert case["delta_ns"]["dense"] == 14 and case["delta_ns"]["wall"] == 7
    assert case["delta_ns"]["other"] == -7 and not case["violations"]
    assert case["vs_controls"][0]["wall"] == pytest.approx(7 / 170)
    assert case["vs_controls"][1]["wall"] == pytest.approx(27 / 190)
    data[1]["projections"] = 0
    with pytest.raises(ValueError):
        assessment.comparison(0, 0, "shadow", 0, data, 0.07)


def test_one_slower_or_tied_early_request_blocks_faster_p95_and_median():
    for delay in (50, 51):
        data = [sample(100, 50, 0, 0), sample(93, delay, 30), sample(120, 55, 0, 0)]
        case = assessment.comparison(0, 0, "off", 0, data, 0.07)
        assert all(case["saving"][field] > 0 for field in assessment.paired.METRICS)
        assert case["violations"] == ["first0"]
        assert case["saving"]["min_slot"] <= 0
        assert "dense" not in case["elapsed"]
        assert "delta_ns" not in case


def test_prevent_an_offline_capture_from_entering_timing():
    bad = deepcopy([sample(100, 50, 45), sample(93, 49, 31), sample(120, 51, 39)])
    with pytest.raises(ValueError):
        assessment.comparison(0, 0, "off", 0, bad, 0.07)
    with pytest.raises(ValueError, match="unpaired cycles"):
        assessment.aggregate([assessment.comparison(0, 0, "shadow", 0, bad, 0.07)])


def test_sensitivity_charges_only_the_dense_work_before_each_token_and_requires_strict_win():
    from lab.portable_gpu.dream_dense_residual import requirement

    data = [sample(100, 50, 0, 0), sample(93, 52, 30), sample(120, 51, 0, 0)]
    case = assessment.comparison(0, 0, "off", 0, data, 0.07)
    budget = {"first": [4, 30], "finish": [30, 30]}
    assert requirement(case, 30, budget) == (500001, [])
    budget["first"][0] = 2
    assert requirement(case, 30, budget) == (None, ["first0"])
    budget["first"][0] = 0
    assert requirement(case, 30, budget) == (None, ["first0"])


def test_refuse_damaged_exposure_instead_of_extrapolating_a_win():
    from lab.portable_gpu.dream_dense_residual import requirement

    data = [sample(105, 50, 0, 0), sample(97, 46, 30), sample(110, 55, 0, 0)]
    case = assessment.comparison(0, 0, "off", 0, data, 0.07)
    budget = {"first": [4, 30], "finish": [30, 30]}
    assert requirement(case, 30, budget) == (0, [])
    case["violations"].append("wall")
    with pytest.raises(ValueError):
        requirement(case, 30, budget)
