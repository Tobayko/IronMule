"""Synthetic deadlines: verify which interventions can affect each measurement."""

from fractions import Fraction
from statistics import median

import pytest

from lab.portable_gpu import dream_deadline_pressure as path


def fixture():
    # Request 0 can benefit only from the first prompt, request 1 from both.
    scope = {"by_first_ns": [10, 80], "remaining_prefill_ns": 80, "decode_ns": 40}
    times = {
        "wall": [305, 320, 301],
        "prefill": [206, 205, 206],
        "first0": [100, 104, 101],
        "first1": [245, 230, 244],
        "first": [245, 230, 244],
        "ttft_p95": [245, 230, 244],
        "ttft_median": [172.5, 167, 172.5],
        "finish0": [300, 319, 298],
        "finish1": [300, 319, 298],
        "finish": [300, 319, 298],
        "latency_p95": [300, 319, 298],
        "latency_median": [300, 319, 298],
    }
    return times, scope


def test_decode_cannot_fix_early_delivery_and_control_ties_fail():
    times, scope = fixture()
    assert path.deficits(times, scope, 0, path.UNIT) == ["first0"]
    assert path.crossing(lambda p: path.deficits(times, scope, p, 0)) == 400001
    assert path.crossing(lambda d: path.deficits(times, scope, 0, d)) is None
    times["first0"] = [105, 104, 105]
    assert path.crossing(lambda d: path.deficits(times, scope, 0, d)) == 525001
    times["finish0"] = [299, 319, 297]
    assert path.crossing(lambda d: path.deficits(times, scope, 0, d)) == 550001
    for v in (False, -1, 1.0, 1000001):
        with pytest.raises(ValueError):
            path.deficits(times, scope, v, 0)
        with pytest.raises(ValueError):
            path.deficits(times, scope, 0, v)


def test_integer_frontier_matches_independent_fractional_grid():
    times, scope = fixture()
    # Make the median limiting despite a passing maximum.
    times["ttft_median"] = [140, 167, 142]
    left = path.crossing(lambda p: path.deficits(times, scope, p, path.UNIT))
    assert left == 600001
    for f in range(0, path.UNIT + 1, 5000):
        for d in (0, 250000, 525000, 1000000):
            p, q = Fraction(f, 10**6), Fraction(d, 10**6)
            a, b = 104 - 10 * p, 230 - 80 * p
            finish = 319 - 80 * p - 40 * q
            expected = (
                a < 100
                and b < 244
                and median((a, b)) < 140
                and finish < 298
                and 320 - 80 * p - 40 * q < 301
                and 205 - 80 * p < 206
            )
            assert (not path.deficits(times, scope, f, d)) == expected


def test_cannot_credit_future_compute_or_break_the_clock_identity():
    sample = {
        "wave": {
            "run": [100, 400],
            "first": [190],
            "finish": [385],
            "calls": [
                {"prefill": True, "window": [110, 180, 1, 71]},
                {"prefill": False, "window": [210, 380, 72, 238]},
            ],
        },
        "dense": [
            {
                "ledger": [
                    [120 + 10 * k, 0, 0, 124 + 10 * k]
                    for _ in range(2)
                    for k in range(4)
                ]
            }
        ],
    }
    trial = {
        "candidate_clock": {"dense": 16},
        "elapsed": {
            "wall": [0, 300, 0],
            "first0": [0, 90, 0],
            "prefill": [0, 82, 0],
            "decode": [0, 175, 0],
        },
    }
    assert path.budget(sample, trial) == {
        "by_first_ns": [54],
        "remaining_prefill_ns": 54,
        "decode_ns": 170,
    }
    sample["wave"]["first"] = [165]
    with pytest.raises(ValueError, match="incomplete prefill"):
        path.budget(sample, trial)
    sample["wave"]["first"] = [190]
    sample["wave"]["calls"][-1]["window"][0] = 188
    with pytest.raises(ValueError, match="decode before"):
        path.budget(sample, trial)
