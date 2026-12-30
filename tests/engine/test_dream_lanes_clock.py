import pytest

from lab.portable_gpu import dream_lanes_clock as clock


def test_time_charges_controls_both_orders_and_early_failures():
    s = clock.SECOND
    values = {"S": (1, 1, 1.3), "P": (1, 0, 1.05), "D": (0, 0, 0.98), "B": (0, 0, 0.95)}
    got = clock._account("SDB", s, {"S": 2 * s, "D": s, "B": 4 * s}, values)
    assert got["found"] == [0, 0, 1, 1, 1, 1, 1, 1]
    assert got["optimum"] == [0, 0, 0, 1, 1, 1, 1, 1]
    assert got["time_to_success"] == 4 and got["time_to_best"] == 8
    missed = clock._account("SDB", s, {"S": 99 * s, "D": s, "B": s}, values)
    assert not any(missed["found"]) and missed["time_to_success"] == 100
    with pytest.raises(ValueError):
        clock._account("SSB", s, {}, values)


def test_best_failure_never_counts_as_success():
    values = {"S": (1, 0, 1.1), "D": (1, 0, 1.2), "B": (1, 0, 1.3)}
    failed = clock._account("SDB", 1, dict.fromkeys(values, 1), values)
    assert failed["optimum"] == [1] * 8 and failed["found"] == [0] * 8
    assert failed["time_to_best"] < failed["time_to_success"]


def test_always_rejecting_can_beat_neutral_without_learning():
    cells = [
        {
            "lead": 0,
            "comparisons": {
                a: {
                    "losses": ["throughput"],
                    "ratios": {"first55": 1.1, "first26": 1.3},
                }
                for a in clock.plan.FACTORS
            },
        }
    ]
    forecast = [{a: {"clean": 0.01} for a in clock.plan.FACTORS}]
    r = clock._reference(cells, cells, forecast, "clean")
    assert r["model_brier"] < r["constant_brier"] < 0.25
    assert r["negative_only_brier"] == 0 and not r["discriminating_support"]
