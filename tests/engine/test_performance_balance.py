"""Verify fixed-output time integration and protect the aggregate from double counting."""

from copy import deepcopy

import pytest

from ironmule import performance_balance as cost
from lab.portable_gpu import performance_observation as obs


def frames():
    def row(width, mixed):
        return {
            "widths_ns": dict(zip(cost.WIDTHS, width, strict=True)),
            "mixed_ns": mixed,
            "wall_ns": sum(width) + sum(mixed),
        }

    return [
        {
            "A": row((1, 2, 3, 5), [2, 3]),
            "AA": row((2, 2, 4, 4), [3, 3]),
            "B": row((1, 2, 3, 2), [2, 2]),
        }
        for _ in range(2)
    ]


def test_reconstruct_both_fixed_token_wall_deltas_and_exclude_duplicate_aggregate():
    clocks = frames()
    clocks[1]["B"]["mixed_ns"] = [1, 4]
    clocks[1]["B"]["wall_ns"] = 13
    v = [0.0] * 84
    for i, k in enumerate(obs.AXES):
        order, load, metric = k.split("/")
        if load == "aggregate":
            v[i] = -0.99
        if metric == "output_tps" and load == "16":
            v[i] = 1.0
        if metric == "output_tps" and load == "mixed":
            v[i] = 0.25 if order.startswith("A") else 0.0
    forecast = {
        "trained": 1,
        "deviation_scale": [0.2] * 84,
        "projected": v,
        "pass_probability": 0.25,
        "median_postselection_ns": 42,
    }
    r = cost.condition(clocks, "comparison", forecast, obs.AXES)
    assert r["predicted_time_saving"] == pytest.approx(2 / 15)
    assert r["orders"][0]["central"]["saving"] == pytest.approx(3 / 15)
    assert r["charge_micro_usd"] is r["gpu_time_ns"] is None
    assert r["stress_saving"] < 0 and r["probability_weighted_upside"] == pytest.approx(
        0.25 * 2 / 15
    )
    actual = cost.compare(clocks, r)
    assert actual["actual_time_saving"] == pytest.approx(2 / 15)
    assert actual["error"] == pytest.approx(0.0)
    assert cost.condition(clocks, "promoted", forecast, obs.AXES)[
        "predicted_time_saving"
    ] == pytest.approx(1 / 13)
    for field in ("wall_ns", "mixed_ns", "widths_ns"):
        bad = deepcopy(clocks)
        bad[1]["AA"][field] = {"wall_ns": 12, "mixed_ns": [2], "widths_ns": {"2": 7}}[
            field
        ]
        with pytest.raises(ValueError):
            cost.compare(bad, r)


def test_no_local_experience_or_undefined_inverse_has_no_savings_forecast():
    inp = {
        "trained": 0,
        "deviation_scale": None,
        "projected": [0.0] * 84,
        "pass_probability": 0.5,
        "median_postselection_ns": None,
    }
    assert (
        cost.condition(frames(), "promoted", inp, obs.AXES)["predicted_time_saving"]
        is None
    )
    inp.update(trained=1, deviation_scale=[0.3] * 84)
    inp["projected"][0] = -0.9
    f = cost.condition(frames(), "comparison", inp, obs.AXES)
    assert f["predicted_time_saving"] < 0 and f["stress_saving"] is None
    inp["projected"][0] = -1
    assert (
        cost.condition(frames(), "comparison", inp, obs.AXES)["predicted_time_saving"]
        is None
    )
    with pytest.raises(ValueError):
        cost.condition(frames(), "promoted", inp, obs.AXES[::-1])
