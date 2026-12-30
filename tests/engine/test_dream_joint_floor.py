"""A conditional prefill minimum is zero exactly when decode alone suffices."""

import pytest

from lab.portable_gpu import dream_joint_pressure as pressure


def trial(first, finish):
    def compare(base, observed):
        return [base, observed, base + 10]

    v = {}
    for k in ("first", "first0", "first1", "ttft_p95", "ttft_median"):
        v[k] = compare(100, first)
    for k in ("finish", "finish0", "finish1", "latency_p95", "latency_median"):
        v[k] = compare(130, finish)
    v["prefill"] = compare(96, 90)
    v["wall"] = compare(141, finish + 11)
    failed = [k for k, (a, b, aa) in v.items() if b >= min(a, aa)]
    return {"elapsed": v, "violations": failed}


def target():
    costs = {"residual": 20, "sparse": 10, "dense": 14, "parent": 30}
    return {
        "by_first_ns": {k: [v, v] for k, v in costs.items()},
        "work_ns": costs,
        "decode_ns": 10,
    }


def test_infinite_decode_speed_may_cover_a_completion_loss_but_never_a_first_miss():
    item = trial(98, 135)
    assert "wall" in item["violations"]
    info = pressure.requirement(item, target())
    assert info["route"] == "either"
    assert info["needed_ppm"] == {
        "residual": 250001,
        "parent": 166667,
        "dense": 357143,
        "sparse": 500001,
        "decode": 500001,
        "residual_floor": 0,
        "residual_and_decode": 166667,
    }
    item = trial(101, 135)
    risk = pressure.requirement(item, target())
    assert risk["route"] == "prefill_required"
    assert risk["needed_ppm"]["decode"] is None
    assert risk["needed_ppm"]["residual_floor"] == 50001
    with pytest.raises(ValueError):
        pressure.requirement(item | {"violations": []}, target())


@pytest.mark.parametrize(
    ("later", "route", "floor"),
    [
        (129, "passed", 0),
        (140, "prefill_required", 1),
        (150, "both_required", 500001),
        (160, "outside_remaining_work", None),
    ],
)
def test_decode_boundary_including_exact_ties_is_conservative(later, route, floor):
    verdict = pressure.requirement(trial(98, later), target())
    assert verdict["route"] == route
    assert verdict["needed_ppm"]["residual_floor"] == floor
    assert (verdict["needed_ppm"]["decode"] is not None) == (floor == 0)
