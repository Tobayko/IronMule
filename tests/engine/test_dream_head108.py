"""Fault injection for a scoped CPU experiment, with no service approval."""

from copy import deepcopy

import pytest

from ironmule import operator_transfer as ml
from lab.portable_gpu import dream_head108_check as gate
from lab.portable_gpu import dream_head108_diagnosis as audit


def row(arm, projection, remainder):
    def call(width, prefill):
        mode = 2 if arm == "B" else 1
        values = width * 248320
        receipt = [mode, projection, values, 0, 0, 0] if width < 8 else []
        return [prefill, width, 100, receipt]

    return {
        "case": gate.CASES[2],
        "arm": arm,
        "inputs": "b" * 64,
        "calls": [call(2, True) for _ in range(4)]
        + [call(8, False) for _ in range(11)],
        "pair": {"ordinal": 0, "ns": 100, "process_ns": 173, "workers": []},
        "wave_ns": projection * 4 + remainder,
        "release_ns": None,
        "requests": [[110 + i, 1450 + i] for i in range(8)],
    }


def test_clock_breakdown_preserves_a_measured_regression():
    data = [row("A", 20, 1460), row("B", 10, 1560), row("AA", 21, 1468)]
    report, changes = audit.partition(data)
    assert changes == [[2, 0.5]] * 4
    a = report["saved_ns"]["A"]
    assert a["projection"] == 40 and a["remainder"] == -100 and a["wave"] == -60
    assert a["pair_projection"] == 10 and a["pair"] == 0 and a["pair_remainder"] == -10
    assert report["wave_gap_exceeds_selected_work"]
    assert report["all_projections_faster_in_sum"]


def test_rejected_wide_path_cannot_run_or_be_hidden():
    probe = row("B", 10, 1560)
    gate.validate_calls(probe)
    for i in range(15):
        bad = deepcopy(probe)
        bad["calls"][i][3] = [] if i < 4 else [2, 10, 8 * 248320, 0, 0, 0]
        with pytest.raises(ValueError):
            gate.validate_calls(bad)


def test_control_must_really_execute_stock():
    probe = row("AA", 20, 1460)
    probe["calls"][0][3][0] = 2
    with pytest.raises(ValueError):
        gate.validate_calls(probe)


def test_penalty_is_selected_with_a_whole_width_held_back():
    points = [[2, 0.2, 0.4], [3, 0.5, 0.3], [4, 0.35, 0.65], [5, 0.9, 0.3]]
    model = ml.fit(points)
    # Both estimates remain between each held-out pair. On equal errors
    # choose the stronger shrinkage. Unpenalized covariance is 0.5 and
    # the denominator increases from 5 to 6.
    assert model["validation_mae"][0] == model["validation_mae"][1]
    assert model["penalty"] == 1
    assert model["slope"] == pytest.approx(0.5 / 6)
    assert model["validation_mae"][0] == pytest.approx((0.1 + 0.1 + 0.15 + 0.3) / 4)
    for malformed in (
        points[:3],
        points + [points[0]],
        points + [[6, 0.4, float("nan")]],
    ):
        with pytest.raises(ValueError):
            ml.fit(malformed)


def test_many_calls_in_one_wave_cannot_outvote_a_small_load():
    model = ml.fit([[i, 0.25, 0.25] for i in range(2, 6)])
    report = ml.audit(
        model, [[[[2, 0.25]] * 300, [[2, 0.25]]], [[[5, -0.75]], [[5, -0.75]]]]
    )
    assert report["mae"]["ridge"] == 0.5
    assert report["retire"] and not report["adopt"]
    with pytest.raises(ValueError):
        ml.audit(model, [[[[2, 0.25]], [[2, 0.25]]], [[[12, 0.4]], [[5, 0.4]]]])
