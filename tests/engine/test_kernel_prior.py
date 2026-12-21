"""Synthetic calibration contracts. No GPU or model inference required."""
from copy import deepcopy

import pytest

from ironmule import reduction_policy
from lab.portable_gpu import kernel_prior


def _study(start, fast=(128, 4), four=(512, 16)):
    return [[{"threads": t, "parts": p, "rows": w,
              "us": scale * (1 if (t, p) == (four if w == 4 else fast) else 2)}
             for t, p in reduction_policy.ARMS for w in reduction_policy.WIDTHS] for scale in range(start, start+4)]


def test_forecast_frozen_before_held_out_study_and_replayed_by_width():
    training = [_study(1), _study(11)]
    later = [_study(21)]
    report = kernel_prior.compare(training, later)
    assert not report["performance_evidence"] and not report["serving_authorized"]
    for prefix, rows in (("first", 360), ("pooled", 720)):
        model = report["models"][prefix + "_median"]
        assert model["training_rows"] == rows
        assert model["global_shape"] == [128, 4] and model["by_width"]["4"] == [512, 16]
        result = report["scores"][prefix + "_median"]["overall"]
        assert result["routed_ratio_to_default"] == pytest.approx(.5)
        assert result["single_ratio_to_best"] == pytest.approx(2 ** .2)
        assert result["routed_ratio_to_best"] == pytest.approx(1.)
        assert result["width_4"]["single_ratio_to_best"] == pytest.approx(2.)
        assert result["width_4"]["absolute_log_error"] == pytest.approx(0.)
    changed = kernel_prior.compare(training, [_study(21, fast=(256, 8), four=(512, 4))])
    assert changed["models"] == report["models"] and changed["scores"] != report["scores"]


def test_study_majority_changes_prior_and_ties_are_stable():
    training = [_study(1, fast=(512, 64)), _study(11), _study(21)]
    later = [_study(31)]
    result = kernel_prior.compare(training, later)
    assert result["models"]["first_median"]["global_shape"] == [512, 64]
    assert result["models"]["pooled_median"]["global_shape"] == [128, 4]
    shuffled = deepcopy(training)
    for study in shuffled:
        for rows in study:
            rows.reverse()
    assert kernel_prior.compare(shuffled, later) == result
    tie = kernel_prior.compare(training[:2], later)
    assert tie["models"]["pooled_median"]["global_shape"] == [128, 4]


@pytest.mark.parametrize("source", ["same", "other", "held-out", "held-twice"])
def test_repeated_calibration_rejected_even_with_different_row_order_and_types(source):
    a, b, c = _study(1), _study(11), _study(21)
    target = {"same": a, "other": b, "held-out": c, "held-twice": c}[source]
    target[-1] = [dict(row, us=float(row["us"])) for row in reversed((c if source == "held-twice" else a)[0])]
    with pytest.raises(ValueError, match="duplicate CUDA calibration"):
        kernel_prior.compare([a, b], [c])


@pytest.mark.parametrize("damage", ["width", "empty", "negative", "nan", "bool", "missing", "extra", "one-study"])
def test_unusable_grids_do_not_generate_a_prior(damage):
    train, test = [_study(1), _study(11)], [_study(21)]
    row = test[0][0][0]
    if damage == "width":
        row["rows"] = True
    elif damage == "empty":
        test.clear()
    elif damage == "missing":
        test[0].pop()
    elif damage == "extra":
        row["unverified"] = True
    elif damage == "one-study":
        train.pop()
    else:
        row["us"] = {"negative": -1, "nan": float("nan"), "bool": True}[damage]
    with pytest.raises(ValueError):
        kernel_prior.compare(train, test)
