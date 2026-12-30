"""The suffix and any matching training group must stay outside the forecaster."""

import pytest

from lab.portable_gpu import dream_prefix120 as f


def case(width, p, q):
    return {
        "seed": 44021,
        "wave": "7+9",
        "width": width,
        "prefix": {"dense": p, "q5": 10 - p},
        "suffix": {"dense": q, "q5": 10 - q},
    }


def test_linear_calibration_uses_width_weights_and_no_target_fields():
    train = [case(26, 3, 4), case(52, 5, 5), case(62, 7, 6)]

    def predict(data):
        return f.estimate(data, 44117, "mixed16", 110, {"dense": 6, "q5": 4})

    truth = predict(train)
    assert truth["predictions"]["calibrated"] == pytest.approx(0.1)
    assert truth["coefficients"]["calibrated"] == pytest.approx([0, 0.5])
    many = predict(train + [train[0]] * 10)
    assert many["predictions"] == pytest.approx(truth["predictions"])
    for mismatch in ({"seed": 44117}, {"wave": "mixed16"}, {"width": 110}):
        with pytest.raises(ValueError, match="leakage"):
            predict([*train, train[0] | mismatch])


def test_suffix_changes_leave_observed_prefix_and_cutoff_unchanged():
    names = [
        "void mul_mat_q<(ggml_type)12, 8, false, (ggml_prec)30, true, false>(",
        "void mul_mat_q<(ggml_type)13, 8, false, (ggml_prec)30, false, false>(",
        "void mul_mat_q<(ggml_type)8, 112, false, (ggml_prec)30, false, false>(",
    ]
    symbols = [[name, [84, 1, 1], [32, 8, 1]] for name in names]

    def data(extra):
        events = []
        for i in range(39):
            events.append([10 * i, 1, 0])
            if i < 38:
                events.extend(
                    [[10 * i + 1, 2, 1], [10 * i + 3, 2 + int(i >= 4) * extra, 2]]
                )
        ref = {
            "seed": 44117,
            "wave": "7+9",
            "width": 110,
            "ordinal": 0,
            "span": 381,
            "interior": {
                "q5": 76,
                "dense": 76 + 34 * extra,
                "uncovered": 190 - 34 * extra,
            },
        }
        return f.split({"events": events, "span_ns": 381}, symbols, ref)

    one, two = data(0), data(3)
    assert one["observed_until_ns"] == two["observed_until_ns"] == 40
    assert one["prefix"] == two["prefix"] and one["suffix"] != two["suffix"]
