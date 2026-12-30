"""Falsify transfer, accidental repeats, and training-fold leakage."""

import copy

import pytest

from ironmule import arrival_forecast as model
from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_offset_forecast as calls

DEVICE = sha(b"processor")
ENGINE = sha(b"engine")


def training():
    history = []
    for group, n in enumerate((2, 4, 8, 16)):
        key = sha(encode(group))
        for prefill, count, slots in ((True, n * 10, 2), (False, n, n)):
            history.append(
                [
                    sha(encode([key, prefill])),
                    key,
                    prefill,
                    count,
                    slots,
                    1000 + 100 * count,
                ]
            )
    return history


def test_local_costs_fit_whole_group_history_and_refuse_changed_engine_or_device():
    data = training()
    before = copy.deepcopy(data)
    saved = model.fit(data, DEVICE, ENGINE)
    assert saved["prefill"]["selected"] == "affine"
    assert saved["decode"]["selected"] == "affine"
    assert saved["prefill"]["groups"] == 4
    assert model.estimate(saved, DEVICE, ENGINE, True, 100, 2)["selected"] == 11000
    assert model.estimate(saved, DEVICE, ENGINE, False, 7, 7)["selected"] == 1700
    assert model.fit(data, DEVICE, ENGINE) == saved and data == before
    for bad in (
        (ENGINE, ENGINE, True, 110, 2),
        (DEVICE, DEVICE, True, 110, 2),
        (DEVICE, ENGINE, True, 101, 2),
        (DEVICE, ENGINE, False, 2, 1),
    ):
        with pytest.raises(ValueError):
            model.estimate(saved, *bad)


def test_repeated_id_sparse_folds_or_invalid_clock_cannot_be_fitted():
    data = training()
    bad = copy.deepcopy(data)
    bad[0][-1] = True
    duplicate = copy.deepcopy(data)
    duplicate[1][0] = duplicate[0][0]
    single = copy.deepcopy(data)
    for row in single:
        row[1] = data[0][1]
    for target in (bad, duplicate, single):
        with pytest.raises(ValueError):
            model.fit(target, DEVICE, ENGINE)


def test_forecast_does_not_count_time_before_release_and_retains_first_group_decode():
    fitted = model.fit(training(), calls.HARDWARE, calls.ENGINE)
    shape = [20, 20, 30, 30]
    result = calls.forecast(shape, 2, 1000, fitted)["selected"]
    assert result["calls"] == [5000, 7000, 1200, 1200]
    assert result["first"] == [5000, 5000, 11000, 11000]
    assert result["finish"] == [13200, 13200, 13400, 13400]
    assert result["work"] == 14400
    with pytest.raises(ValueError):
        calls.forecast(shape, 2, 99999999, fitted)
