"""Probe-budget and transfer checks. No fitting on the A40 evaluation cells."""

from __future__ import annotations

import math
import statistics

import pytest

from lab.portable_gpu import dream_load_transfer as transfer


def test_archived_profiles_get_equal_hardware_weight_including_quality_misses():
    fitted = transfer.fit()
    assert fitted["graded"] == {"a100": 1944, "l40s": 324}
    assert fitted["missed"] == {"a100": 2, "l40s": 0}
    assert len(fitted["panels"]) == 14 and len(transfer.TRAIN) == 14
    per_card = []
    for suffix in (".json", ".jsonl"):
        folds = []
        for path in transfer.TRAIN:
            if not path.endswith(suffix):
                continue
            assert "a40" not in path
            sweeps, _ = transfer._history(path)
            fractions = [
                (math.log(x[8]) - math.log(x[1])) / (math.log(x[32]) - math.log(x[1]))
                for x in sweeps
            ]
            folds.append(statistics.median(fractions))
        per_card.append(statistics.median(folds))
    assert fitted["fractions"]["transfer"] == pytest.approx(
        sum(per_card) / 2, abs=1e-12
    )
    assert fitted["fractions"]["transfer"] != statistics.median(
        fitted["panels"].values()
    )


def test_each_policy_sees_only_two_rates_and_the_same_four_forecast_widths():
    fit = transfer.fit()
    rates = {"1": 20.0, "32": 120.0}
    pred = transfer.forecast(rates, fit)
    assert pred["admission"] is pred["g2"] is False
    results = pred["forecasts"]
    assert set(results) == set(transfer.SIMPLE + transfer.LEARNED)
    for row in results.values():
        assert set(row) == {"2", "4", "8", "16"}
        assert all(math.isfinite(x) and x > 0 for x in row.values())
    assert results["nearest"] == {"2": 20, "4": 20, "8": 120, "16": 120}
    assert results["capped"] == {"2": 40, "4": 80, "8": 120, "16": 120}
    assert results["geometric"]["8"] == pytest.approx(20 * 6**0.6)
    assert results["transfer"]["8"] == pytest.approx(
        20 * 6 ** fit["fractions"]["transfer"]
    )
    for w in (2, 4, 8, 16):
        # One-over-rate interpolates linearly in reciprocal concurrency.
        share = (1 / w - 1 / 32) / (1 - 1 / 32)
        assert results["amdahl"][str(w)] == pytest.approx(
            1 / (share / 20 + (1 - share) / 120)
        )
    for extra in ({"4": 45}, {"1": True}, {"1": float("inf")}, {"32": 0}, {"32": -2}):
        with pytest.raises(ValueError, match="two endpoint"):
            transfer.forecast({**rates, **extra}, fit)


def test_an_incomplete_or_forged_target_cannot_be_used_to_score_a_forecast():
    rates = {"1": 12, "32": 40}
    prediction = transfer.forecast(rates, transfer.fit())
    key = transfer._digest(prediction)
    prediction["forecasts"]["transfer"]["2"] = 40
    with pytest.raises(ValueError, match="changed prediction"):
        transfer.evaluate({}, {}, prediction, key)
    with pytest.raises(ValueError, match="unequal"):
        transfer._same_size({"generation": [[32, "length"]] * 7 + [[31, "stop"]]}, 1)
