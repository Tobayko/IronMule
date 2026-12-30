"""An isolated reader and a modeled traffic reduction grant no GPU permission."""

from copy import deepcopy

import pytest

from lab.portable_gpu import dream_period_outcome as report


def test_rebuild_traffic_before_and_after_cold_conversion():
    doc = report.sealed()
    result = report.verify(doc)
    assert result["performance"] is None
    assert not result["receipt_replay"] and not result["g2"]
    assert all(result[key] is False for key in report.journal.SHADOW)
    sums = result["summary"]
    assert sums["counts"]["jobs"] == 3009
    assert sums["counts"]["words"] == 69_574_656
    assert sums["first_positive_full_conversion"] == {
        "graph_count": 36,
        "request_sets": 20,
    }
    pair = sums["pair55"]
    assert pair["weights"]["sectors"] == [29_319_168, 26_697_728]
    assert pair["weights"]["identical_passes_to_positive"] == 22
    assert pair["weights"]["all_net"] == -54_001_664
    assert sums["panel"]["weights"]["all_net"] == 2_969_600
    assert sums["panel"]["delta"]["issued"] == -1_093_376


def test_reject_mutated_history_missing_receipts_and_promotion(tmp_path):
    doc = report.sealed()
    for key, value in (("g2", True), ("performance", 0), ("evidence", "device")):
        with pytest.raises(ValueError, match="changed inputs or promotion"):
            report.verify({**doc, key: value})
    for key in ("seal", "jobs", "peak_kib"):
        changed = deepcopy(doc)
        changed["layers"][0][key] = changed["layers"][1][key] if key == "seal" else 0
        with pytest.raises(ValueError, match="mutated audit"):
            report.verify(changed)
    # The published summary alone is deliberately insufficient to claim replay.
    with pytest.raises(ValueError, match="journal files"):
        report.verify(doc, tmp_path)
