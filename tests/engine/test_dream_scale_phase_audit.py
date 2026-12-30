"""Fail on missing data, favorable subsets and phase or control substitution."""

import json

import pytest

from lab.portable_gpu import dream_scale_phase_report as report


def test_only_the_preregistered_late_ingredient_can_reach_another_build():
    raw = report.DATA.read_bytes()
    result = report.review(raw)
    assert not result["eligible"] and result["next_for_full_proof"] == ["2"]
    arms = result["arms"]
    assert arms["2"]["delta"] == dict.fromkeys(("pair", "single", "fold"), -16)
    assert arms["2"]["lead"] == [24, 25, 28] == arms["0"]["lead"]
    assert arms["2"]["sites"] == [669, 669, 508]
    assert arms["2"]["registers"] == arms["0"]["registers"] == 118
    assert [arms[k]["registers"] for k in ("1", "3", "6", "7")] == [121, 123, 121, 120]
    assert result["fewer_registers"]
    assert "no_strict_saving_pair" in arms["4"]["refusals"]
    assert "no_strict_saving_fold" in arms["5"]["refusals"]
    assert "short_lead_pair" in arms["6"]["refusals"]
    assert result["contrasts"]["late"] == [-4, 0, 0]
    assert result["contrasts"]["non_pair"] == [0, -4, -4]
    assert result["contrasts"]["phase_interaction"] == [0, 0, 0]
    doc = json.loads(raw)
    del doc["panels"]["3"]
    with pytest.raises(ValueError):
        report.review(json.dumps(doc).encode())
