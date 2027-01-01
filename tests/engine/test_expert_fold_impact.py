"""Would a faster narrow prefill meet both historical copy-pair tails?"""

import json

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import expert_fold_impact as study


def _job(first, end):
    return {"first": {"B": first}, "end": {"B": end}, "kind": "split"}


def test_overlapping_waits_only_contribute_once_and_only_before_the_event():
    wave = {"jobs": [_job(60, 80), _job(100, 220)], "caps": [90, 160]}
    result = study.sensitivity(wave, 10, 5)
    assert [v["optimistic_ms"] for v in result["first"]] == [30, 50]
    assert [v["optimistic_ms"] for v in result["completion"]] == [40, 50]
    assert result["remaining_ms"] == 10
    assert result["max_required_fraction"] == 1.2
    for stock, changed in ((True, 1), (10, False), (10, 10), (10, -1), (10, 0), (10, 11)):
        with pytest.raises(ValueError, match="tile counts"):
            study.sensitivity(wave, stock, changed)
    wave["jobs"][0]["kind"] = "joint"
    with pytest.raises(ValueError, match="joint call"):
        study.sensitivity(wave, 10, 5)


def test_pooled_ratio_is_not_a_physical_limit_or_a_license_to_drop_worse_inputs():
    actual = study.audit()
    raw = (study.review.base.ROOT / "q4k-expert-impact-20270101.json").read_bytes()
    assert sha(raw) == "b51156f2de232b9030cb2145a754f4dc78a506087089deefc15fc35b019be236"
    assert json.loads(raw) == actual
    assert actual["orders"] == 42 and actual["joint_unaffected"] == 166 and actual["waves"] == 168
    older, latest = sorted(actual["misses"], key=lambda row: row["wave"])
    assert [older["wave"], latest["wave"]] == [1, 14]
    for case in (older, latest):
        assert len(case["scenarios"]) == 5
        assert all(r["subset"]["max_required_fraction"] > 2 for r in case["scenarios"].values())
    pool = latest["scenarios"]["pooled"]
    assert pool["subset"]["first"][0]["required_ms"] == pytest.approx(4.389337, abs=1e-6)
    assert pool["subset"]["completion"][0]["required_ms"] == pytest.approx(24.703334, abs=1e-6)
    assert pool["subset"]["remaining_ms"] == pytest.approx(14.32854, abs=1e-5)
    assert pool["full"]["remaining_ms"] == pytest.approx(0.41412, abs=1e-5)
    # One individual ratio changes the sign, so no categorical impossibility.
    assert sum(r["full"]["remaining_ms"] == 0 for r in latest["scenarios"].values()) == 1
    assert actual["measured_gain"] is None and actual["post_hoc"]
    assert not any(actual[k] for k in study.review.base.maps.study.DENY)
