"""Protect conditional CPU bounds from double counting and invented parents."""

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import dream_prompt_bound as bound


def test_same_savings_must_apply_to_both_arms():
    # Improving B helps the single request more, so a best-case bound skips B.
    assert bound.limit({"a": 120, "b": 100}, {"a": 65, "b": 140}, 60) == {
        "remaining_ns": 5,
        "shared_ceiling_ns": 55,
        "minimum_pair_only_groups": 1,
    }


@pytest.mark.parametrize(("gap", "expected"), [(130, 2), (220, 2), (221, None)])
def test_oracle_pair_only_minimum(gap, expected):
    result = bound.limit({"b": 100, "a": 120}, {"a": 90, "b": 75}, gap)
    assert result["minimum_pair_only_groups"] == expected


@pytest.mark.parametrize("single", [{"c": 1}, {"a": -1}, {"a": True}, {"a": 0}])
def test_bad_counterfactual_cannot_enter_savings(single):
    with pytest.raises(ValueError, match="unmatched matrices"):
        bound.limit({"a": 12}, single, 10)


def test_separate_prompt_and_projection_and_reject_wrong_width():
    rows = [
        ["MUL_MAT", "q4_K", 128, m, n, 0, 3, 5]
        for n, size in ((52, 11), (2, 3))
        for m in range(1, size + 1)
    ]
    assert len(bound.split(rows, 26, 2)[0]) == 14
    with pytest.raises(ValueError, match="duplicate matrix"):
        bound.split(rows + [rows[0]], 26, 2)
    rows[0][4] = 26
    with pytest.raises(ValueError, match="unmapped matrix"):
        bound.split(rows, 26, 2)


def test_no_reuse_of_unrelated_parent(tmp_path):
    db = Memory(tmp_path / "experience")
    db.append("ready.test", {}, {})
    before = db.verify()
    with pytest.raises(ValueError, match="missing local decision"):
        bound.remember(tmp_path)
    assert db.verify() == before
    with pytest.raises(ValueError, match="unknown decision"):
        bound.analyze({"next": "bound_joint_savings_by_width"})
