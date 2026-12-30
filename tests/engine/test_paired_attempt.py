"""Do not let the A40 startup failure become a partial comparison."""

import pytest

from lab.portable_gpu import paired_attempt as attempt


def test_only_the_completed_server_has_measurements():
    data = attempt.replay()
    assert (
        data["scope"] == "unpaired"
        and data["ratio"] is None
        and data["ironmule_cells"] == 0
    )
    assert not data["admission"] and not data["g2"]
    assert (
        sum(r["correct"] for r in data["vllm"].values())
        == sum(r["graded"] for r in data["vllm"].values())
        == 324
    )
    plan = data["conditional_memory_by_free_gib"]["44"]
    assert (plan["mode"], plan["retained_shapes"], plan["repack"]) == (
        "partial",
        5,
        9196011520,
    )
    assert (
        plan["workspace"]
        + plan["repack"]
        + plan["kv"]
        + plan["model"]
        + plan["reserve"]
        <= 44 << 30
    )


def test_no_stitching_between_attempts_or_engines():
    failed, solo = attempt.read("tuning-failure"), attempt.read("unpaired")
    solo["arms"][1]["tokenization"]["digest"] = solo["arms"][0]["tokenization"][
        "digest"
    ]
    with pytest.raises(ValueError, match="unverified arm"):
        attempt._unpaired(failed, solo)
    failed["reports"]["gguf"]["events"][0]["widths_recorded"] = [1]
    with pytest.raises(ValueError, match="invented"):
        attempt._events(failed)
    fresh = attempt.read("tuning-failure")
    fresh["reports"]["awq"]["events"][1]["started"] = True
    with pytest.raises(ValueError, match="invented AWQ"):
        attempt._events(fresh)


def test_timing_and_copy_budget_must_be_reconstructible():
    failed, solo = attempt.read("tuning-failure"), attempt.read("unpaired")
    solo["runs"][-1]["wall_s"] *= 1.2
    with pytest.raises(ValueError, match="inconsistent"):
        attempt._unpaired(failed, solo)
    archive = attempt.read("memory")
    archive["calibration"]["entries"][0]["variant"] += 1
    with pytest.raises(ValueError, match="dispatch"):
        attempt.projection(failed, archive)
