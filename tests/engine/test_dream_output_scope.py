"""Archived batch evidence can narrow a control but cannot authorize a service."""

from copy import deepcopy

import pytest

from lab.portable_gpu import dream_output_scope as scope


def wave():
    calls = [
        {"prompt": 55, "decode": 0, "logits": 1},
        {"prompt": 26, "decode": 0, "logits": 1},
        {"prompt": 0, "decode": 2, "logits": 2},
    ]
    results = [{"correct": True, "tokens": 1}, {"correct": True, "tokens": 5}]
    return {
        "lengths": [55, 26],
        "full_shapes": calls,
        "batches": deepcopy(calls),
        "reference": results,
        "profiled": deepcopy(results),
    }


@pytest.mark.parametrize(
    "kind",
    ["joint", "mixed_decode", "missing_output", "partial", "quality", "changed_output"],
)
def test_shape_only_matches_are_not_enough(kind):
    x = wave()
    if kind == "joint":
        x["batches"] = x["full_shapes"] = [
            {"prompt": 52, "decode": 0, "logits": 2},
            {"prompt": 29, "decode": 0, "logits": 1},
        ]
    if kind == "mixed_decode":
        for key in ("batches", "full_shapes"):
            x[key][0]["decode"] = 1
    if kind == "missing_output":
        for key in ("batches", "full_shapes"):
            x[key][0]["logits"] = 0
    if kind == "partial":
        x["batches"].pop(0)
    if kind == "quality":
        x["profiled"][0]["correct"] = x["reference"][0]["correct"] = False
    if kind == "changed_output":
        x["profiled"][1]["tokens"] = 6
    with pytest.raises(ValueError):
        scope.shapes(x)


def test_control_selection_uses_mixed_prompt_rows_instead_of_different_workloads():
    separate = scope.shapes(wave())
    table = {
        "s-tail2": separate,
        "s-copy4": [[298, 2], [298, 2]],
        "s-7+9": [[110, 2], [26, 1]],
        "s-mixed16": [[52, 2], [52, 2], [55, 1]],
    }
    choice = scope.coverage(table)
    assert choice["mixed_groups"] == [[55, 1, 110], [26, 2, 104]]
    assert (
        choice["priority_length"] == 55
        and choice["by_wave"]["s-tail2"]["same_as_separate"]
    )
    assert choice["whole_segmented_sequence"] == 0 and choice["post_hoc"]
    assert not any(
        choice[k] for k in ("timing", "equivalent_arithmetic", "service_change", "g2")
    )


def test_modified_archive_rejected_before_decode(tmp_path):
    p = tmp_path / "profile.zip"
    p.write_bytes(b"PK")
    with pytest.raises(ValueError, match="archive digest"):
        scope.archived(p)
