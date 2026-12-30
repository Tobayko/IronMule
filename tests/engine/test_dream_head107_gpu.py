"""Interval and scope checks without a GPU or a dependency on private traces."""

from collections import Counter

import pytest

from lab.portable_gpu import dream_head107_gpu as gpu

VEC = "void mul_mat_vec_q<(ggml_type)14, 2, false, false, false>(...)"
FEW = "void mul_mat_q_few<(ggml_type)14, 1, 1, false>(...)"


def test_exclusive_time_counts_same_family_once_and_excludes_overlap():
    events = [[1, 8, 0], [3, 4, 1], [4, 2, 2], [9, 3, 2]]
    actual = gpu.exposure(14, events, ["vec2", "few1", None])
    assert actual["q6_events"] == 2
    assert actual["q6_sum_ns"] == 12
    assert actual["q6_union_ns"] == 8
    assert actual["q6_with_other_ns"] == 2
    assert actual["q6_only_ns"] == 6
    assert actual["multi_event_ns"] == 4
    assert actual["union_ns"] == 11
    assert actual["uncovered_ns"] == 3


@pytest.mark.parametrize(
    "events",
    [
        [[1, 2, 1]],  # No typed Q6 launch
        [[1, 2, 0], [0, 2, 0]],  # Unsorted
        [[0, 2, True]],  # Noninteger symbol index
        [[1, 5, 0]],  # Outside marker
    ],
)
def test_missing_or_corrupt_marker_is_never_zero_exposure(events):
    with pytest.raises(ValueError):
        gpu.exposure(5, events, ["vec2", None])


def test_projection_family_requires_exact_type_and_geometry():
    def label(name, width):
        return gpu.label([name, [width, 1, 1], [32, 4, 1]])

    assert label(VEC, 124160) == "vec2"
    assert label(FEW, 15520) == "few1"
    assert label(VEC.replace("14,", "13,"), 124160) is None
    with pytest.raises(ValueError):
        label(VEC, 248320)
    with pytest.raises(ValueError):
        label(VEC.replace("vec_q", "vec_q_moe"), 124160)


def test_paired_subset_is_prefill_only_and_reconciles_against_raw_launches():
    prompt = {
        "prompt": 110,
        "decode": 0,
        "logits": 2,
        "span_ns": 8,
        "events": [[1, 6, 0]],
    }
    decode = {
        "prompt": 0,
        "decode": 4,
        "logits": 4,
        "span_ns": 7,
        "events": [[1, 5, 1]],
    }
    row = {
        "symbols": [
            [VEC, [124160, 1, 1], [32, 4, 1]],
            [FEW, [15520, 1, 1], [32, 4, 1]],
        ],
        "batches": [prompt, decode],
        "outside": {"count": 0, "duration_ns": 0},
    }
    reference = {
        "phases": {
            phase: {
                "batches": 1,
                "kernels": 1,
                "sum_ns": t,
                "union_ns": t,
                "by_kernel_ns": {symbol: t},
            }
            for phase, t, symbol in (("prefill", 6, VEC), ("decode", 5, FEW))
        }
    }
    counts = Counter()
    result = gpu._wave(row, reference, counts)
    assert counts == {"vec2": 1, "few1": 1}
    assert result["prompt110"] == result["prefill"]
    assert result["prompt110"]["q6_only_ns"] == 6
    assert result["decode"]["q6_only_ns"] == 5
    reference["phases"]["decode"]["by_kernel_ns"][FEW] += 1
    with pytest.raises(ValueError):
        gpu._wave(row, reference, Counter())


def test_unpinned_archive_cannot_supply_a_result(tmp_path):
    path = tmp_path / "profile.zip"
    path.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="archive digest"):
        gpu.report(path)
