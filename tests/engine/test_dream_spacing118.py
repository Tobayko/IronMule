"""Preserve uncovered time, boundaries and operand type across GPU shapes."""

import pytest

from lab.portable_gpu import dream_cost119 as elastic
from lab.portable_gpu import dream_spacing118 as gpu


def test_split_keeps_crossing_kernel_overlaps_and_the_final_q5():
    data = [
        (1, 3, "other"),
        (3, 2, "q4"),
        (6, 3, "q5"),
        (8, 2, "q5"),
        (11, 2, "q4"),
        (13, 2, "q5"),
    ]
    parts = gpu.split(17, data)
    assert [r.total() for r in parts] == [3, 2, 6, 2, 4]
    assert parts[1]["overlap"] == parts[2]["overlap"] == 1
    assert parts[2]["q5"] == 3 and parts[2]["uncovered"] == 2
    assert parts[4]["q5"] == 2 and parts[4]["uncovered"] == 2
    for bad in ([(1, 3, "q4"), (2, 3, "q4")], [(0, 1, "other")], [(3, 15, "q4")]):
        with pytest.raises(ValueError):
            gpu.split(17, bad)


def test_do_not_count_fixup_activation_or_vector_as_matrix():
    core = "void mul_mat_q<(ggml_type)8, 112, false, (ggml_prec)30, false, false>("
    fix = "void mul_mat_q_stream_k_fixup<(ggml_type)8, 112, false, (ggml_prec)30>("
    first = [core, [84, 1, 1], [32, 8, 1]]
    last = [fix, [84, 4, 1], [32, 4, 1]]
    assert gpu.label(first) == "q8_grid_84" and gpu.label(last) == "fixup"
    assert elastic.tag(first) == ("dense", "84/112/false")
    assert elastic.tag(last) == ("fixup", "84/112/false")
    for name, family in (
        ("void quantize_mmq_q8_1<", "convert"),
        ("void mul_mat_vec_q<(ggml_type)8,", "other"),
    ):
        symbol = [name, [84, 1, 1], [32, 8, 1]]
        assert gpu.label(symbol) == elastic.tag(symbol)[0] == family
    with pytest.raises(ValueError):
        gpu.label([core, [8, 1, 1], first[2]])
    for indices, error in (
        ([1], "orphaned reduction"),
        ([0, 0], "unverified CPU experiment (unmatched fixup)"),
        ([0, 2], "unverified CPU experiment (unmatched fixup)"),
    ):
        events = [[i * 2, 1, k] for i, k in enumerate(indices)]
        with pytest.raises(ValueError) as caught:
            elastic.account(
                {
                    "prompt": 55,
                    "logits": 1,
                    "decode": 0,
                    "span_ns": 10,
                    "events": events,
                },
                [first, last, [fix, [32, 4, 1], last[2]]],
            )
        assert str(caught.value) == error


def test_archive_digest_checked_before_parsing():
    with pytest.raises(ValueError, match="CUPTI"):
        gpu.audit(b"invalid")
    with pytest.raises(ValueError, match="archive"):
        elastic.audit(b"invalid", {})
