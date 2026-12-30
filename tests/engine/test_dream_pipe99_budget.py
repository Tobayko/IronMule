"""A recovered pair still has to protect each request and both controls."""

import pytest

from lab.portable_gpu.dream_pipe99_budget import required


def test_minimum_advance_accounts_for_the_earliest_leader_across_controls():
    sample = {"a": [80, 90], "b": [82, 95]}
    controls = [{"a": [41, 99], "b": [98, 100]}, {"a": [65, 94], "b": [80, 91]}]
    result = required(sample, controls, 60, 10)
    assert result["minimum_common_ns"] == 39
    assert result["if_setup_free_ns"] == 29
    assert result["if_setup_free_fraction"] == pytest.approx(29 / 60)
    assert (
        result["setup_alone_insufficient"] and not result["entire_native_insufficient"]
    )
    assert required(sample, controls[::-1], 60, 10) == result
    controls[1]["b"][1] = 90
    with pytest.raises(ValueError):
        required(sample, controls[:1], 60, 10)


def test_late_answer_can_fail_even_if_both_first_tokens_pass():
    sample = {"a": [80, 90], "b": [82, 250]}
    control = {"a": [81, 92], "b": [86, 95]}
    result = required(sample, [control, control], 60, 10)
    assert result["minimum_common_ns"] == 155 and result["entire_native_insufficient"]
    with pytest.raises(ValueError):
        required(sample, [control, control], 72, 10)
    with pytest.raises(ValueError):
        required(sample, [control, control], True, 10)
