"""Protect coverage of parallel work before ranking CPU operator families."""

from types import SimpleNamespace as Record

import pytest

from lab.portable_gpu.dream_wave106_check import measure
from lab.portable_gpu.dream_wave106_worker import summarize


def event(start, end):
    return Record(
        start=start, finish=end, cpu=end - start, op=b"MUL_MAT", dtype=b"q6_K"
    )


def test_envelopes_use_elapsed_time_once_and_preserve_both_cpu_clocks():
    workers = [[event(0, 10), event(13, 15)], [event(1, 9), event(17, 21)]]
    node = summarize(workers, 0, 2, 0, 21)["MUL_MAT/q6_K"]
    # First node nested, second disjoint. Three ns outside the envelopes.
    assert node == [2, 18, 8, 7, 5, 12, 12, 12, 12]
    assert measure(node) == 18
    for i in [1, 2, 3, 4, 5, 6]:
        corrupt = node.copy()
        corrupt[i] += 4
        with pytest.raises(ValueError):
            measure(corrupt)


def test_next_operation_cannot_start_inside_another_envelope():
    workers = [[event(0, 9), event(10, 13)], [event(1, 11), event(12, 21)]]
    with pytest.raises(ValueError, match="overlapping"):
        summarize(workers, 0, 2, 0, 21)
    workers[1][0].op = b"MUL_MAT_ID"
    with pytest.raises(ValueError, match="unpaired"):
        summarize(workers, 0, 2, 0, 21)


def test_missing_workers_or_negative_clock_do_not_rank():
    with pytest.raises(ValueError):
        measure([10, 100, 100, 0, 0, 100, 100, -1, 90])
    with pytest.raises(ValueError):
        measure([10, 100, 0, 100, 0, 100, 0, 100, 0])
    with pytest.raises(ValueError, match="missing"):
        summarize([], 0, 0, 0, 3)
