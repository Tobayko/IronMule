"""Distinguish time overlap, uneven rows, and actual ownership transfers."""

import pytest

from lab.portable_gpu import dream_ownership_work as work


def test_accounting_sweeps_each_wall_interval_once_including_an_interior_gap():
    both = work.sweep([(10, 15, 20, 30), (12, 17, 26, 38)])
    assert both == {
        "entrance": 5,
        "gap": 0,
        "pack": 2,
        "pack_pack": 3,
        "pack_body": 6,
        "body_body": 4,
        "body": 8,
    }
    gap = work.sweep([(10, 12, 12, 16), (12, 19, 19, 26)])
    assert gap["gap"] == 3 and sum(gap.values()) == 16 and gap["body_body"] == 0
    with pytest.raises(ValueError):
        work.sweep([(10, 11, 12, 16), (12, 19, 19, 26)])


def test_swapped_chunks_can_preserve_both_row_counts():
    first = [1, 3, 5, 20, 1, 18, 4, 1024, 0, 0, 0, 0, 0, 0, 0, 0x55555555, *([0] * 7)]
    last = [2, 4, 7, 30, 1, 14, 4, 1024, 0, 0, 0, 0, 0, 0, 0, 0xAAAAAAAA, *([0] * 7)]
    assert work.trace([first, last], 25, 4, 2048)["rows_moved"] == 0
    for v in (first, last):
        v[15] ^= 12
    got = work.trace([first, last], 25, 4, 2048)
    assert got["imbalance_rows"] == 0 and got["rows_moved"] == 128
    assert got["worker_gap_lower_ns"] == 13 and got["tail_ns"] == 10
    assert got["losing_with_long_gap"] and sum(got["partition_ns"].values()) == 29
    assert not work.trace([first, last], 19, 4, 2048)["losing_with_long_gap"]
    with pytest.raises(ValueError):
        work.trace([first, last], 25, 3, 2048)
