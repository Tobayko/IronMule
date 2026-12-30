"""Do not mistake overlapping worker charges for elapsed prompt time."""

import pytest

from lab.portable_gpu import dream_tail113_check as graph


def test_monotonic_worker_cpu_independent_of_bracketed_wall_clock():
    stamps = [10, 4, 11, 15, 7, 16, 19, 10, 20]
    graph.check_clock(stamps, 10, 20)
    for i, bad in (
        (0, 9),
        (1, 8),
        (2, 16),
        (4, 11),
        (5, 20),
        (6, 15),
        (8, 21),
        (8, True),
    ):
        corrupt = stamps.copy()
        corrupt[i] = bad
        with pytest.raises(ValueError):
            graph.check_clock(corrupt, 10, 20)


def test_reject_foreign_extents_and_distinguish_pruned_experts():
    routed = ["MUL_MAT_ID", "q4_K", 2048, 512, 8, 110, 5, 0, 2]
    assert graph.kind(routed, 110) == "full"
    assert graph.kind(routed[:5] + [2] + routed[6:], 110) == "pruned"
    for i, bad in ((1, "q8_0"), (2, 512), (5, 109), (7, 1), (8, 1)):
        meta = routed.copy()
        meta[i] = bad
        with pytest.raises(ValueError):
            graph.kind(meta, 110)
