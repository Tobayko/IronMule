"""Audit attribution and profile coverage without running a model."""

import pytest

from lab.portable_gpu import dream_expert110_check as audit


def test_workers_partition_wall_clock_only_once():
    a, b = [10, 20, 25, 30, 50], [12, 23, 26, 34, 48]
    start, stop, parts = audit.split([a, b])
    assert (start, stop, parts.total()) == (10, 50, 40)
    assert parts == {
        "quant": 10,
        "quant_route": 3,
        "route": 3,
        "barrier": 4,
        "dot_barrier": 4,
        "dual": 14,
        "single": 2,
    }
    assert audit.split([b, a]) == (start, stop, parts)
    with pytest.raises(ValueError, match="barrier"):
        audit.split([a, [12, 23, 31, 34, 48]])


def test_pruned_final_block_has_its_own_width_and_no_matrix_credit():
    def op(i):
        start = i * 10 + 1
        return {
            "workers": [list(range(start, start + 5)) for _ in range(2)],
            "widths": [[0, 248], [110 if i < 6 else 2, 8]],
        }

    row = {"case": audit.CASES[0], "window": [1, 90], "ops": [op(i) for i in range(8)]}
    result = audit.trace(row)
    assert result["matrix_ns"] == 6 and result["routed"] == 5280
    assert result["tail_ns"]["dual"] == 2
    row["ops"][6]["widths"] = [[0, 248], [110, 8]]
    with pytest.raises(ValueError, match="width"):
        audit.trace(row)
    row["ops"][6] = op(5)
    with pytest.raises(ValueError, match="overlapping"):
        audit.trace(row)


@pytest.mark.parametrize(
    "hist",
    [
        [[0, 248], [2, 7]],
        [[0, 248], [1, 8]],
        [[0, 248], [2, 3], [2, 5]],
        [[0, 248], [True, 8]],
    ],
)
def test_partial_or_ambiguous_routes_are_invalid(hist):
    with pytest.raises(ValueError):
        audit.widths(hist, 2)
