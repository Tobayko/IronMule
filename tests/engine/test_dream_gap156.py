"""Prove the minimum against exhaustive subsets, including ties and both edges."""

from itertools import combinations

import pytest

from lab.portable_gpu import dream_gap156 as gap


def test_keep_leading_interior_trailing_and_empty_intervals():
    batch = {"span_ns": 50, "events": [[1, 10, 1], [11, 1, 1], [17, 3, 7], [41, 7, 9]]}
    assert gap.gaps(batch) == [1, 5, 21, 2]
    batch["events"][1][0] = 10
    with pytest.raises(ValueError, match="overlap"):
        gap.gaps(batch)


def test_minimum_intervals_matches_all_subsets():
    for holes in ([], [7], [2, 11, 3, 8, 2], [5, 5, 5, 5], [1, 8, 3, 11, 2, 11, 1, 4]):
        for margin in range(sum(holes) + 2):
            clocks = {"q4": 100, "q5": 100 - margin, "q8_with_fixup": 10}
            proof = gap.sensitivity(clocks, holes)
            expected = next(
                (
                    k
                    for k in range(len(holes) + 1)
                    if any(sum(s) >= margin for s in combinations(holes, k))
                ),
                None,
            )
            assert proof["comparisons"]["q5"]["minimum_gaps"] == expected
            assert proof["comparisons"]["q5"]["worst_lead_ns"] == margin - sum(holes)
            assert proof["leaders"] == (["q4", "q5"] if margin == 0 else ["q4"])


def test_rivalry_not_fixed_to_one_format():
    p = gap.sensitivity({"q5": 36, "q4": 58, "q8_with_fixup": 75}, [8, 9, 10])
    assert p["leaders"] == ["q8_with_fixup"]
    assert p["comparisons"]["q4"]["minimum_gaps"] == 2
    assert p["comparisons"]["q5"]["minimum_gaps"] is None
