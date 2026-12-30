from copy import deepcopy

import pytest

from lab.portable_gpu import dream_utility_screen as screen


def test_filter_requires_distinct_affordable_sets_at_both_caps_without_outcomes():
    train = [[{"ms": ["1"] * 6} for _ in range(3)] for _ in range(4)]
    unchanged = screen.preflight(train, [0, 2, 1, 3, 4, 5])
    assert unchanged["reject_duplicate_ablation"]
    distinct = screen.preflight(train, [0, 2, 4, 3, 1, 5])
    assert not distinct["reject_duplicate_ablation"]
    assert distinct["different_sets_per_card"] == {"count": [3] * 4, "clock": [3] * 4}
    assert not any(distinct[k] for k in screen.p.plan.DENY)
    with pytest.raises(ValueError, match="training devices"):
        screen.preflight(train + deepcopy(train), screen.model.ALL)


def test_censored_difference_is_not_a_new_measurement():
    train = [[{"ms": ["1", "5", "1", "1", "1", "1"]}] * 3] * 4
    result = screen.preflight(train, [0, 1, 4, 5, 2, 3])
    assert result["different_sets_per_card"] == {"count": [3] * 4, "clock": [0] * 4}
    assert result["reject_duplicate_ablation"]
    with pytest.raises(ValueError, match="ordering"):
        screen.preflight(train, [0, 1, 4, 4, 2, 3])
