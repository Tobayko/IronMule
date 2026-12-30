"""Finite equal-budget replay. Inputs here are synthetic, never kernel evidence."""

import pytest

from lab.portable_gpu.dream_delta_search import SHAPES, compare


def panel(v):
    return {shape: [[v.copy(), v.copy()] for _ in range(3)] for shape in SHAPES}


def test_learning_is_prequential_and_cannot_see_other_methods_or_hidden_scores():
    data = panel([10, 12, 9, 11, 9, 5, 9])
    ref = compare(data)
    for blocks in data.values():
        for _, rev in blocks:
            rev[:] = [1, 2, 3, 4, 5, 6, 7]
        blocks[0][0][2] = 1  # outside Dream's first purchases
    altered = compare(data)
    for mode in ("cpu", "trials"):
        dream = ref[mode]["dream"]["choices"]
        frozen = ref[mode]["frozen"]["choices"]
        assert dream[0] == frozen[0] and frozen == [frozen[0]] * 3
        assert dream[1]["26x1"]["opened"] == [0, 5, 2, 4]
        assert dream == altered[mode]["dream"]["choices"]
        assert ref[mode]["grid"]["choices"] == altered[mode]["grid"]["choices"]
        assert ref[mode]["dream"]["curve"] != altered[mode]["dream"]["curve"]


def test_exact_random_combinations_and_ordered_budget():
    result = compare(panel([4, 4, 4, 4, 4, 4, 1]))
    for mode, n in (("trials", 20), ("cpu", 120)):
        r = result[mode]["random"]["totals"]
        assert r["cases"] == 12 * n and r["hits"] == 6 * n and r["regret_ns"] == 18 * n
        for policy in result[mode].values():
            t = policy["totals"]
            assert t["completed"] == 3 * t["cases"] and not t["timeouts"]


def test_timeout_burns_balance_and_returns_no_candidate_or_cost_to_dream():
    data = panel([4, 13, 4, 4, 4, 4, 4])
    for blocks in data.values():
        for _, rev in blocks:
            rev[1] = 1
    result = compare(data)
    random = result["cpu"]["random"]["totals"]
    assert random["cases"] == 12 * 120 and random["timeouts"] == 12 * 60
    assert random["completed"] == 12 * 240 and random["spent_ns"] == 12 * 120 * 16
    assert random["regret_ns"] == 0 and random["full_regret_ns"] == 12 * 120 * 3
    assert result["trials"]["random"]["totals"]["regret_ns"] == 12 * 20 * 3
    assert all(
        row["55x2"] == {"opened": [0], "choice": 0, "spent_ns": 16}
        for row in result["cpu"]["dream"]["choices"]
    )


def test_local_uses_paid_neighbor_and_reverse_cannot_change_selection():
    data = panel([10, 1, 7, 8, 2, 10, 10])
    data["26x2"][0][0][2] = 9
    data["26x1"][0][1][1] = 100
    r = compare(data)["cpu"]["local"]
    assert r["choices"][0]["26x1"]["choice"] == 1
    assert r["choices"][0]["26x2"]["opened"] == [0, 3, 2, 4]
    assert r["curve"][0]["regret_ns"] == 99


@pytest.mark.parametrize("bad", [0, -1, True, 1.0, None])
def test_bad_unseen_cost_is_not_silently_excluded(bad):
    data = panel([1] * 7)
    data["55x1"][2][1][-1] = bad
    with pytest.raises(ValueError):
        compare(data)
