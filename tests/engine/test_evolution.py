"""Strict, synthetic search invariants. None of these timings are benchmark results."""
import copy

import pytest

from ironmule import evolution
from lab.portable_gpu import watcher_learning


def trace(champion, trials=(), *, fastest_tile=32):
    screen = evolution.start(champion, trials)
    while (plan := evolution.next_plan(screen)) is not None:
        rate = 1 - .1 * (plan["tile"] == fastest_tile) - .07 * (plan["stripe"] == 8)
        row = {"plan": plan}
        if plan["rows"] == 4:
            row["error"] = "TimeoutError"
        else:
            row["sample"] = {"prefill": [100. * rate] * 10, "decode": [10. * rate] * 10,
                                 "pairs": 36, "compact": 912, "fallback": 0, "digest": ("b" if plan["packed"] else "a") * 64}
            if plan["packed"]:
                row["sample"]["decode"] = [.01] * 10
        screen["rows"].append(row)
    return screen


def test_counterfactual_speeds_drive_new_combinations_and_survive_replay():
    parent = {"shape": [256, 64], "binary": "champion"}
    one, two = trace(parent), trace(parent, fastest_tile=64)
    assert len(one["rows"]) == len(two["rows"]) == 20
    assert one["rows"][14]["plan"] != two["rows"][14]["plan"]
    for screen, tile in [(one, 32), (two, 64)]:
        plan = evolution.winner(screen)
        assert plan["tile"] == tile and plan["stripe"] == 8 and plan["packed"] == 0
        evolution.validate_screen(screen, plan, parent)
        for row in screen["rows"][14:]:
            assert not row["plan"]["packed"] and row["plan"]["rows"] != 4
        later = trace(dict(parent, strategy=plan), [{"strategy": plan}])
        assert later["rows"][0]["plan"] == plan and evolution.winner(later) != plan
        veto = trace(parent, [{"strategy": plan}])
        assert evolution.winner(veto) != plan


@pytest.mark.parametrize("defect", ["parent", "order", "incomplete", "fallback", "typed", "choice", "latency"])
def test_unreplayable_nomination_is_rejected(defect):
    parent = {"shape": [256, 64], "binary": "frozen"}
    screen = trace(parent)
    plan = copy.deepcopy(evolution.winner(screen))
    rows = screen["rows"]
    if defect == "parent":
        parent["binary"] = "stale"
    elif defect == "order":
        rows[1], rows[2] = rows[2], rows[1]
    elif defect == "incomplete":
        rows.pop()
    elif defect == "fallback":
        rows[0]["sample"]["fallback"] = 1
    elif defect == "typed":
        plan["packed"] = False
    elif defect == "choice":
        plan = rows[1]["plan"]
    elif defect == "latency":
        rows[1]["sample"]["decode"][3] = float("nan")
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, plan, parent)


def test_plateau_counts_distinct_strategies_for_one_reduction():
    obs = {"shape": [256, 64], "champion": "parent", "status": "veto", "control_spread": .01, "performance_regression": True}
    rows = [dict(obs, at_ns=i, strategy=str(i) * 64) for i in range(1, 4)]
    assert watcher_learning.plateau(rows, "parent", now_ns=5)["blocked"]
    assert not watcher_learning.plateau(rows, "new", now_ns=5)["blocked"]
    assert not watcher_learning.plateau([rows[0]] * 3, "parent", now_ns=5)["blocked"]
