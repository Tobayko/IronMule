"""Prove complete and injective writes independently of the chosen issue order."""

from itertools import permutations

import pytest

from ironmule import expert_issue_order as plan
from lab.portable_gpu import dream_tensor615_order as study


def test_all_legal_orders_same_plan_all_tails_and_endpoints():
    assert len(set(plan.schedules())) == 4
    for w in (2, 4):
        for live in (1, 2):
            ref = plan.footprint(w, live, plan.BASE)
            assert ref.count(None) == (w - live) * 18 and len(ref) == 1024 + 18 * w
            for order in permutations(range(5)):
                assert plan.footprint(w, live, order) == ref
    for a in study.arms():
        proof = study.proof(a)
        assert proof["transfers"] == 1024 + a.src.width * 18
        assert a.schedule.index(4) in (1, 4) and a.schedule.index(0) in (0, 3, 4)
        assert a.schedule not in (plan.BASE,) and proof["eligible"] is False


def test_bad_producers_and_collisions_are_refused():
    for order in plan.schedules():
        for i in range(5):
            for value in (bool(order[i]), order[(i + 1) % 5], -1, 5):
                with pytest.raises(ValueError):
                    plan.check((*order[:i], value, *order[i + 1 :]))
        for w in (2, 4):
            for part in order:
                for tid in (0, 18 * w - 1 if part == 4 else 255):
                    for step in (1, -1):
                        with pytest.raises(ValueError):
                            plan.footprint(w, 2, order, fault=(part, tid, step))
