"""Exclude validation labels, unbalanced cost and one-sided progress claims."""

from collections import Counter
from itertools import product

import pytest

from ironmule._experience_store import sha
from ironmule.trial_policy import Trial
from lab.portable_gpu import dream_slab_curve as curve


def test_prefixes_are_nested_and_every_width_is_charged_equally():
    assert len(curve.catalogue()) == 25
    for pos in range(8):
        previous = set()
        for count in curve.COUNTS:
            current = set(curve.prefix(pos, count))
            assert previous < current <= set(curve.contest.TRAIN)
            assert len(current) == count
            previous = current
    for count in curve.COUNTS:
        hist = Counter(i for j in range(8) for i in curve.prefix(j, count))
        assert hist == dict.fromkeys(curve.contest.TRAIN, count)
    for position, count in [(-1, 4), (True, 2), (4, 7), (0, 8.0)]:
        with pytest.raises(ValueError):
            curve.prefix(position, count)


def test_sealed_choices_do_not_depend_on_omitted_training_responses():
    trial = Trial(0.1, 0.04, True, 1003)
    table = dict.fromkeys(product(range(8), range(2), range(1, 9)), trial)
    hardware, design = sha(b"hardware"), sha(b"design")
    indices = curve.prefix(0, 2)
    models, plan = curve.train(table, indices, hardware, design)
    alternate = table | {(1, 0, 1): Trial(0.98, 0.85, True, 11)}
    assert curve.train(alternate, indices, hardware, design)[1] == plan
    assert plan["acquisition_ns"] == 32 * trial.elapsed
    assert (
        curve.train(alternate, curve.prefix(0, 8), hardware, design)[1]["bank"]
        != curve.train(table, curve.prefix(0, 8), hardware, design)[1]["bank"]
    )
    with pytest.raises(ValueError, match="leaked"):
        curve.train(table | {(8, 0, 1): trial}, indices, hardware, design)
    held = dict.fromkeys(product(range(8, 16), range(2), range(1, 9)), trial)
    row = curve.measure(models, plan, held, hardware, design)
    assert curve.stats(row, "fixed")["censored_ns"] == 1003
    with pytest.raises(ValueError, match="incomplete"):
        curve.stats(row[:-1], "fixed")
    plan["first"][1]["actions"]["ridge"]["arm"] = 0
    with pytest.raises(ValueError):
        curve.measure(models, plan, held, hardware, design)


def test_a_better_mean_cannot_hide_a_lost_shape_or_more_waiting():
    row = {"strict_regret": 0.1, "hit_rate": 0.5, "censored_ns": 90}
    before = row | {"shape": [row, row]}
    after = before | {"strict_regret": 0.075}
    assert curve.compare(before, after)["better"]
    assert not curve.compare(before, after | {"censored_ns": 91})["better"]
    for change in ({"hit_rate": 0.1}, {"strict_regret": 0.11}):
        adverse = after | {"shape": [row | change, row]}
        assert not curve.compare(before, adverse)["better"]
