"""A faster output selector does not imply a faster worker or better first token."""

import math
from copy import deepcopy

import pytest

from lab.portable_gpu import dream_fork_bounds as bounds
from lab.portable_gpu import dream_fork_fit as model
from lab.portable_gpu import dream_fork_review as review


def _samples(s=4, m=3, v=2):
    durations = {"S": s, "M": m, "V": v}
    return [[order, [durations[k] for k in order]] for order in model.ORDERS]


def _train():
    return [
        {
            "arm": "Q",
            "panel": panel,
            "lead": lead,
            "events": [
                [52, "P", 1, 2, []],
                [16, "S", 10, 11, _samples()],
                [5, "S", 20, 21, _samples(5, 2, 3)],
            ],
        }
        for panel, lead in model.plan.TRAIN
    ]


def test_frozen_policy_tracks_crossovers_and_abstains_outside_support():
    rows = _train()
    rows[0]["events"].append([7, "S", 25, 26, _samples()])
    fit = model.fit(rows)
    assert fit["policy"] == {"16": "V", "5": "M"}
    assert model.choose("D", 7, fit) == model.choose("D", 11, fit) == "S"
    assert fit["ratios"]["16"]["V"] == pytest.approx(math.log(0.5))
    assert all(not fit[k] for k in model.plan.p.plan.DENY)
    with pytest.raises(ValueError):
        model.choose("D", 5, None)
    with pytest.raises(ValueError):
        model.choose("wrong", 5, fit)
    rows[0]["panel"] = 2
    with pytest.raises(ValueError):
        model.fit(rows)


@pytest.mark.parametrize(
    "damage", ["treatment", "subset", "copy", "time", "order", "bool", "repeat"]
)
def test_training_rejects_missing_or_tainted_evidence(damage):
    rows = _train()
    samples = rows[0]["events"][1][-1]
    if damage == "treatment":
        rows[1]["arm"] = "D"
    if damage == "subset":
        samples.pop()
    if damage == "copy":
        samples[2] = deepcopy(samples[1])
    if damage == "time":
        samples[0][1][0] = -3
    if damage == "order":
        rows.reverse()
    if damage == "bool":
        samples[0][1][0] = True
    if damage == "repeat":
        rows.append(rows[-1])
    with pytest.raises(ValueError):
        model.fit(rows)


def test_fixed_and_uniform_regret_include_every_method():
    fit = model.fit(_train())
    fit["fixed"] = "S"
    record = _train()[0]
    score = review.score(fit, record)
    assert score["dream"] == score["mae"] == 0
    assert score["fixed"] == score["grid"] > score["uniform"] > 0
    assert score["uniform"] == pytest.approx(
        (math.log(4 / 2) + math.log(3 / 2) + math.log(5 / 2) + math.log(3 / 2)) / 6
    )
    record["events"][1][4] = _samples(7, 7, 7)
    assert review.score(fit, record)["mae"] > 0
    assert model.choose("D", 16, fit) == "V"


def test_identical_executions_collapse_and_clocks_cannot_change_identity():
    data = {
        "arm": "V",
        "wave": {"route": ["native_digest"]},
        "events": [[5, "V", 19, 25, []]],
    }
    other = deepcopy(data)
    other["arm"] = "D"
    other["events"][0][2:4] = [120, 180]
    assert bounds.execution(data) == bounds.execution(other)
    other["events"][0][1] = "M"
    assert bounds.execution(data) != bounds.execution(other)


def test_optimistic_bound_only_removes_eligible_read_time():
    record = {
        "events": [[52, "P", 3, 24, []], [16, "S", 90, 100, []]],
        "wave": {"calls": [[0, 1, 25], [0, 30, 110]]},
    }
    result = bounds.budget(record, 120)
    assert result == {
        "start": 30,
        "to_decode_return": 60,
        "selection": 10,
        "other": 20,
        "rate_ceiling_gain": pytest.approx(10 / 110),
    }
    for index, value in ((1, "V"), (2, 20), (3, 113), (4, [1])):
        damaged = deepcopy(record)
        damaged["events"][1][index] = value
        with pytest.raises(ValueError):
            bounds.budget(damaged, 120)


def _metrics(end):
    return {
        "latest_end": end,
        "tps": 47 / end,
        "tokens": 47,
        "jobs": {t.key: {"first": 50, "end": end} for t in model.plan.tasks(0)},
    }


def test_control_boundary_must_match_first_actual_dynamic_change():
    stock = {"events": [[16, "S", 64, 65, []], [5, "S", 90, 91, []]]}
    dynamic = {"events": [[16, "S", 62, 63, []], [5, "V", 80, 87, []]]}
    result = review.contrast(dynamic, stock, _metrics(99), _metrics(100))
    assert result["total_delta"] == result["long_delta"] == -1
    assert result["pre_delta"] == -10 and result["after_delta"] == 9
    assert result["masked"] and result["no_loss"]
    same = review.contrast(stock, stock, _metrics(99), _metrics(100))
    assert same["pre_delta"] is same["after_delta"] is None and not same["masked"]
