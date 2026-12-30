"""Verify the repeated-pair label, cold start and cost controls on tiny traces."""

from dataclasses import replace

import pytest

from ironmule import trial_repeats as replay
from ironmule._experience_store import encode, sha
from ironmule.trial_evidence import Pair
from ironmule.trial_history import Conditions, History


def _id(*keys):
    return sha(encode(keys))


def _pair(values):
    return Pair(_id("parent"), tuple(values), tuple(x + 3 for x in values))


def _record(key, arm):
    v = 90 - (key + arm) % 8
    return replay.Repeats(
        _id("program", arm),
        _id("witness", key, arm),
        True,
        tuple(_pair((100, v, 101, v, 102, 100)) for _ in range(3)),
    )


def _panel(key):
    task = Conditions(_id(key), _id("group", key), (1, key / 10, -1, 1), 2200)
    return replay.Panel(task, tuple(_record(key, j) for j in range(8)))


def test_only_a_complete_unanimous_replication_counts():
    row = _record(0, 0)
    label = row.label()
    assert label.success and label.saving == label.worst == 0.1
    assert label.elapsed == 3 * (100 + 90 + 101 + 90 + 102 + 100 + 18)
    bad = _pair((100, 90, 101, 100, 102, 100))
    loss = replace(row, pairs=(*row.pairs[:2], bad)).label()
    assert not loss.success and loss.saving == 0.1 and loss.worst == 0
    assert not replace(row, executed=False).label().success
    with pytest.raises(ValueError):
        replace(row, pairs=row.pairs[:2])
    with pytest.raises(ValueError):
        replace(row, pairs=(replace(bad, reference=_id("new")), *row.pairs[:2]))


def test_exact_floor_and_spread_are_separate():
    row = _record(1, 1)
    edge = _pair((100, 96, 101, 96, 102, 100))
    assert replace(row, pairs=(edge,) * 3).label().success
    for v in [
        (100, 97, 101, 97, 102, 100),
        (100, 96, 104, 96, 102, 100),
        (100, 96, 101, 96, 104, 100),
    ]:
        assert not replace(row, pairs=(_pair(v),) * 3).label().success


def test_learning_cannot_use_the_same_task_or_a_foreign_policy():
    training = tuple(map(_panel, range(4)))
    hardware, design = _id("cpu"), _id("code")
    h = replay.history(training, hardware=hardware, design=design)
    blob = h.dump()
    other = replay.history(
        tuple(replace(p, responses=p.responses[::-1]) for p in training),
        hardware=hardware,
        design=design,
    )
    assert h.design != other.design
    for machine, rule in ((_id("other"), h.design), (hardware, other.design)):
        with pytest.raises(ValueError):
            History.restore(blob, expected=sha(blob), hardware=machine, design=rule)
    with pytest.raises(ValueError):
        replay.curve.freeze(h, tuple(p.task for p in training))
    with pytest.raises(ValueError):
        replay.history((*training, training[0]), hardware=hardware, design=design)


def test_replay_charges_all_eighteen_calls_and_obeys_the_frozen_choices():
    training = tuple(map(_panel, range(4)))
    validation = tuple(map(_panel, range(4, 8)))
    args = {"hardware": _id("cpu"), "design": _id("fixed")}
    h = replay.history(training, **args)
    plan = replay.curve.freeze(h, tuple(p.task for p in validation))
    report, paths = replay.assess(
        training, validation, plan=plan, expected=sha(encode(plan)), **args
    )
    assert (
        not report["activation_allowed"]
        and not report["hardware_transfer"]
        and not report["g2"]
    )
    assert report["methods"]["random"]["paths"] == 4 * 336
    assert report["methods"]["fixed"]["attempts"] == 1
    for task, history in zip(validation, paths, strict=True):
        for trace in history["paths"].values():
            actions = trace["choices"]
            assert (
                len(actions) <= 3
                and trace["cap_ns"] == 6600
                and trace["spent_ns"] <= 6600
            )
            assert all(not x.get("timeout") for x in actions)
            assert trace["spent_ns"] == sum(
                task.responses[x["arm"] - 1].cost for x in actions
            )
    plan["validation"][1]["cap"] += 1
    with pytest.raises(ValueError):
        replay.assess(
            training, validation, plan=plan, expected=sha(encode(plan)), **args
        )
