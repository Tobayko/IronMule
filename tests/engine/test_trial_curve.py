"""Synthetic schedule tests. Only authenticated physical trials may inform a device."""

import json
from dataclasses import replace

import pytest

from ironmule import trial_curve as curve
from ironmule._experience_store import encode, sha
from ironmule.trial_evidence import Pair, Panel, Response, Study
from ironmule.trial_history import Conditions


def _hash(*args):
    return sha(encode(args))


def _study(*, timeout=False, winner=3):
    training = []
    testing = []
    for group in range(6):
        for kind in (0, 1):
            task = Conditions(
                _hash("t", group, kind),
                _hash("g", group),
                (1.0, 2 * kind - 1, 0.5, -0.5),
                780,
            )
            answers = []
            for arm in range(1, 9):
                best = 3 if group < 4 else winner
                elapsed = 70 if arm == best else 120
                pair = Pair(
                    _hash("r", kind),
                    (115, elapsed, 100, elapsed, 110, 100),
                    (400 if timeout and group >= 4 else 130,) * 6,
                )
                answers.append(
                    Response(_hash("a", arm), _hash(group, kind, arm), (pair,))
                )
            (training if group < 4 else testing).append(Panel(task, tuple(answers)))
    return Study(
        *(_hash(k) for k in ("hw", "design", "model", "parent", "spec")),
        tuple(training),
        tuple(testing),
    )


def _plan(s):
    return curve.freeze(s.history(), tuple(p.task for p in s.validation))


def test_history_groups_are_disjoint_and_unseen_feedback_stays_with_its_task():
    s = _study()
    frozen = _plan(s)
    assert frozen == _plan(_study(winner=8))
    train = frozen["training"]
    left, right = (set(train[k]["groups"]) for k in ("half_a", "half_b"))
    assert not left & right and left | right == set(train["full"]["groups"])
    assert train["full"]["trials"] == 64
    assert (
        train["half_a"]["acquisition_ns"] + train["half_b"]["acquisition_ns"]
        == train["full"]["acquisition_ns"]
        == 64 * 780
    )
    pin = sha(encode(frozen))
    report, paths = curve.evaluate(s, json.loads(encode(frozen)), pin)
    assert report["decision"] == "pause" and not report["history_helped"]
    assert report["metrics"]["fixed"]["hits"] == 4
    assert report["metrics"]["random"]["paths"] == 4 * 336
    assert report["initial_forecast"]["full"]["n"] == 32
    assert (
        report["metrics"]["cold"]["history_ns"] == 0
        and report["metrics"]["fixed"]["history_ns"] == 64 * 780
    )
    assert all(r["paths"]["full"]["choices"][0]["arm"] == 3 for r in paths)
    flipped = _study(winner=8)
    changed = replace(s, validation=(flipped.validation[0], *s.validation[1:]))
    other, alternate = curve.evaluate(changed, frozen, pin)
    assert paths[0] != alternate[0] and paths[1:] == alternate[1:]
    assert report["initial_forecast"] != other["initial_forecast"]
    assert not other["activation_allowed"] and not other["g2"]


def test_time_exhaustion_censors_search_and_charges_the_same_allowance():
    s = _study(timeout=True)
    frozen = _plan(s)
    r, paths = curve.evaluate(s, frozen, sha(encode(frozen)))
    for row in r["metrics"].values():
        assert (
            row["attempts"] == 1
            and row["hits"] == 0
            and row["timeouts"] == row["paths"]
        )
        assert (
            row["spent_ns"] == row["censored_ns"] == 2340
            and row["with_history_per_hit_ns"] is None
        )
    for task in paths:
        for path in task["paths"].values():
            (action,) = path["choices"]
            assert (
                action["timeout"] and "errors" not in action and "result" not in action
            )


def test_foreign_device_stale_forecasts_and_single_group_are_refused():
    study = _study()
    targets = tuple(p.task for p in study.validation)
    frozen = _plan(study)
    with pytest.raises(ValueError):
        curve.evaluate(
            replace(study, hardware=_hash("other")), frozen, sha(encode(frozen))
        )
    frozen["validation"][0]["forecasts"]["full"]["1"]["saving"] += 0.01
    with pytest.raises(ValueError):
        curve.evaluate(study, frozen, sha(encode(frozen)))
    with pytest.raises(ValueError):
        curve.freeze(study.history(), targets[:2])
    with pytest.raises(ValueError):
        curve.freeze(study.history(), (study.training[0].task, *targets))
    with pytest.raises(ValueError):
        curve.freeze(replace(study, training=study.training[:-2]).history(), targets)
