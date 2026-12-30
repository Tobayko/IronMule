"""Synthetic training cards only. No test-set timing is an input to ranking."""

import json
from copy import deepcopy
from itertools import combinations

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_rank as rank


def _frame(scale, packed):
    return [
        [scale * x] * len(rank.learn.METRICS) for x in (100, packed, 100, 100, 100, 100)
    ]


def _training():
    # Packed looks bad forward, then wins on every repeated card. Give
    # every sweep a distinct duration while keeping identical ratios.
    return [
        [[_frame(i + 1, 300), _frame(i + 20, 95)] for i in range(base, base + 3)]
        for base in range(0, 12, 3)
    ]


def test_nested_fits_and_priors_exclude_each_whole_validation_device(monkeypatch):
    cohort = _training()
    # Check actual arguments to each fit, not just its published hash.
    calls = []

    def record(fn, name):
        def wrapper(pool):
            calls.append((name, sha(encode(pool))))
            return fn(pool)

        return wrapper

    monkeypatch.setattr(rank.learn, "fit", record(rank.learn.fit, "prior"))
    monkeypatch.setattr(rank, "_ridge", record(rank._ridge, "direct"))
    model = rank._fit(cohort)
    expected = []
    for i, fold in enumerate(model["report"]["outer_folds"]):
        train = cohort[:i] + cohort[i + 1 :]
        for j, inner in enumerate(fold["inner"]):
            pin = sha(encode(train[:j] + train[j + 1 :]))
            assert inner["training_sha256"] == pin
            expected.extend([("prior", pin), ("direct", pin)])
        pin = sha(encode(train))
        assert fold["training_sha256"] == pin
        expected.extend([("prior", pin), ("direct", pin)])
    pin = sha(encode(cohort))
    assert calls == expected + [("prior", pin), ("direct", pin)]


def test_held_reverse_changes_only_its_score_within_the_outer_fold():
    cohort = _training()
    old = rank._fit(cohort)["report"]
    for first, reverse in cohort[0]:
        reverse[1] = [val * 2 for val in reverse[1]]
    new = rank._fit(cohort)["report"]
    a, b = old["outer_folds"][0], new["outer_folds"][0]
    for key in ("training_sha256", "inner", "inner_choice", "plans"):
        assert a[key] == b[key]
    assert b["selected"]["mean_excess"] > a["selected"]["mean_excess"]
    assert old["choice"] == "challenger" and new["choice"] == "incumbent"
    assert new["refit_gate"] is False


def test_deterministic_commit_and_neither_method_can_choose_an_unpaid_arm(monkeypatch):
    data = _training()
    with pytest.raises(ValueError, match="changed training split"):
        rank.fit(data)
    monkeypatch.setattr(rank, "TRAINING", sha(encode(data)))
    model = rank.fit(data)
    before = encode(model)
    assert before == encode(rank.fit(deepcopy(data)))
    assert model["incumbent"] == rank.learn.fit(data)
    assert model["report"]["choice"] == "challenger"
    assert all(model["report"][key] is model[key] is False for key in rank.DENY)
    restored = json.loads(before)
    first = data[0][0][0]
    for k in range(6):
        for ids in combinations(range(1, 6), k):
            opened = rank.learn._open(first, (0, *ids))
            base = rank.learn.forecast(model["incumbent"], opened)["choice"]
            proposed = rank.challenger(model, opened)
            selected = rank.choose(restored, opened)
            assert all(i in opened for i in (base, proposed, selected))
            if ids in ((1, 2, 3), (1, 4, 5)):
                assert base == 0 and selected == proposed == 1
            else:
                assert selected == base
    assert encode(restored) == before
    restored["report"]["choice"] = "incumbent"
    with pytest.raises(ValueError, match="changed ranking model"):
        rank.choose(restored, {0: first[0]})


def test_closed_settings_and_validation_labels_cannot_reorder_acquisition():
    training = _training()
    model = rank._fit(training)
    first = training[0][0][0]
    expected = rank.learn.searches(model["incumbent"], first, 4)["dream"][0]
    result = rank._commit(model["incumbent"], model["ridge"], first)
    assert result["order"] == expected["order"]
    assert result["incumbent"] == expected["forecast"]["choice"]
    # Replacing every unobserved timing with a poison object must be safe.
    paid = [row if i in result["order"] else object() for i, row in enumerate(first)]
    assert rank._commit(model["incumbent"], model["ridge"], paid) == result


def test_ranker_requires_replication_and_rejects_any_device_regression():
    def row(cost, violations=0):
        return {
            "incumbent": {"mean_excess": 1.0, "above_anchor": 0},
            "challenger": {"mean_excess": cost, "above_anchor": violations},
        }

    assert not rank._gate([row(0.0), row(1.0), row(1.0)], "challenger")
    assert rank._gate([row(0.0), row(0.9), row(1.0)], "challenger")
    assert not rank._gate([row(0.0), row(0.9), row(1.0 + 1e-14)], "challenger")
    assert not rank._gate([row(0.0), row(0.9), row(0.9, 1)], "challenger")


def test_guard_against_duplicate_or_malformed_sweeps_and_stalled_search(monkeypatch):
    cohort = _training()
    with pytest.raises(ValueError, match="mirrored"):
        rank._fit(cohort + [cohort[0]])
    with pytest.raises(ValueError, match="insufficient ranking"):
        rank._fit(cohort[:3])
    monkeypatch.setattr(rank.learn, "next_test", lambda *_: 0)
    with pytest.raises(ValueError, match="invalid search path"):
        rank._fit(cohort)
