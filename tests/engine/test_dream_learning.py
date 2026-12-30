"""CPU counterexamples for Dream. These fixtures never count as device evidence."""

from copy import deepcopy
from itertools import combinations
from math import log
from statistics import fmean

import pytest

from ironmule._experience_store import encode
from lab.portable_gpu import dream_learning as learn
from lab.portable_gpu import dream_study


def _matrix(*values):
    return [[v] * len(learn.METRICS) for v in values]


def _host(start):
    # The first metric prefers a 32-wide stripe, the second prefers 16.
    rows = _matrix(100, 95, 130, 120, 70, 75)
    for i, value in enumerate([100, 95, 70, 75, 120, 130]):
        rows[i][1] = value

    def frame(scale):
        return [[n * scale for n in row] for row in rows]

    return [[frame(i), frame(i + 1)] for i in range(start, start + 6, 2)]


def _advisory(data):
    assert data["g2"] is data["serving_authorized"] is data["causal_proof"] is False


def test_forecast_sensitivity_is_limited_to_paid_arms():
    model = learn.fit([_host(1), _host(7)])
    before = encode(model)
    first = _matrix(100, 95, 130, 120, 70, 75)
    first[1][0] = 110
    choice = learn.searches(model, first, 4)
    assert choice["dream"][0]["order"] == [0, 1, 4, 5]
    # Give the hidden stripe a 100x advantage and its packed variant a
    # catastrophic loss. The matched intervention must remain identical.
    revised = deepcopy(first)
    revised[2:4] = _matrix(1, 900000)
    updated = learn.searches(model, revised, 4)
    assert updated["dream"] == choice["dream"]
    assert updated["grid"] != choice["grid"]
    # Move the actual bottleneck. This *must* change the planned intervention.
    revised[1][:2] = [95, 110]
    revised[2] = [900000] * 8
    assert learn.searches(model, revised, 4)["dream"][0]["order"] == [0, 1, 2, 3]
    assert learn.next_test(model, dict(enumerate(revised))) is None
    assert encode(model) == before


def test_reverse_sweep_cannot_influence_any_committed_choice():
    class Records:
        def __init__(self):
            self.records = []

        def append(self, kind, value, parents):
            self.records.append((kind, encode(value), parents))
            return len(self.records)

    def simulate(test):
        logbook = Records()
        dream_study._evaluate(logbook, learn.fit([_host(1)]), 0, test, 4)
        assert [row[0] for row in logbook.records] == ["commit"] * 6 + [
            "verify"
        ] * 6 + ["result"]
        assert [row[2] for row in logbook.records[6:-1]] == [[i] for i in range(1, 7)]
        return logbook.records

    test = [_host(7), _host(13)]
    actual = simulate(test)
    test[0][0][1] = _matrix(1, 11, 23, 55, 33, 99)
    other = simulate(test)
    assert actual[:6] == other[:6]
    assert actual[6] != other[6]


@pytest.mark.parametrize("k", range(2, 7))
def test_controller_cost_and_uniform_mass_are_per_subset(k):
    first = _matrix(8, 1, 3, 5, 6, 7)
    plans = learn.searches(learn.fit([]), first, k)
    assert {
        "dream",
        "grid",
        "coordinate",
        "historical",
        "no_meta",
        "no_targeting",
        "random",
        "random_with_meta",
    } <= set(plans)
    for group in plans.values():
        for proposal in group:
            order = proposal["order"]
            p = proposal["forecast"]
            assert len(order) == len(set(order)) == k and order[0] == 0
            assert p["actions"] == sorted(order)
            assert p["choice"] in order and len(p["expected"]) == k
            _advisory(p)
    assert plans["no_meta"][0]["order"] == plans["dream"][0]["order"]
    assert plans["no_targeting"][0]["order"] == plans["grid"][0]["order"]
    subsets = [(0, *c) for c in combinations(range(1, 6), k - 1)]
    for name in ("random", "random_with_meta"):
        assert sorted(tuple(p["order"]) for p in plans[name]) == subsets
    # Winners that occur in many subsets must retain their true probability.
    costs = (9, 11, 2, 8, 4, 1)
    scores = learn.score(plans, _matrix(*costs))
    expected = fmean(log(costs[min(subset[1:])]) for subset in subsets)
    assert scores["random"]["excess_log_cost"] == pytest.approx(expected)


def test_matched_effects_and_sign_reversal():
    model = learn.fit([])
    opened = dict(enumerate(_matrix(100, 80, 110, 66)))
    reverse = dict(enumerate(_matrix(100, 120, 110, 165)))
    reverse[1][1] = 100
    pred = learn.forecast(model, opened)
    checked = learn.check(model, opened, pred, reverse)
    for data in (model, pred, checked):
        _advisory(data)
    contrasts = {(e["control"], e["treatment"]): e for e in checked["edges"]}
    assert {k: v["factor"] for k, v in contrasts.items()} == {
        (0, 1): "packed",
        (2, 3): "packed",
        (0, 2): "stripe",
        (1, 3): "stripe",
    }
    assert contrasts[0, 1]["directions"] == ["inconclusive"] * 8
    assert contrasts[0, 1]["wrong_sign"] == 7
    assert contrasts[0, 2]["directions"] == ["higher"] * 8
    assert checked["worse_than_anchor"] == list(learn.METRICS)
    assert checked["choice"] == 3 and checked["reverse_choice"] == 0
    (effect,) = checked["interactions"]
    assert effect["corners"] == [0, 1, 2, 3]
    assert effect["forward"][0] == pytest.approx(log(0.6 / 0.8))
    assert effect["reverse"][0] == pytest.approx(log(1.5 / 1.2))
    assert effect["consistent_sign"] == [False] * 8
    del opened[3], reverse[3]
    partial = learn.check(model, opened, learn.forecast(model, opened), reverse)
    assert partial["interactions"] == []


def test_roundoff_does_not_create_interactions():
    model = learn.fit([])
    # Packing halves cost on both stripes. Log differences leave a tiny residue.
    first = dict(enumerate(_matrix(10, 5, 20, 10)))
    reverse = dict(enumerate(_matrix(30, 15, 60, 30)))
    checked = learn.check(model, first, learn.forecast(model, first), reverse)
    assert checked["interactions"][0]["consistent_sign"] == [False] * 8


def test_audit_rejects_changed_first_predictions_and_unpaired_targets():
    model = learn.fit([])
    first = dict(enumerate(_matrix(10, 5)))
    second = dict(enumerate(_matrix(11, 8)))
    pred = learn.forecast(model, first)
    for changes in ({"choice": 0}, {"expected": _matrix(1, 2)}, {"g2": True}):
        with pytest.raises(ValueError):
            learn.check(model, first, pred | changes, second)
    for changed in (first, {0: second[0]}, second | {2: [7] * 8}):
        with pytest.raises(ValueError):
            learn.check(model, first, pred, changed)
    first[0][2] = 3
    with pytest.raises(ValueError):
        learn.check(model, first, pred, second)


def test_late_errors_change_weights_without_rewriting_history():
    hosts = [_host(1), _host(7), _host(13)]
    model = learn.fit(hosts)
    hosts[-1][0][1][4][3] *= 5
    corrected = learn.fit(hosts)
    assert model["rolling_errors"][0] == corrected["rolling_errors"][0]
    assert model["rolling_errors"][1] != corrected["rolling_errors"][1]
    assert model["weights"] != corrected["weights"]
    assert corrected["training_sha256"] != model["training_sha256"]


def test_training_rejects_duplicate_partial_and_impossible_sweeps():
    for value in (0, -1, True, float("inf"), float("nan")):
        bad = _host(7)
        bad[1][0][1][4] = value
        with pytest.raises(ValueError):
            learn.fit([_host(1), bad])
    with pytest.raises(ValueError):
        learn.fit([_host(1), _host(6)])
    with pytest.raises(ValueError):
        learn.fit([_host(1)[:-1]])


def test_pooled_gain_cannot_hide_a_losing_host_or_tied_baseline():
    def block(dream, grid):
        return {"dream": {"excess_log_cost": dream}, "grid": {"excess_log_cost": grid}}

    result = learn.summarize([[block(0, 0.9)], [block(0.2, 0.1)] * 3])
    assert result["overall"]["dream"]["excess_log_cost"] == pytest.approx(0.1)
    assert result["blockers"] == ["grid"]
    _advisory(result)
    assert learn.summarize([[block(0.1, 0.1)]])["blockers"] == ["grid"]


def test_budget_protects_against_repetition_and_invalid_limits(monkeypatch):
    first = _matrix(9, 8, 7, 6, 5, 4)
    model = learn.fit([])
    for budget in (True, 1, 2.5, 7):
        with pytest.raises(ValueError):
            learn.searches(model, first, budget)
    calls = []

    def stuck(model, opened):
        calls.append(len(opened))
        assert len(calls) <= 2
        return 0

    monkeypatch.setattr(learn, "next_test", stuck)
    with pytest.raises(ValueError, match="stalled"):
        learn.searches(model, first, 4)
    assert calls == [0, 1]


def test_coordinate_moves_to_packing_on_the_best_opened_stripe():
    # The best unpacked stripe is 32. The packed winner at 8 is hidden.
    first = _matrix(100, 1, 70, 2, 60, 75)
    (proposal,) = learn.searches(learn.fit([]), first, 4)["coordinate"]
    assert proposal["order"] == [0, 2, 4, 5]
    assert proposal["forecast"]["choice"] == 4


def test_partial_design_cannot_silently_change_the_random_pool():
    model = learn.fit([])
    with pytest.raises(ValueError):
        learn.searches(model, _matrix(5, 6, 8, 4, 1), 4)
