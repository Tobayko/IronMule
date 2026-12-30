"""Small adversarial examples. They carry no performance or service authority."""

from copy import deepcopy
from math import log

import pytest

from ironmule._experience_store import encode
from lab.portable_gpu import dream_utility_memory as memory
from lab.portable_gpu import dream_utility_model as model
from lab.portable_gpu import dream_utility_review as review


def block(j):
    def panel(scale):
        return [[float((scale + 1) * (i + 1))] * 8 for i in model.ALL]

    return {
        "first": panel(2 * j),
        "reverse": panel(2 * j + 1),
        "ms": ["1"] * 6,
        "open": [20.0] * 8,
        "close": [21.0] * 8,
    }


def cards():
    return [[block(3 * i + j) for j in range(3)] for i in range(4)]


def test_stronger_control_and_hidden_repeat_can_each_reverse_apparent_win():
    b = block(0)
    b["first"] = [[9.0] * 8 for _ in model.ALL]
    b["reverse"] = deepcopy(b["first"])
    b["open"] = [10.0] * 8
    b["close"][2] = 8.0
    b["reverse"][1][4] = 11.0
    b["reverse"][2][4] = 12.0
    loss = model.truth(b)
    assert loss[0] == loss[1] == log(9 / 8)
    assert loss[2] == log(12 / 10)
    p = {"pick": 0, "seen": [0], "raw": log(0.9)}
    assert review.diagnose(p, b, loss)["false_clear"]
    b["close"][2] = 10.0
    assert model.truth(b)[0] < 0 < model.truth(b)[1]


def test_acquisition_does_not_open_an_incomplete_arm_or_pay_for_a_cheaper_later_one():
    class Trap:
        def __getitem__(self, key):
            assert key == 0
            return [1.0] * 8

    for extra in ("3.000000000000000000000000000001", "8"):
        opened, stop = model.acquire(
            model.ALL, None, Trap(), ["1", extra, ".1"], "clock"
        )
        assert list(opened) == [0] and stop == 1
    assert (
        model.acquire(model.ALL, None, block(0)["first"], ["1", "3"], "clock")[1]
        is None
    )
    with pytest.raises(ValueError, match="repeated"):
        model.acquire((0, 0), None, Trap(), ["1"], "count")


@pytest.mark.parametrize(
    "damage", ["duplicate", "cost", "negative", "nan", "host", "extra"]
)
def test_corrupt_or_overlapping_panels_stop_before_fit(damage):
    rows = cards()
    b = rows[-1][-1]
    if damage == "duplicate":
        b["reverse"] = deepcopy(rows[0][0]["first"])
    if damage == "cost":
        b["ms"][4] = "NaN"
    if damage == "negative":
        b["close"][1] = -1
    if damage == "nan":
        b["reverse"][1][0] = float("nan")
    if damage == "host":
        rows += rows[:1]
    if damage == "extra":
        b["verdict"] = "passed"
    with pytest.raises(ValueError):
        model.train(rows)


def test_all_policies_commit_before_bracket_close_and_reverse_even_for_late_transfer():
    fit = model.train(cards())
    before = encode(fit)
    held = [block(i) for i in range(13, 25)]
    a = review.review(fit, held, "clock")
    for b in held:
        b["close"] = [0.4] * 8
        b["reverse"][0][4] = 99999.0
    other = review.review(fit, held, "clock")
    assert a["commitment"] == other["commitment"] and a["blocks"] != other["blocks"]
    assert before == encode(fit)


def test_closed_form_meta_uses_only_excluded_card_predictions(monkeypatch):
    train = cards()
    observed = []
    original = model._fit

    def capture(fold):
        observed.append([train.index(c) for c in fold])
        return original(fold)

    monkeypatch.setattr(model, "_fit", capture)
    fit = model.train(train)
    assert observed == [[j for j in range(4) if j != i] for i in range(4)] + [
        list(range(4))
    ]
    assert 0 <= fit["weight"] <= 1 and sorted(fit["order"]) == list(model.ALL)


def test_distinguish_omission_from_ranking_without_recommending_an_unpaid_arm():
    p = {"pick": 1, "seen": [0, 1], "raw": 0, "forecast": 2, "censored": 2}
    risk = [1.0, 2.0, -1.0, 3.0, 1.0, 3.0]
    r = review.score([p], risk)
    assert (r["coverage"], r["rank"], r["regret"]) == (2.0, 1.0, 3.0)
    with pytest.raises(ValueError, match="unpaid"):
        review.score([dict(p, pick=2)], risk)


def test_pooled_gain_cannot_override_a_single_failed_budget_or_grant_authority():
    budgets = {
        cap: {"checks": {"each_device": True, "ranking": True}, "diagnoses": []}
        for cap in model.BUDGETS
    }
    budgets["clock"]["checks"]["each_device"] = False
    r = {"budgets": budgets, "diagnostic_followup_only": False}
    decision = memory.lesson(r)
    assert decision["retire"] and not any(decision[k] for k in memory.p.plan.DENY)
    with pytest.raises(ValueError, match="inconsistent"):
        memory.lesson(dict(r, diagnostic_followup_only=True))
    with pytest.raises(ValueError, match="different evidence"):
        memory.analyze({"data.json": encode(r)})
