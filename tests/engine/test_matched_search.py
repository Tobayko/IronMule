"""Adversarial closed-panel experiments. No hardware evidence."""

from dataclasses import replace
from itertools import permutations

import pytest

from ironmule import matched_search as search
from ironmule.trial_transfer import Case


def _side(n, hit=-1):
    return tuple(
        search.Experiment(
            Case(
                f"k{n}a{i}",
                format(10 * n + i, "064x"),
                (i // 5, i % 5),
                (1, int(i // 5), int(i % 2), int(i % 5 == 1), n),
                (150, 140),
                (122, 122) if i == hit else (145 + i, 145 + i),
                i == hit,
                100 + i,
            ),
            f"p{n}x{i // 2}",
            1000 + i // 2,
            (i // 5, i % 5 // 2, i % 2),
            ((103, 101, 96), (908, 908, 908 if i == hit else 927)),
        )
        for i in range(10)
    )


def test_order_independent_payment_and_exact_random_search():
    first, second = _side(0, 6), _side(1, 8)
    result = search.compare({"axis": (first, second)})
    assert result["unique_preparations"] == 10
    assert result["unique_worker_ns"] == 2 * (
        sum(range(100, 110)) + sum(range(1000, 1005))
    )
    assert result["budget_ns"] == 109 + 107 + 105 + 1004 + 1003 + 1002
    for fold, hit in zip(result["axes"]["axis"], [8, 6], strict=True):
        scores = fold["scores"]
        assert scores["grid"]["only_charges_ns"] == [1100, 101, 1103]
        assert scores["fixed"]["attempts"] == 1
        assert scores["fixed"]["hit_fraction"] == 0
        assert scores["random"]["traces"] == 720
        assert scores["random"]["hit_fraction"] == 3 / 10
        expected = 0
        for seq in permutations(range(10), 3):
            used = seq[: seq.index(hit) + 1] if hit in seq else seq
            expected += sum(100 + i for i in used) + sum(
                1000 + i for i in {v // 2 for v in used}
            )
        assert scores["random"]["charged_ns"] == expected / 720
        assert all(m["charged_ns"] <= result["budget_ns"] for m in scores.values())
        assert fold["forecasts"]["5"]["training_ns"] == sum(range(100, 105)) + 3003
        assert scores["partial"]["prior_ns"] == fold["forecasts"]["5"]["training_ns"]
        assert scores["cold"]["prior_ns"] == 0
        assert scores["fixed"]["prior_ns"] == scores["full"]["prior_ns"]


def test_revealing_different_time_or_control_in_withheld_data_does_not_change_choices():
    bank, test = _side(0, 5), _side(1)
    original = search.compare({"layout": (bank, test)})["axes"]["layout"][0]
    changed = tuple(
        replace(
            x,
            primary=replace(x.primary, worker_ns=1200, observed=(125, 125), clear=True),
            metrics=((200, 300, 99), (102, 100, 100)),
            prep_ns=3000,
        )
        for x in test
    )
    altered = search.compare({"layout": (bank, changed)})["axes"]["layout"][0]
    for k in ("fixed", "cold", "partial", "full", "grid", "local"):
        assert (
            original["scores"][k]["only_order"][0]
            == altered["scores"][k]["only_order"][0]
        )
        assert altered["scores"][k]["attempts"] == 1
    for n in ("0", "5", "10"):
        v, w = original["forecasts"][n], altered["forecasts"][n]
        assert v["model"] == w["model"]
        assert [x["forecast"] for x in v["items"]] == [
            x["forecast"] for x in w["items"]
        ]
        for j, k in zip(v["auxiliary"], w["auxiliary"], strict=True):
            assert [x["forecast"] for x in j["items"]] == [
                x["forecast"] for x in k["items"]
            ]
            assert j["mae"] != k["mae"]


def test_unqualified_panels_force_a_pause_and_not_an_instant_hit():
    r = search.compare({"layout": (_side(0), _side(1))})
    assert r["pause_without_hit"] and not r["within_panel_advantage"]
    for fold in r["axes"]["layout"]:
        for v in fold["scores"].values():
            assert v["charged_ns"] > 0 and v["first_hit_ns_given_hit"] is None
            assert v["worker_ns_per_hit"] is None and not v["hit_fraction"]
    assert not r["g2"] and not r["policy_promoted"]
    assert r["usd_per_qualified_gain"] is r["time_to_service_gain"] is None


def test_alias_leakage_changed_controls_and_inconsistent_costs_are_rejected():
    a, b = _side(0, 0), _side(1)
    for row in (
        replace(b[0], primary=replace(b[0].primary, program=a[2].primary.program)),
        replace(b[0], preparation=a[0].preparation),
        replace(b[0], prep_ns=999),
        replace(b[0], preparation="new"),
        b[1],
        replace(b[0], coordinates=(0, 0, 9)),
    ):
        with pytest.raises(ValueError):
            search.compare({"axis": (a, (row, *b[1:]))})
    with pytest.raises(ValueError):
        search.compare({"x": (a, b), "y": (a, _side(1, 5))})
    for change in (
        {"metrics": ((101, 99, 100),)},
        {"metrics": ((True, 1, 1),)},
        {"prep_ns": False},
        {"metrics": ()},
        {"primary": replace(a[0].primary, observed=(122, 121))},
    ):
        with pytest.raises(ValueError):
            replace(a[0], **change)
