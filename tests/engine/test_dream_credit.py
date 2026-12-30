"""Intervention scope, two-sided controls, leakage and equal-query regressions."""

from __future__ import annotations

import math
from copy import deepcopy

import pytest

from ironmule import ttft_credit as credit
from ironmule._experience_store import encode
from lab.portable_gpu import dream_credit_race as race
from lab.portable_gpu import generation_history as journal


def _mixed():
    def arm(name):
        marks = [0] * 16 + [1, 1] if name == "B" else []
        rows = [
            [f"{i:064x}", p, 3, 100.0, 200.0]
            for i, p in enumerate([30] * 16 + [55, 26])
        ]
        return {"arm": name, "marks": marks, "rows": rows}

    return [
        {"seed": seed, "arms": [arm(name) for name in order.split(",")]}
        for seed, order in zip((44021, 44117), credit.ORDERS, strict=True)
    ]


def test_last_wave_has_no_credit_for_completed_requests_or_ties():
    periods = _mixed()
    a, b, aa = periods[0]["arms"]
    aa["rows"][2][3:] = [180.0, 500.0]
    b["rows"][0][3:] = [105.0, 250.0]
    b["rows"][-1][3:] = [190.0, 320.0]
    one, two = credit.diagnose(periods)["orders"]
    assert one["blocked"] == {"ttft_ms": True, "latency_ms": True, "output_tps": False}
    assert one["early"]["ttft_ms"] == {"better": 1, "tie": 29, "worse": 2}
    assert one["end_delta_ms"] == {"A": [50.0, 120.0], "AA": [-250.0, 120.0]}
    assert not any(two["blocked"].values())
    assert two["early"]["latency_ms"]["tie"] == 32
    b["rows"][0][-1] = 400.0
    assert not credit.diagnose(periods)["orders"][0]["blocked"]["output_tps"]
    b["rows"][0][-1] = 401.0
    assert credit.diagnose(periods)["orders"][0]["blocked"]["output_tps"]


def test_earlier_counter_or_missing_activation_forces_abstention_across_both_orders():
    for index in (15, 16):
        periods = _mixed()
        periods[1]["arms"][0]["marks"][index] = int(index == 15)
        result = credit.diagnose(periods)
        assert (
            not result["confirmed_late"]
            and not result["orders"]
            and not result["causal_proof"]
        )


@pytest.mark.parametrize(
    "bad",
    [
        "seed",
        "order",
        "key",
        "pair",
        "answer",
        "nonfinite",
        "boolean",
        "control",
        "missing",
    ],
)
def test_changed_workload_or_unverifiable_counters_cannot_teach(bad):
    periods = _mixed()
    a, b, aa = periods[0]["arms"]
    if bad == "seed":
        periods[1]["seed"] = 44021
    if bad == "order":
        periods[1]["arms"].reverse()
    if bad == "key":
        b["rows"][0][0] = b["rows"][1][0]
    if bad == "pair":
        aa["rows"][-1][1] = 25
    if bad == "answer":
        a["rows"][0][2] = False
    if bad == "nonfinite":
        aa["rows"][0][4] = math.inf
    if bad == "boolean":
        b["marks"][-1] = True
    if bad == "control":
        a["marks"] = [0] * 18
    if bad == "missing":
        periods.pop()
    with pytest.raises(ValueError):
        credit.diagnose(periods)


def test_timing_annotation_requires_exact_runtime_and_verified_data():
    assert journal.timing_credit({}, {"scope": {}}) == {}
    runtime = {
        "live_credit": credit.VERSION,
        "profile_live": {},
        "short_wave": "short-first-v1",
    }
    base = {"runtime": runtime}
    assert journal.timing_credit(base, {"scope": base}) == {}
    bad = {"scope": {"runtime": {**runtime, "short_wave": "other"}, "strategy": {}}}
    with pytest.raises(ValueError, match="protocol"):
        journal.timing_credit(base, bad)
    with pytest.raises(ValueError, match="archive"):
        journal.timing_credit(base, {"scope": {**base, "strategy": {}}})


def test_entire_outer_device_and_all_its_parents_are_unavailable_to_fit():
    parents, groups = race.inputs()
    rows = parents + [trial for _, trials in groups["main"] for trial in trials]
    held = next(d for d, kind, _, _ in parents if kind == "passed")
    assert {t for d, t, _, _ in rows if d == held} >= {"passed", "search"}
    fit = race.train(rows, held)
    poison = [
        (d, t, (math.nan,) * 6, math.inf) if d == held else (d, t, x, y)
        for d, t, x, y in rows
    ]
    assert encode(race.train(poison, held)) == encode(fit)
    assert fit["chosen"] == min(fit["inner"], key=fit["inner"].get)
    assert fit["parent_counts"]["passed"] < 17
    with pytest.raises(ValueError, match="independent"):
        race.train([r for r in rows if r[0] == held], held)


def test_increasing_budget_only_extends_precommitted_prefix():
    first = [(v,) * 6 for v in (0.2, 0.1, 0.3)]
    fit = {"models": {"all": [0.0] * 8}, "chosen": "all"}
    menu = race.nominate(fit, first)
    original = deepcopy(menu)
    a = race.score(menu, first, [0.28, 0.6, 0.35])
    b = race.score(menu, first, [0.3, 0.2, 0.9])
    assert original == menu and a["orders"] == b["orders"]
    assert a["orders"]["halving"] == [1, 0, 2]
    assert a["regret"]["random"] == pytest.approx([(0.32 + 0.07) / 3, 0.07 / 3])
    assert a["regret"]["dream"] == pytest.approx([0.32, 0])
    assert b["regret"]["dream"] == [0.0, 0.0]
    assert all(0 <= two <= one for row in (a, b) for one, two in row["regret"].values())


def test_parent_and_rejection_ablations_cannot_see_excluded_outcomes():
    search = [("a", "search", (0.1,) * 6, 0.4), ("b", "search", (0.2,) * 6, 0.3)]
    wins = [("a", "passed", (-0.2,) * 6, -0.1)]
    vetoes = [("c", "veto", (0.3,) * 6, 0.9)]
    all_rows = search + wins + vetoes
    assert race.solve(all_rows, "no_parent") == race.solve(search, "all")
    assert race.solve(all_rows, "wins") == race.solve(search + wins, "all")
    assert race.solve(all_rows, "wins") != race.solve(all_rows, "all")
