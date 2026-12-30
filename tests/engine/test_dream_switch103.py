"""Diagnostic tests for premature switching, leakage and clock reuse."""

from copy import deepcopy
from decimal import Decimal as D

import pytest

from ironmule import context_learning as learn
from ironmule import order_control as order
from lab.portable_gpu import dream_switch103_contrast as contrast
from lab.portable_gpu import dream_switch103_diagnosis as diagnosis
from lab.portable_gpu import dream_switch103_replay as replay


def wave(ms=10):
    return [[ms, ms + 1] for _ in range(13)]


def block():
    return {
        "open": wave(),
        "close": wave(),
        "order": list(range(6)),
        "first": [wave() for _ in range(6)],
        "reverse": [wave() for _ in range(6)],
    }


def test_incomplete_measurement_cannot_reveal_its_score_or_a_later_action():
    tape = [([1] * 6, D(1)) for _ in range(6)]
    tape[3] = (None, D("1.000000000000001"))
    tape[4] = None
    opened, stop, price = replay.acquire(tape, replay.GRID, "clock")
    assert list(opened) == [0, 1, 2] and stop == 3 and D(price) == 4
    tape[3] = ([0.1] * 6, D(1))
    tape[4] = (None, D(1))
    opened, stop, price = replay.acquire(tape, replay.GRID, "clock")
    assert list(opened) == [0, 1, 2, 3] and D(price) == 4
    assert stop == 4
    with pytest.raises(ValueError):
        replay.judge(
            {"opened": [0, 1], "picks": [2] * 6, "censored": 2}, [[0.8] * 6] * 6
        )


@pytest.mark.parametrize(
    "bad", [(1, 0, 2, 3, 4, 5), (0, 1, 2, 3, 4, 4), (False, 1, 2, 3, 4, 5), (0, 1, 2)]
)
def test_wrong_or_repeated_anchor_is_rejected(bad):
    with pytest.raises(ValueError):
        replay.acquire(replay.forward(block()), bad, "count")


def test_only_measured_action_can_be_picked_and_held_confirmation_is_invisible():
    b = block()
    model = {"order": list(range(6)), "rule": "blend", "prior": [[1] * 6] * 6}
    original = replay.plan(replay.forward(b), model, "count")
    b["reverse"][1][0] = [900, 901]
    b["close"][1] = [0.01, 0.02]
    assert replay.plan(replay.forward(b), model, "count") == original
    assert len(original["random"]) == 120
    assert all(
        len(p["opened"]) == 4 and set(p["picks"]) <= set(p["opened"])
        for group in original.values()
        for p in group
    )
    b["first"][5][0] = [0.0001, 0.01]
    assert (
        replay.nominate(replay.forward(b), model, "dream", "count")
        == original["dream"][0]
    )


def test_coordinate_first_selects_width_then_toggles_packing_for_winner():
    vals = [6, 7, 5, 4, 2, 1]
    tape = [([v] * 6, D(1)) for v in vals]
    seen, _, _ = replay.acquire(tape, replay.COORD, "count", coordinate=True)
    assert list(seen) == [0, 2, 4, 5]


def test_training_weights_devices_equally_and_uses_whole_folds():
    one = [[1, 1], [9, 9], [7, 7]]
    two = [[6, 7], [1, 1], [4, 2]]
    three = [[4, 7], [8, 8], [1, 1]]
    panels = [[one] * 5, [two], [three]]
    assert learn.fit(panels) == learn.fit([[one], [two], [three]])
    seen = []

    def record(probe, nomination):
        seen.append((probe, nomination))
        return {0: [1, 1], 1: [2, 2]}

    fit = learn.cross_fit([[0] * 5, [1], [2]], panels, record)
    assert len(seen) == 7 and fit["adopt"] is fit["rank_change"] is False
    for card, planned in seen:
        expected = learn.fit([c for i, c in enumerate(panels) if i != card])
        assert planned == tuple(expected["order"])


@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf"), "1"])
def test_failed_measurement_cannot_be_learned(value):
    probe = [[1, 1], [2, value]]
    with pytest.raises(ValueError):
        learn.fit([[probe], [probe]])
    with pytest.raises(ValueError):
        learn.nominate({"prior": [[1, 2], [3, 4]]}, {0: [1, value]}, "local")


def test_two_consistent_sweeps_can_be_indistinguishable():
    b = block()
    for i in (0, 1):
        for key, x, y in (("first", 7, 8), ("reverse", 9, 10)):
            b[key][0][i] = [x, x]
            b[key][1][i] = [y, y]
    paired, disjoint, _ = contrast.intervals(b, (0, 1))
    assert paired & 2 and not disjoint & 2
    b["reverse"][0][1] = [7, 10]
    assert not contrast.intervals(b, (0, 1))[0] & 2


def test_reversal_requires_a_single_factor_and_all_three_blocks_for_recurrence():
    b = block()
    for key in ("first", "reverse"):
        for i in (0, 1):
            b[key][0][i] = [8, 9]
        for i in (2, 3):
            b[key][0][i] = [12, 13]
    cards = [[deepcopy(b) for _ in range(3)]]
    raw = contrast.compare(cards)
    assert [0, 0, 0, 1, 0, 1] in raw["crossings"]
    assert [0, 0, 0, 1, 0, 3] not in raw["crossings"]
    assert any(r["three_blocks"] == [0] for r in contrast.recurrence(raw["crossings"]))
    cards[0][1]["reverse"][0][1] = [10, 11]
    assert not any(
        r["three_blocks"]
        for r in contrast.recurrence(contrast.compare(cards)["crossings"])
    )


def test_per_wave_passes_can_hide_no_common_setting_for_a_group():
    b = block()
    for a in range(6):
        b["first"][a][a % 2][1] = 12
    data = [[b]]
    result = contrast.summary(data, contrast.compare(data))
    assert result["any_wave_map"] == 1
    assert result["any_single_plan"] == result["any_context_map"] == 0


def test_order_overlap_never_turns_a_veto_into_a_pass():
    b = block()
    b["close"][11][1] = 16
    for a in range(6):
        b["first"][a][11][1] = 12
        b["reverse"][a][11][1] = 15
    v = diagnosis.margin(b, 11, 1)
    assert v["blocked"] and not v["separated_loss"] and v["no_pair_passes_adjacent"]
    assert contrast.intervals(b, (10, 11, 12))[2] == 0
    b["close"][11][1] = 11
    assert diagnosis.margin(b, 11, 1)["separated_loss"]


def test_placebo_can_veto_an_apparent_effect_and_no_outcome_grants_access():
    plan = order.design()
    assert order.moments(plan["labels"]) == [0, 0, 0]
    assert order.moments("ABBA")[2] != 0
    assert not plan["launch_authorized"] and plan["max_probes"] == 16
    pairs = [[10, 20] if k == "A" else [9, 19] for k in plan["labels"]]
    result = order.check([[10, 20]] * 8, pairs)
    assert (
        not result["unresolved"] and not result["causal_proof"] and not result["adopt"]
    )
    assert order.check(pairs, pairs)["unresolved"]
    for bad in (pairs[:-1], pairs + [[1, 2]], [[1, 0]] * 8, [[True, 2]] * 8):
        with pytest.raises(ValueError):
            order.check(pairs, bad)
