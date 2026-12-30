"""Protect pair timings, control envelopes and the separation between replay and promotion."""

from fractions import Fraction as F
from itertools import product

import pytest

from lab.portable_gpu import dream_factor115_check as check
from lab.portable_gpu import dream_factor115_replay as replay


def test_each_slot_has_private_controls_and_both_temporal_positions():
    assert len(set(check.SLOTS)) == 6
    seen = []
    for i, case in enumerate(check.CASES):
        for j, mode in enumerate(check.SCHEDULE["timed"]):
            observed = {k: 100 + i * 100 + j for k in check.CLOCKS + check.EXTRA}
            seen.append(observed)
            assert mode == 2 or j in (1, 4, 7, 9, 12, 15)
    result = check.analyse(seen)
    for i, row in enumerate(result["contrasts"]):
        slot_order = check.SLOTS[i // 2]
        for arm, records in row["arms"].items():
            slot = slot_order.index(arm)
            offset = (i // 2 + 1) * 100
            a, b, c = records["ns"]["first"]
            if i % 2:
                assert a == offset + 16 - slot * 3 and b == a - 1 and c == a + 1
            else:
                assert a == offset + 3 * slot and b == a + 1 and c == a + 2
    with pytest.raises(ValueError):
        check.analyse(seen[:-1])


def test_interaction_contains_every_control_substitution_and_never_rescues_a_loss():
    rows = {"11": [61, 49, 53], "10": [30, 21, 40], "01": [50, 48, 60]}
    values = [
        (49 - a) - (21 - b) - (48 - c)
        for a, b, c in product([61, 53], [30, 40], [50, 60])
    ]
    assert check.interaction(rows) == [min(values), max(values)]
    assert check.sign(check.interaction(rows)) == 0
    early = [{k: 90 for k in check.CLOCKS + check.EXTRA} for _ in range(3)]
    early[1] = {k: 80 for k in early[1]}
    early[1]["finish0"] = 90
    assert check.contrast(early)["misses"] == ["finish0"]


def test_preintervention_drift_requires_both_orders_and_the_correct_mask():
    def order(b):
        return {
            key: {"ns": {"before_expert": [100, 98, 105], "before_head": [100, b, 105]}}
            for key in check.ARMS
        }

    for b, paused, reversal in (
        (111, True, False),
        (110, False, False),
        (85, False, True),
    ):
        alerts = check.prefixes([order(112), order(b)])
        assert [(a["arm"], a["clock"]) for a in alerts if a["pause"]] == (
            [("01", "before_head")] if paused else []
        )
        assert alerts[-1]["reversal"] is reversal


def test_hold_out_both_matching_lengths_and_solve_kernel_equations():
    score = {k: F(i + 1, 10) for i, k in enumerate(replay.ARMS)}
    pred = replay.predict([(45, score)], 55)
    assert pred == {k: v / 4 for k, v in score.items()}
    for training in ([], [(45, score), (55, score)], [(55, score), (55, score)]):
        with pytest.raises(ValueError, match="leakage"):
            replay.policies(training, 55)
    repeated = replay.predict([(45, score), (45, score)], 55)
    assert repeated == {k: v / 3 for k, v in score.items()}


def test_replay_charges_both_slots_even_on_early_success_and_weights_lengths_equally():
    selected = ("11", "10")
    with pytest.raises(ValueError):
        replay.attempt(("11", "11"), {}, {}, 2)
    result = replay.attempt(
        selected,
        {"11": F(1, 10), "10": F(1, 5), "01": F(1, 7)},
        {"11": 10, "10": 12},
        2,
    )
    assert result["reserved_s"] == 60 and result["first_s"] == 30
    assert result["historical_ns"] == 22 and result["regret"] == 0
    assert (
        replay.macro(
            [{"length": 55, "ok": 0}, {"length": 55, "ok": 0}, {"length": 53, "ok": 1}],
            "ok",
        )
        == 0.5
    )
    with pytest.raises(ValueError, match="unregistered"):
        replay.replay({}, {})
