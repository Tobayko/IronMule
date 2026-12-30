"""Post-hoc timing bounds. No inference."""

import pytest

from lab.portable_gpu.dream_lanes_diagnosis import decompose, summary


def test_blocked_even_with_instant_dispatch():
    # A has the shorter native duration. X has the better first token.
    arms = {
        "A": {"calls": [[[80, 90]]]},
        "X": {"calls": [[[10, 60]]]},
        "B": {"calls": [[[5, 85]]]},
    }
    row = decompose(arms, 0)
    assert row["control"] == "X" and row["dispatch_delta_ns"] == -5
    assert row["first_delta_ns"] == 25 and row["call_delta_ns"] == 30
    assert row["optimistic_gap_ns"] == 20 and row["call_reduction_needed"] == 0.25
    assert summary([row])["still_slower"] == 1


def test_bound_can_only_rule_out_an_explanation():
    arms = {
        "A": {"calls": [[[20, 100]]]},
        "X": {"calls": [[[30, 150]]]},
        "B": {"calls": [[[50, 150]]]},
    }
    row = decompose(arms, 0)
    assert row["first_delta_ns"] > 0 and not row["optimistic_gap_ns"]
    assert summary([row])["still_slower"] == 0 and summary([row])["slower"] == 1
    arms["B"]["calls"][0][0] = [130, 120]
    with pytest.raises(ValueError):
        decompose(arms, 0)
