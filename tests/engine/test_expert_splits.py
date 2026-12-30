"""Prevent false attribution when comparing alternative assignment probes."""

import pytest

from ironmule import expert_tiles
from lab.portable_gpu import dream_pairs480_forecast as model
from lab.portable_gpu import dream_pairs480_host as host


def histogram(*counts):
    return (*counts, *((0,) * (256 - len(counts))))


def test_metadata_only_tie_is_not_zero_cost_or_a_service_win():
    empty = histogram(*([8] * 8))
    test = model.panel([empty, empty])
    row = test["data"][0]
    assert test["index"] == [0, 0] and test["unique"] == 1
    assert row["groups"] == row["savings"]["tg"] == 0
    assert row["narrow_tag_savings"] == -4 * 256 * 8 * (256 + 8)
    assert row["traffic"]["wg"] == row["traffic"]["wp"] > row["traffic"]["tp"]
    assert row["traffic"]["ap"] > row["traffic"]["wp"]
    assert test["ties_or_losses"] == test["narrow_ties_or_losses"] == [0]
    assert not test["measured_device"] and not test["service"] and not test["promote"]


@pytest.mark.parametrize("second", [1, 2, 7, 8])
def test_probe_must_not_receive_credit_for_a_packed_payload(second):
    # Eight experts with one full and a second, possibly partial, group.
    row = histogram(*([8 + second] * 8))
    test = model.predict(row)
    expected = 8 * 8 * (128 * 128 * 8 - (8 + second) * (2 * 144 * 8 + 4))
    assert test["groups"] == 8
    for where in "awt":
        assert test["savings"][where + "g"] - test["savings"][where + "p"] == expected
    assert (
        test["traffic"]["base"] == expert_tiles.charge(row, expert_tiles.BASE)["reads"]
    )
    assert test["writes"] == (8 + second) * 8 * 512 * 4
    assert test["savings"]["tg"] == expected
    assert test["narrow_tag_savings"] == expected - test["additional_metadata"]


def test_single_rare_match_can_fail_narrow_metadata_comparison():
    # 16 tokens, 128 columns, just one partial partner.
    hist = histogram(9, *([1] * 119))
    panel = model.panel([hist])
    assert panel["ties_or_losses"] == []
    assert panel["narrow_ties_or_losses"] == [0]
    assert panel["data"][0]["groups"] == 1
    assert panel["decision"] == "diagnostics_only"


def test_invalid_or_off_width_table_cannot_enter_either_execution_plan():
    for row in (
        histogram(*([1] * 8)),
        histogram(10, *([1] * 6)),
        histogram(*([257] * 8)),
        histogram(True, *([1] * 15)),
    ):
        for run in (host.vectors, model.panel):
            with pytest.raises(ValueError):
                run([row])
    bad = histogram(9, *([1] * 119))
    with pytest.raises(ValueError):
        model.panel([bad] * 2049)
