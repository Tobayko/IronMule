"""Cross the lookup strategy without allowing bookkeeping to become a speedup."""

import pytest

from ironmule import expert_probe as probe
from ironmule import expert_tiles as plans


def test_separated_tail_reuses_exactly_one_group_of_weights_per_pair():
    for last in range(1, 9):
        counts = tuple([8 + last] * 8 + [0] * 248)
        record = probe.analyze(counts)
        assert record["groups"] == 8 and record["active"] == 16
        assert record["right_extra_columns"] == 8 * (8 + last)
        assert record["operand_saving"] == 8 * 8 * (
            128 * 128 * 8 - (8 + last) * (2304 + 4)
        )
        a, b = record["probe_charges"]
        assert a == b * 32 and b == 16 * 8 * 2 * 8 * 16
        assert record["saved"] == record["operand_saving"] - b
        assert record["uniform_probe_advantage"] == record["metadata_interaction"] == 0


def test_fold_counts_the_actual_work_of_the_worst_case_and_duplicate_maps():
    good = plans.from_ranks(bytes(range(8)) * 17)
    bad = plans.from_ranks(bytes(range(256)))
    result = probe.summary([good, bad, good])
    assert result["indices"] == [0, 1, 0] and result["unique"] == 2
    assert result["saved"] > 0 and result["losses_or_ties"] == [1]
    assert not result["all_lower"] and not result["adopt"] and result["elapsed"] is None
    row = result["data"][1]
    assert row["active"] == 256 and row["groups"] == 0
    assert row["saved"] == -256 * 8 * 2 * 16 * 8 < 0
    assert row["arms"]["leader_pair"] == row["arms"]["leader_single"]


def test_independent_coverage_rejects_an_omitted_remainder(monkeypatch):
    charge = plans.charge

    def clipped(c, scheme):
        row = charge(c, scheme)
        if scheme == probe.PAIR:
            for field in ("reads", "right", "broadcast_reads"):
                row[field] -= 8 * 2304
        return row

    monkeypatch.setattr(plans, "charge", clipped)
    with pytest.raises(ValueError):
        probe.analyze(plans.from_ranks(bytes(range(8)) * 9))
