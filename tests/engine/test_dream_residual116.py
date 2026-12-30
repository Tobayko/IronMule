"""Accounting must reject duplicated work and a mismatched release trace."""

import pytest

from lab.portable_gpu import dream_residual116 as diag


def test_overlapped_workers_count_once_and_head_must_follow_last_expert():
    def event(t):
        return [1, t - 1, t, t + 3, 0, 0, 0, 0, 0, 0]

    row = {
        "mode": 2,
        "q4": 5,
        "mask": "00",
        "case": [11501, 2, 55],
        "run": [1, 111],
        "window": [5, 80],
        "first": [84, 85],
        "finish": [105, 110],
        "decode": [86, 104],
        "head": [1, 10, 496640, 0, 0, 0, 65, 75],
        "ops": [[[event(t)], [event(t + 1)]] for t in (10, 20, 30, 40, 50, 60)],
    }
    parts = diag.partition(row)
    assert parts == {
        "launch": 4,
        "before_expert": 5,
        "expert": 24,
        "between_experts": 30,
        "until_head": 1,
        "head": 10,
        "after_head": 5,
        "delivery": 5,
    }
    assert sum(parts.values()) == 84
    row["head"][-2:] = [63, 73]
    with pytest.raises(ValueError, match="misplaced"):
        diag.partition(row)


def test_diagnostics_cannot_be_substituted_for_qualification():
    with pytest.raises(ValueError, match="release receipts"):
        diag.partition({"mode": 1})
    with pytest.raises(ValueError, match="incomplete comparison"):
        diag.explain([], {"contrasts": []})
