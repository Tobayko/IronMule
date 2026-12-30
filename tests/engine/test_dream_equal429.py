"""An isolated win, a favorable mean or a no-op cannot license a bundle."""

from copy import deepcopy

import pytest

from lab.portable_gpu import dream_equal426_verify as probe
from lab.portable_gpu import dream_equal429_score as score


def test_each_worker_must_commit_the_selected_path_and_actual_tile_count():
    proof = [1, 2, 110, 1, 39, 217, 71, "b" * 64]
    a = [100, 110, 140, 165, 10, 72, 3, 4096, 7168, 0, 0, 0, 0]
    b = [102, 114, 141, 161, 20, 76, 3, 4096, 7168, 0, 0, 0, 0]
    receipts = [proof[:7] + [time] + proof[7:] for time in (150, 160)]
    args = [[a, b], receipts, (proof, 7), 90, 170]
    assert probe.work(*args, probe=False) == [65, 118, 47, 8]
    for worker in (0, 1):
        for table, field, value in [
            (0, 8, 19456),
            (0, 9, 1),
            (0, 10, 1),
            (0, 7, 4095),
            (0, 0, 99.5),
            (0, 0, 89),
            (0, 4, 91),
            (1, 0, 9),
            (1, 3, 3),
            (1, 6, 0),
            (1, 7, 130),
            (1, 8, "c" * 64),
        ]:
            changed = deepcopy(args)
            changed[table][worker][field] = value
            with pytest.raises(ValueError):
                probe.work(*changed, probe=False)


def _sample(arm, early, late, wall, first, actual=True):
    ns = {
        "first0": early,
        "first1": late,
        "first": late,
        "finish0": wall - 3,
        "finish1": wall - 1,
        "finish": wall - 1,
        "prefill": late - 6,
        "wall": wall,
    }
    m = {
        "n": 2,
        "ns": ns,
        "cpu": wall + 10,
        "outer": 4,
        "decode": wall - late - 2,
        "checks": 4,
        "clocks": {"dense": late - 6},
        "instrumented_ns": wall + 5,
    }
    receipt = {
        "actual": int(actual),
        "span_ns": 12,
        "operated_ns": 12 if actual else 0,
        "operated_cpu_ns": 18 if actual else 0,
        "first_ns": [first, 12] if actual else [0, 0],
    }
    return arm, m, receipt


def _comparison(early, credit, actual=True):
    rows = [
        _sample("both", 50, 90, 120, 0, False),
        _sample("bundle", early, 74, 108, credit, actual),
        _sample("both", 48, 94, 126, 0, False),
    ]
    return score.compare(2, 0, 4, "both", 1, rows)


def test_second_control_and_early_slot_override_favorable_aggregates():
    observed = _comparison(49, 0)
    assert all(observed["saving"][field] > 0 for field in score.STATS)
    assert observed["loss_positions"] == {"first0": "between"}
    assert not observed["accepted"]
    # A later prefill cannot shorten this delivery.
    assert observed["floor"]["full_removal_blockers"] == ["first0"]
    assert observed["floor"]["required_ppm"] is None
    assert _comparison(49, 4)["floor"]["required_ppm"] == 250001
    tied = _comparison(48, 4)
    assert tied["loss_positions"] == {"first0": "tie"}
    assert tied["floor"]["required_ppm"] == 1


def test_favorable_no_op_is_never_an_arithmetic_improvement():
    active = _comparison(47, 4)
    assert active["performance"] and active["accepted"]
    sentinel = _comparison(47, 0, False)
    assert sentinel["performance"] and not sentinel["accepted"]
    assert sentinel["additional_vetoes"] == ["no_work_removed"]
    assert sentinel["floor"]["no_execution"]


def test_missing_or_changed_ablation_schedule_breaks_frozen_design(monkeypatch):
    transfer = score.transfer
    assert len(transfer.schedule()) == 64
    real = transfer.audit.schedule

    def distorted(stage, i, cycle, half):
        row = real(stage, i, cycle, half)
        if i == 15 and cycle == 2 and half == 1:
            return row[6:] + row[:6]
        return row

    monkeypatch.setattr(transfer.audit, "schedule", distorted)
    with pytest.raises(ValueError):
        transfer.schedule()
