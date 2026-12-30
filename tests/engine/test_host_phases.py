"""An overlapping CPU clock must not inflate wall time or hide missing intervals."""

from copy import deepcopy

import pytest

from ironmule import host_phases as phase

NAMES = ("fill", "native")
A = [[1, 4, 80, 5, 3], [16, 8, 90, 9, 18], [26, 13, 105, 14, 30]]
B = [[41, 14, 117, 15, 44], [51, 18, 125, 18, 51], [58, 20, 136, 21, 59]]


def test_process_work_exceeding_elapsed_is_accounted_separately():
    actual = phase.combine(NAMES, [A, B])
    assert actual["elapsed_ns"] == 58
    assert actual["phases_wall_ns"] == {"fill": 20, "native": 15}
    assert actual["between_wall_ns"] == 11 and actual["sampled_wall_ns"] == 12
    assert actual["thread_low_ns"] == 15 and actual["thread_high_ns"] == 17
    assert actual["process_ns"] == 56 and actual["between_process_ns"] == 12
    assert actual["records"][0]["phases"]["native"] == {
        "wall_ns": 8,
        "process_ns": 15,
        "thread_low_ns": 4,
        "thread_high_ns": 6,
    }
    # Interior samples contribute uncertainty to neighboring endpoints.
    assert (
        sum(x["thread_high_ns"] for x in actual["records"][0]["phases"].values()) == 11
    )
    assert actual["records"][0]["thread_high_ns"] == 10


def test_clock_reversal_broken_shape_and_duplicate_phase_are_not_residual_time():
    for step, field, value in (
        (1, 0, 2),
        (1, 4, 14),
        (1, 1, 3),
        (1, 2, 79),
        (2, 3, 11),
        (3, 1, 12),
        (3, 0, 29),
        (3, 2, 104),
        (1, 2, True),
        (5, 4, 2**63),
    ):
        examples = deepcopy([A, B])
        examples[step // 3][step % 3][field] = value
        with pytest.raises(ValueError):
            phase.combine(NAMES, examples)
    for names, trace in (
        (("fill", "fill"), A),
        (("bad name", "native"), B),
        (NAMES, B[:-1]),
        (NAMES, [*A, A[-1]]),
    ):
        with pytest.raises(ValueError):
            phase.combine(names, [trace])
    with pytest.raises(ValueError):
        phase.combine(NAMES, [])
