"""Keep allocation decisions separate from elapsed-time predictions."""

import pytest

from ironmule.window_exposure import Panel, Window


def _board(prefix, n):
    return Panel(
        ("common", "more", "other"),
        (
            Window(prefix + "0", "short", 100, (45, 40, 0), 15),
            Window(prefix + "1", "long", 100, (0, 0, n), 100 - n),
        ),
    )


def test_mixed_priority_resists_a_large_result_on_a_missing_workload():
    board = _board("a", 8)
    choice = board.choose(2)
    assert choice["worst_case_first"] == ["common", "other"]
    assert choice["total_first"] == ["common", "more"]
    pair = board.summarize(("common", "more"))
    assert pair["minimum"] == [0, 1] and pair["exposed"] == 1
    assert pair["half_time_scenario"] == [17, 80]
    assert pair["by_workload"]["long"]["unaffected_ns"] == 100
    assert board.break_even("other", "more") == [5, 1]
    assert _board("a", 0).break_even("other", "more") is None


def test_second_panel_must_not_choose_the_first_winner_after_a_rank_flip():
    first = _board("x", 8)
    replay = first.replay(_board("y", 91), 2, fixed=("common",))
    other = replay["fixed_results"]["total_first"]["replay"]
    assert replay["first"]["total_first"] == ["common", "more"]
    assert replay["sensitivity_only"]["total_first"] == ["common", "other"]
    assert other["minimum"] == [0, 1] and other["exposed_ns"] == 85
    assert not replay["qualified"] and replay["predicted_time_ns"] is None
    with pytest.raises(ValueError):
        first.replay(_board("x", 91), 2)


def test_disjoint_accounting_and_coverage_are_exact_above_float_precision():
    big = 2**60
    board = Panel(("a", "b"), (Window("0", "load", 2 * big + 1, (big, big + 1), 0),))
    assert board.choose(1)["worst_case_first"] == ["b"]
    for row in ((-1, 4), (1, 3), (1, 1), (True, 2)):
        with pytest.raises(ValueError):
            Window("0", "x", 3, row, 0)
    with pytest.raises(ValueError):
        Panel(("a", "b"), board.windows * 2)
    with pytest.raises(ValueError):
        board.summarize(("a", "a"))
    with pytest.raises(ValueError):
        board.choose(1, fixed=("a", "b"))
