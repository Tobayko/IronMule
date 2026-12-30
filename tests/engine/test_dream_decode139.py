"""Diagnose split-KV loss without certifying a GPU result or trusting batch width."""

import itertools
import struct

import pytest

from lab.portable_gpu import dream_cost138 as cost
from lab.portable_gpu import dream_decode137 as decode
from lab.portable_gpu import dream_decode139 as check


def test_new_arrivals_have_not_decoded_yet_and_ties_preserve_order():
    # Unseen lengths and a staggered 3+5 with a deliberately short middle job.
    history = decode.reconstruct(
        [103, 23, 23, 84, 66, 33, 90, 54], [5, 4, 2, 4, 2, 3, 6, 2], 3, 8
    )
    assert history[0] == {"step": 1, "live": [0, 1, 2], "widths": [3]}
    assert history[1] == {"step": 2, "live": [0, 2, 3, 4, 5, 6, 7], "widths": [1, 6]}
    assert history[2]["live"] == [0, 2, 3, 6, 7]
    assert history[2]["widths"] == [1, 2, 2]
    assert history[-1] == {"step": 6, "live": [7], "widths": [1]}
    with pytest.raises(ValueError, match="ambiguous"):
        decode.reconstruct([37, 37], [1, 8], 1, 8)


def test_all_short_output_patterns_match_independent_run_count():
    # This property excludes gaps at the ends. Count only occupied runs.
    for lengths in itertools.product((2, 3, 5), repeat=5):
        history = decode.reconstruct([41] * 5, list(lengths), 5, 8)
        for row in history:
            used = [n > row["step"] for n in lengths]
            assert len(row["widths"]) == sum(
                on and not prev
                for on, prev in zip(used, [False] + used[:-1], strict=True)
            )
            assert sum(row["widths"]) == sum(used)
    for slots in ([], [1, 1], [2, 1], [0, False], [-1], [16]):
        with pytest.raises(ValueError):
            decode.groups(slots)


def test_equal_width_is_not_equal_work():
    assert decode.groups([0, 2, 4, 6, 7, 8, 9]) == [1, 1, 1, 4]
    assert decode.groups(list(range(7))) == [7]
    shapes = {1: ["a"], 2: ["b"], 3: ["c"], 4: ["d"]}
    assert cost.unambiguous(list("aaad"), 7, shapes) == [1, 1, 1, 4]
    for seq, width in ((list("aaad"), 6), (["z"], 1), (["a", "a"], 2)):
        with pytest.raises(ValueError, match="ambiguous"):
            cost.unambiguous(
                seq, width, {**shapes, 2: ["a", "a"]} if width == 2 else shapes
            )


def test_each_output_grid_is_an_independent_boundary():
    def segment(n):
        return [
            [decode.PARTIAL, [64, n, 1], [256, 1, 1]],
            [decode.FINISH, [n, 1, 1], [32, 1, 1]],
        ]

    symbols = segment(2) + segment(3)
    assert decode.segment(symbols, 5) == [(2, 0, 2), (3, 2, 4)]
    for changed in (
        symbols[:-1],
        symbols[1:],
        symbols + [["extra", [1] * 3, [1] * 3]],
        symbols[:1] + segment(3)[1:],
    ):
        with pytest.raises(ValueError):
            decode.segment(changed, 5)
    with pytest.raises(ValueError):
        decode.segment(symbols, 4)


def test_sweep_counts_nested_concurrency_and_touching_boundaries_once():
    events = [[1, 8, 0], [2, 5, 1], [3, 2, 2], [9, 1, 3], [12, 3, 4]]
    row = cost.split_time({"events": events, "span_ns": 17}, [(4, 0, 4), (1, 4, 5)])
    assert row == {
        "span_ns": 17,
        "single_ns": 7,
        "overlap_ns": 5,
        "uncovered_ns": 5,
        "inside_ns": 0,
        "edge_ns": 3,
        "between_ns": 2,
    }
    with pytest.raises(ValueError, match="overlap"):
        cost.split_time({"events": events, "span_ns": 17}, [(1, 0, 1), (4, 1, 5)])
    with pytest.raises(ValueError, match="clock"):
        decode.partition([[2, 3, 0], [1, 4, 1]], 5)


def test_decode_coverage_rejects_misordering_missing_duplicate_and_wrong_groups():
    basis = {"1": check.cov.stamp(["one", "last"]), "2": check.cov.stamp(["two"])}
    seq = ["one", "last", "two"]
    check.require_groups(seq, [1, 2], basis)
    for changed, expected in (
        (seq[:-1], [1, 2]),
        (seq + [seq[-1]], [1, 2]),
        (seq[::-1], [1, 2]),
        (seq, [2, 1]),
        (seq, [3]),
        (seq, [True, 2]),
    ):
        with pytest.raises(ValueError):
            check.require_groups(changed, expected, basis)


def test_native_table_is_complete_and_both_settings_are_required():
    data = b"".join(struct.pack("<HH", m & ~(m << 1), m & -m) for m in range(1, 65536))
    assert decode.masks(data)["unchanged"] == 136
    for bad in (data[:-1], data[:16] + data[18:20] + data[16:18] + data[20:]):
        with pytest.raises(ValueError):
            decode.masks(bad)


def test_foreign_archive_and_contactless_replay_cannot_claim_coverage():
    with pytest.raises(ValueError, match="profile"):
        list(decode.panels(b"partial", b"ref"))
    with pytest.raises(ValueError, match="unknown decode"):
        check.Capture({}, "foreign", b"", b"", b"unknown", None)
