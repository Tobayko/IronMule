"""Prevent overlap, partial coverage and use of future work in latency estimates."""

import copy
import itertools
import zlib

import pytest

from lab.portable_gpu import dream_census337 as reducer
from lab.portable_gpu import dream_census337_check as audit
from lab.portable_gpu import dream_census338 as profile


def test_two_path_sweep_agrees_with_a_discrete_time_reference_even_at_ties():
    possible = [
        (a, b, t) for a, b in itertools.combinations(range(6), 2) for t in (0, 1)
    ]
    for pair in itertools.product(possible, repeat=2):
        stream = [
            (time, tag, delta)
            for a, b, tag in pair
            for time, delta in ((a, 1), (b, -1))
        ]
        result = reducer.intervals(stream)
        expected = [0, 0, 0]
        for t in range(5):
            active = {tag for a, b, tag in pair if a <= t < b}
            if active:
                expected[2 if len(active) == 2 else active.pop()] += 1
        assert [result[k] for k in reducer.TYPES] == expected
    with pytest.raises(ValueError):
        reducer.intervals(
            [(1, 0, 1), (1, 0, 1), (1, 1, 1), (4, 1, -1), (5, 0, -1), (5, 0, -1)]
        )


def test_same_number_of_assignments_does_not_prove_same_route_or_full_writes():
    pair = [[0] * 9 + [5, 100, 0, 0, 0, 2] for _ in range(2)]
    for v in pair:
        v[5] = 2
    pieces = [
        {"pieces": [[3, 5, 0, 4096, 7, 26], [4, 11, 1, 0, 35, 90]]},
        {"pieces": [[3, 5, 0, 6144, 8, 47], [4, 11, 1, 0, 47, 82]]},
    ]
    # Each expert receives at most one assignment per token. These two
    # entries alone violate that constraint even with a correct total.
    with pytest.raises(ValueError):
        reducer.experts(pair, pieces)
    for v in pair:
        v[5] = 11
        v[14] = 11
        v[10] = 240
    for p in pieces:
        p["pieces"].extend(
            [[i + 5, 8, 1, 0, 100 + 9 * i, 108 + 9 * i] for i in range(9)]
        )
    spans, rows, _ = reducer.experts(pair, pieces)
    assert spans == {"small": 28, "tiled": 43 + 9 * 8, "together": 12}
    assert rows == {"small": 5, "tiled": 83}
    for path, value in (
        ((1, 0, 1), 4),
        ((1, 1, 0), 3),
        ((1, 1, 2), 0),
        ((0, 0, 3), 4095),
        ((0, 1, 3), 1),
        ((1, 0, 5), 48),
        ((1, 0, 4), 4),
        ((0, 1, 1), True),
    ):
        worker, entry, field = path
        bad = copy.deepcopy(pieces)
        bad[worker]["pieces"][entry][field] = value
        with pytest.raises(ValueError):
            reducer.experts(pair, bad)


def test_first_token_credits_only_finished_calls_and_excludes_parallel_competitor():
    def frame(s, n):
        return {
            "elapsed": {"head": n},
            "slots": s,
            "down": {"small": n, "together": 80},
        }

    measurement = {
        "ns": {"first": 500, "wall": 700},
        "trace": [frame([1], 130), frame([0], 70), frame([0, 1], 90)],
    }
    assert profile.potential(measurement, "small") == (200, [200, 130])
    assert profile.potential(measurement, "head") == (200, [200, 130])
    measurement["trace"][1]["slots"] = [1]
    with pytest.raises(ValueError):
        profile.potential(measurement, "head")


def test_archive_rejects_truncation_trailing_data_or_duplicate_json_keys():
    valid = zlib.compress(b'{"m":0}\n')
    assert audit.unpack(valid) == {"m": 0}
    for item in (
        valid[:-1],
        valid + valid,
        valid + b"\0",
        zlib.compress(b'{"m":1,"m":0}\n'),
    ):
        with pytest.raises(ValueError):
            audit.unpack(item)
