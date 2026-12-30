"""Protect the empty, legacy and capacity boundaries of the width observer."""

import numpy as np
import pytest

from lab.portable_gpu import dream_occupancy647_route as route


def test_unsigned_wrap_and_legacy_mask_outside_the_live_width():
    base = (0, 1, 2, 3, 4, 5, 8, 9, 16, 2**31 - 1, 2**31, 2**32 - 1)
    pairs = [(x, y) for x in base for y in (0, 1, 2**31, 2**32 - 1)]
    active, tags = np.array(pairs, dtype=np.uint32).T
    for limit in (2, 4):
        assert np.array_equal(
            route.project(active, tags, limit),
            [bool(y and x in range(1, limit + 1)) for x, y in pairs],
        )
    for length, words, cap in (
        (active, tags, 3),
        (active, tags, 4.0),
        (active[:-1], tags, 4),
        (active.astype(np.int64), tags, 4),
        (active, tags.astype(np.float32), 4),
    ):
        with pytest.raises(ValueError):
            route.project(length, words, cap)


def test_descriptor_matrix_covers_the_boundary_and_every_vector_residue():
    seen = set()
    count = 0
    for columns, expert, live, low, word in route._domain():
        assert columns.shape == (4096, 5)
        assert np.all(low + live <= columns[:, 4]) and np.all(
            live <= columns[:, 4] // 8
        )
        assert np.array_equal(columns[:, 2] - columns[:, 1], live)
        assert np.all(columns[:, 0][word == 0] == expert[word == 0])
        assert np.all(columns[:, 0][word != 0] != expert[word != 0])
        assert len(set(zip(expert, live, word != 0, strict=True))) == 4096
        if not low.any():
            seen.add("left")
        if np.all(columns[:, 2] == columns[:, 4]):
            seen.add("right")
        if np.all(low == low[0]):
            seen.add(int(low[0]) % 16)
        count += len(columns)
    assert seen == set(range(16)) | {"left", "right"} and count == 81920
