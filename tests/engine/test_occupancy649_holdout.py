"""A withheld numerical test must not share the kernel's packing assumptions."""

from collections import Counter

import pytest

from lab.portable_gpu import dream_occupancy649_holdout as testbed


def test_new_lengths_cover_all_positions_and_both_limits():
    cases = testbed.panel(testbed.HELD)
    assert len({c.header() for c in cases}) == len({c.n for c in cases}) == 48
    assert {c.n for c in cases}.isdisjoint(testbed.HELD)
    assert Counter(c.label() for c in cases) == {"pair": 5, "legacy": 3, "single": 40}
    for n in (3, 4):
        rows = [c for c in cases if not c.legacy and c.width == n]
        assert len(rows) == 17
        assert {c.low % 16 for c in rows} == set(range(16))
        assert {0, 255} <= {c.e for c in rows}
        assert sum(c.low + n == 8 * c.n for c in rows) == 1
        assert any(c.first == 0 for c in rows) and any(
            c.first == c.n + 255 for c in rows
        )
    with pytest.raises(ValueError):
        testbed.panel((*testbed.HELD, cases[0].n))


def test_changed_nibbles_ranks_compensations_and_signs_are_rejected():
    c = testbed.panel(testbed.HELD)[1]
    packet, answer = testbed.fixture(c)
    assert testbed.cross(c, packet, answer)
    start = len(c.header())
    second = start + testbed.SLAB
    at = second + testbed.SLAB

    def flip(data, i, mask):
        return data[:i] + bytes([data[i] ^ mask]) + data[i + 1 :]

    for i, mask in (
        (0, 1),
        (start + 4, 1),
        (start + 8, 1),
        (start + 16, 16),
        (second + 16, 1),
        (at + 2, 1),
        (at + 16, 128),
    ):
        with pytest.raises(ValueError):
            testbed.cross(c, flip(packet, i, mask), answer)
    for wrong in (
        answer[:-1],
        answer + b"\0",
        answer[-4096:] + answer[:-4096],
        flip(answer, 0, 1),
    ):
        with pytest.raises(ValueError):
            testbed.cross(c, packet, wrong)
    with pytest.raises(ValueError):
        testbed.cross(c, packet[:-1], answer)
