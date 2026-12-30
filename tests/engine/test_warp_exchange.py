"""Producer ownership must survive all paired permutations and lane changes."""

from collections import Counter
from itertools import permutations

import pytest

from ironmule import warp_exchange as exchange


def _direct(bits, lane):
    return sum(((lane >> j) & 1) << i for i, j in enumerate(bits))


def test_each_possible_coefficient_has_eight_correct_consumers():
    # This oracle inverts a direct lane table, never the compiler's mask expressions.
    checked = denied = 0
    for bits in permutations(range(5)):
        if bits[0]:
            with pytest.raises(ValueError):
                exchange.Schedule(bits)
            denied += 1
            continue
        schedule = exchange.Schedule(bits)
        physical = [_direct(bits, lane) for lane in range(32)]
        assert sorted(physical) == list(range(32))
        for warp in range(8):
            assert [schedule.row(warp * 32 + i) for i in range(32)] == [
                16 * warp + k // 2 for k in physical
            ]
        visits = Counter()
        for lane in range(32):
            for l in range(4):
                out = lane // 4 + 8 * (l // 2)
                for g in range(8):
                    source = schedule.supplier(lane, l // 2, g // 4)
                    assert source == physical.index(2 * out + g // 4)
                    visits[source, g % 4] += 1
        assert len(visits) == 128 and set(visits.values()) == {8}
        checked += 1
    assert (checked, denied) == (24, 96)


def test_backward_synthesis_derives_the_minimum_index_code_without_relying_on_old_assignment():
    before = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]
    for control in (before, list(range(16))):
        result = exchange.synthesize(control)
        assert not result["authorized"] and not result["device_execution"]
        assert result["previous"]["rows"] == [x for y in control for x in (y, y)]
        assert result["chosen"]["consumer_terms"] == [[28, 0]]
        assert result["costs"][0][0] < result["costs"][1][0]
        assert result["coverage"] == {"terms": 8192, "pairs": 1024, "fanout": 8}


def test_mixed_warp_and_unlowerable_row_map_are_refused():
    for bits in ((False, 1, 2, 3, 4), (0, 1, 3, 3, 4), (0, 1, 2, 4, 5), (0, 1, 2, 3)):
        with pytest.raises(ValueError):
            exchange.Schedule(bits)
    for rows in (
        [1, 0, *range(2, 16)],
        [0] * 16,
        list(range(17)),
        [False, *range(1, 16)],
    ):
        with pytest.raises(ValueError):
            exchange.from_rows(rows)
    schedule = exchange.Schedule((0, 2, 3, 4, 1))
    for payload in ((32, 0, 0), (-1, 0, 0), (1, False, 1), (3, 1, 2)):
        with pytest.raises(ValueError):
            schedule.supplier(*payload)


def test_wrong_lane_on_only_one_consumer_is_detected_before_any_broadcast(monkeypatch):
    s = exchange.Schedule((0, 1, 2, 3, 4))
    original = s.supplier

    def changed(self, lane, high, half):
        return original(lane, high, half) ^ int((lane, high, half) == (31, 1, 1))

    monkeypatch.setattr(exchange.Schedule, "supplier", changed)
    with pytest.raises(ValueError):
        exchange.validate(s)
