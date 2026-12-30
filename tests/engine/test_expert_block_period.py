"""An address permutation cannot silently reinterpret an existing plane."""

from itertools import permutations

import pytest

from ironmule import expert_block_period as period


def test_minimal_packet_moves_and_boundary_cycles_for_all_proposals():
    legal = period.choices()
    assert len(legal) == 12 and len(period.programs()) == 24
    assert {v.order for v in period.programs()} == set(
        permutations(("data1", "meta1", "data0", "meta0"))
    )
    assert [v.offsets for v in legal[:2]] == [(0, 16, -128, 0), (128, -16, 0, 0)]
    assert all(v.score[:3] == (9, 8, 16) for v in legal[:2])
    assert all(v.score[0] > 9 for v in legal[2:])
    for proposal in period.programs():
        for j in (0, 1, 3, 2046, 2047):
            words = list(range(18 * j, 18 * (j + 1)))
            for reverse in (False, True):
                placed = words.copy()
                for path in proposal.cycles(reverse):
                    for i, p in enumerate(path):
                        placed[p] = words[path[i - 1]]
                for i, v in enumerate(words):
                    assert 18 * j + placed.index(v) == proposal.translate(
                        18 * j + i, reverse=reverse
                    )
                words = placed
            assert words == list(range(j * 18, j * 18 + 18))
        for bad in (-1, True, 0.0, 36864):
            with pytest.raises(ValueError):
                proposal.translate(bad)


def test_reject_shifted_overlapping_or_wrongly_typed_planes_before_access():
    a, b = period.choices()[:2]
    base = 1 << 18
    end = base + 589824
    for phase in range(0, 128, 16):
        for slot in (0, 1):
            planes = [base, end + 128]
            planes[slot] += phase
            if phase % 32:
                with pytest.raises(ValueError):
                    period.require_layout(a, tuple(planes), a.fingerprint)
            else:
                assert (
                    period.require_layout(a, tuple(planes), a.fingerprint) == a.offsets
                )
    for p, q, key in (
        (a, (base, end - 32), a),
        (a, (0, end), a),
        (b, (base, end), a),
        (a, (base, 2**64 - 32), a),
        (period.ORIGINAL, (base, end), period.ORIGINAL),
    ):
        with pytest.raises(ValueError):
            period.require_layout(p, q, key.fingerprint)
    assert period.payback(18)["net"] == 0 and period.payback(19)["net"] == 4096


def test_the_traffic_model_rejects_unproven_origin_and_uses_no_header_discount():
    for paired in (True, False):
        old = period.prices(period.ORIGINAL, paired, 0)
        for option in period.choices():
            planned = period.prices(option, paired, 0)
            assert planned[0] == old[0] and planned[1][0] == 32768 == old[1][0] - 4096
            assert planned[1][1] == 14336 and old[1][1] == 15360
            assert (
                period.prices(option, paired, 16)[1][0]
                > period.prices(period.ORIGINAL, paired, 16)[1][0]
            )
    for phase in (-16, 1, True, 128):
        with pytest.raises(ValueError):
            period.prices(period.ORIGINAL, False, phase)
