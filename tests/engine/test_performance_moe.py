"""Check the predictive model against exact finite distributions and extremes."""

from dataclasses import replace
from fractions import Fraction
from math import comb

import pytest

from ironmule import performance_moe as m
from ironmule.performance_work import Batch, Projection

DEVICE = "1" * 64
MODEL = "2" * 64
B = Batch(MODEL, "3" * 64, ((11, 0, False),))
P = Projection(256, 64, 2, "Q4_K", 5, 2)
H = (0, 1, 3, 7, 11)


def test_partial_reuse_matches_full_binomial_pmf_without_independent_expert_slots():
    x = m.learn(DEVICE, P, 7, ((B, H),))
    for n in (1, 7, 8, 9, 16, 19, 55, 110):
        batch = Batch(MODEL, "4" * 64, ((n, 0, False),))
        for width in (1, 2, 7, 8, 16):
            panel = m.estimate(batch, P, width, device="5" * 64, prior=x)
            active, tiles = Fraction(), Fraction()
            for h in H:
                p = Fraction(h, 11)
                for j in range(1, n + 1):
                    q = comb(n, j) * p**j * (1 - p) ** (n - j)
                    active += q
                    tiles += q * ((j + width - 1) // width)
            assert panel["expected_active"] == pytest.approx(float(active), abs=1e-12)
            assert panel["expected_tiles"] == pytest.approx(float(tiles), abs=1e-12)
            assert panel["bytes_if_read_once_per_tile"] == pytest.approx(
                144 * 64 * 2 * float(tiles)
            )
            assert (
                panel["permission"] is False and panel["measured_device_bytes"] is None
            )
            assert panel["foreign_device"] is True


def test_concentration_and_long_unseen_prefills_do_not_overflow_or_invent_traffic():
    x = m.learn(DEVICE, P, 1, ((B, (11, 0, 0, 0, 11)),))
    for n in (1, 16, 131079, 2**24):
        q = Batch(MODEL, "4" * 64, ((n, 0, False),))
        pin = m.estimate(q, P, 8, device=DEVICE, prior=x)
        assert pin["expected_active"] == 2
        assert pin["expected_tiles"] == 2 * ((n + 7) // 8)
        warm = m.estimate(q, P, 8, device=DEVICE)
        assert 2 - 1e-8 <= warm["expected_active"] <= 5
        assert (
            warm["expected_active"]
            <= warm["expected_tiles"]
            <= warm["tile_bounds"][1] + 1e-8
        )
        assert 0 < warm["estimated_useful_slot_fraction"] <= 1 + 1e-8


def test_mixed_models_bad_counts_and_reused_examples_cannot_support_a_prediction():
    x = m.learn(DEVICE, P, 7, ((B, H),))
    switched = replace(B, model="9" * 64, workload="5" * 64)
    decode = replace(B, workload="6" * 64, requests=((1, 11, True),))
    for rows in (
        ((B, H), (B, H)),
        ((B, H), (switched, H)),
        ((B, (0, 0, 3, 8, 12)),),
        ((B, (0, 1, 2, 7, 11)),),
        ((B, H), (decode, (1, 1, 0, 0, 0))),
    ):
        with pytest.raises(ValueError):
            m.learn(DEVICE, P, 7, rows)
    for batch in (B, switched, decode):
        with pytest.raises(ValueError):
            m.estimate(batch, P, 8, device=DEVICE, prior=x)
    with pytest.raises(ValueError):
        replace(x, counts=(0, True, 3, 7, 11))
    with pytest.raises(ValueError):
        m.estimate(
            replace(B, workload="7" * 64),
            replace(P, top_k=3),
            8,
            device=DEVICE,
            prior=x,
        )
