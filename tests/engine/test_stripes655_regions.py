"""Prevent a cheap weight traffic estimate from hiding wrong data or doubled pairs."""

import numpy as np
import pytest

from ironmule import expert_sector_layout as layout
from lab.portable_gpu import dream_stripes655_regions as model


def test_a_stripe_is_a_permutation_not_a_second_quantization():
    # 8 rows at one K; the first 128 bytes are the eight untouched headers.
    for shape in (
        layout.ORIGINAL,
        layout.Stripe(8, 1, True),
        layout.Stripe(32, 2, False),
        layout.Stripe(512, 8, True),
    ):
        stream = model.stream(shape)
        original = np.arange(36864, dtype="<u4")
        assert np.array_equal(np.sort(stream), original)
        assert np.array_equal(
            stream[np.fromiter(map(shape.forward, original.tolist()), dtype=int)],
            original,
        )
        assert np.array_equal(
            stream, np.fromiter(map(shape.inverse, original.tolist()), dtype=int)
        )
        for bad in (-1, 36864, False, 0.0, 1 << 40):
            for op in (shape.forward, shape.inverse):
                with pytest.raises(ValueError):
                    op(bad)
    assert model.stream(layout.Stripe(8, 1, True))[:8].tolist() == [
        72 * i for i in range(8)
    ]
    for args in (
        (0, 1, True),
        (7, 1, True),
        (512, 16, False),
        (8, 1, 1),
        (True, 1, True),
    ):
        with pytest.raises(ValueError):
            layout.Stripe(*args)


def test_alignment_is_a_precondition_and_duplicate_warps_are_charged():
    aligned = layout.Stripe(8, 1, True)
    address = np.argsort(model.stream(aligned)).astype("<u4")
    # Compare independently known row counts before and after the conversion.
    for paired in (False, True):
        repeated = 2 if paired else 1
        before = model.estimate(np.arange(36864, dtype="<u4"), paired, 0)
        after = model.estimate(address, paired, 0)
        assert before == ([8192 * repeated, 8192 * repeated], [36864, 15360])
        assert after == ([4096 * repeated, 1024 * repeated], [32768, 8192])
        for offset in range(16, 128, 16):
            misplaced = model.estimate(address, paired, offset)
            assert all(
                v >= x
                for a, b in zip(misplaced, after, strict=True)
                for v, x in zip(a, b, strict=True)
            )
            assert misplaced != after
        damaged = address.copy()
        damaged[0] = damaged[1]
        with pytest.raises(ValueError):
            model.estimate(damaged, paired, 0)
    with pytest.raises(ValueError):
        model.estimate(address, False, 1)


def test_dropped_or_fictitious_reads_cannot_improve_the_forecast():
    record = {
        "widths": [1] + [0] * 15 + [1],
        "writer": {"global_input": 17},
        "after": {"global_input": 17 + 16384 + 2212864},
    }
    measured = model.layer(record)
    assert measured["empty"] == measured["pair"] == 1 and measured["single"] == 0
    assert measured["resident"]["header"]["sectors"] == 8192
    for altered in ([0] * 17, record["widths"][:-1], [1] + [0] * 15 + [True]):
        with pytest.raises(ValueError):
            model.layer(record | {"widths": altered})
    costs = {s: model.OLD_H for s in layout.candidates()}
    for missing in (layout.Stripe(8, 1, True), layout.ORIGINAL):
        with pytest.raises(ValueError):
            layout.select({k: p for k, p in costs.items() if k != missing})
        with pytest.raises(ValueError):
            layout.select(costs | {missing: ((0, 512), (16384, 4096))})
