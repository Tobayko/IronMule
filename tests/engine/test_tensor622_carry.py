"""Compute the compact masked slab offsets without the closed-form predictor."""

from itertools import product

import pytest

from ironmule import expert_compact_carry as carry
from ironmule.expert_binding import Group


def test_full_first_slab_boundary_and_high_pointer_carry():
    for n, w, legacy in product((2, 3, 7, 9, 83, 205, 256), (1, 2), (False, True)):
        for origin in {0, 1, 2, 3, n * 8 - w}:
            for slot in (0, 1, 2, n + 255):
                x = Group(0, origin, slot, None, tuple(range(w)))
                by = carry.predict(n, x, 0, legacy)
                base = carry.predict(n, x, 0, legacy, incumbent=True)

                def count(capacity, n=n, origin=origin, w=w):
                    return sum(
                        144 * (slab * n * 8 + origin) + (16 * v if v < 9 * w else 0)
                        >= 272
                        for slab in range(16)
                        for v in range(9 * capacity)
                    )

                assert by.activation == count(8 if legacy else 4)
                assert base.activation == count(8)
                assert by.descriptor == 256 * (3 + legacy) * (slot >= 2)
                assert by.weights == base.weights == 10220
                assert (by.output, by.rank) == (base.output, base.rank)


def test_modes_are_exhaustive_and_have_one_compact_entry():
    for i in range(17):
        assert carry.mode(i, False) == (
            "fold" if i in (1, 2) else "pair" if i > 8 else "single"
        )
        if i <= 8:
            assert carry.mode(i, True) == "single"
        else:
            with pytest.raises(ValueError):
                carry.mode(i, True)
    for args in [(True, False), (1, 1), (17, False), (-1, True), (1.0, False)]:
        with pytest.raises(ValueError):
            carry.mode(*args)
