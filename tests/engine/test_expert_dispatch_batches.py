"""Stress uneven, mostly empty and previously unseen invocation shapes."""

import random
from collections import Counter

import pytest

from ironmule import expert_dispatch_batches as batches
from lab.portable_gpu import dream_tensor639_geometry as geometry


def test_order_empty_and_split_endpoints_and_lost_or_duplicated_slots():
    rng = random.Random(631)
    for size in (1, 2, 11, 12, 13, 23, 24, 25, 100, 127, 254, 256, 257, 511, 512):
        for widths in (
            (0,) * size,
            (2,) * size,
            (9,) * size,
            tuple(rng.randrange(17) for _ in range(size)),
        ):
            jobs = tuple(batches.partition(widths))
            assert batches.reconcile(widths, jobs) == sum(
                8 + 8 * (n > 8) for n in widths
            )
            assert Counter(j for _, keys in jobs for j in keys) == Counter(range(size))
            for kind, slots in jobs:
                assert list(slots) == sorted(slots) and 1 <= len(slots) <= 12
                assert all(
                    (kind == "pair") == (widths[j] > 8)
                    and (kind == "fold") == (0 < widths[j] < 3)
                    for j in slots
                )
            k, a = jobs[0]
            for first in (
                a[:-1],
                (*a, a[0]),
                (True, *a[1:]),
                (len(widths), *a[1:]),
                (a[0], a[0], *a[2:]),
            ):
                with pytest.raises(ValueError):
                    batches.reconcile(widths, ((k, first), *jobs[1:]))
            if len(a) > 1:
                with pytest.raises(ValueError):
                    batches.reconcile(widths, ((k, a[::-1]), *jobs[1:]))
    for bad in ((), (0,) * 513, (True,), (-1,), (17,), ("single",)):
        with pytest.raises(ValueError):
            tuple(batches.partition(bad))


def test_unseen_near_boundary_counts_independent_slab_address_calculation():
    for width in range(1, 17):
        pad = 4 if width <= 2 else 8 if width <= 8 else 16
        for n in {max(2, width), 37, 151, 256}:
            for offset in (0, 1, 2, 3, min(14, 8 * n - width), 8 * n - width):
                expected = sum(
                    144 * (slab * n * 8 + offset) + (16 * v if v < width * 9 else 0)
                    >= 272
                    for slab in range(16)
                    for v in range(pad * 9)
                )
                assert geometry.activation(min(offset, 2), width) == expected
