"""Check both packet domains, including the last byte and invalid alternatives."""

from itertools import product

import pytest

from ironmule import expert_row_bases as bases
from lab.portable_gpu import dream_tensor628_cuda as study


def test_minimal_anchors_valid_offsets_and_guarded_lanes():
    legal = bases.candidates()
    assert len(legal) == len(set(legal)) == 15
    for bits, run in ((15, 2), (16, 4)):
        rows = bases.select(bits)
        assert tuple(i for i, _ in rows) == tuple(j // run * run for j in range(4))
        for t, step, k in product(range(256), range(4), range(8)):
            i, offset = rows[step]
            assert offset < 1 << bits and offset >= 0
            src = bases.packets.source(bases.LAYOUT, t, i, k)
            dst = bases.packets.source(bases.LAYOUT, t, step, k)
            assert src[0] == dst[0] and src[1] + offset == dst[1]
    result = [study.proof(a) for a in study.arms()]
    assert all(
        r["slots"] == 1024
        and r["packets_checked"] == 16777216
        and r["last"] == 150994943
        for r in result
    )
    assert len({tuple(a.wire().values()) for a in study.arms()}) == 8
    for bits in (True, 15.0, 14, 17, 0):
        with pytest.raises(ValueError):
            bases.proof(bits)


def test_tight_activation_division_rejects_bad_lanes():
    for size in (2, 3, 7, 9, 18, 36, 72, 80, 252, 512, 1024):
        m, k = bases.divider(size)
        assert all(m * v >> k == v // size for v in range(2 * size))
        # ceil(2^s / size) is the smallest multiplier that can work at v=size.
        for s in range(k):
            minimum = ((1 << s) + size - 1) // size
            assert minimum * (size - 1) >> s or minimum * (2 * size - 1) >> s >= 2
    mul, shift = bases.divider(72)
    assert bases.packet_indices(144, mul, shift) == tuple(
        divmod(t, 72) for t in range(144)
    )
    for delta in (-1, 1):
        for args in (
            (144 + delta, mul, shift),
            (144, mul + delta, shift),
            (144, mul, shift + delta),
            (144, 1 << 31, shift),
        ):
            with pytest.raises(ValueError):
                bases.packet_indices(*args)
