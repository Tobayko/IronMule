"""Audit the bit map, all clock assignments and absence of permission."""

from __future__ import annotations

import pytest

from lab.portable_gpu import dream_factor_host_review as review

p, h = review.program, review.host


def _simulate(header):
    # Simulate the 16-bit SIMD shift before each byte shuffle.
    output = [0] * 16
    for shift, index, mask in p.recipe():
        word = b"".join(
            (int.from_bytes(header[j : j + 2], "little") >> shift).to_bytes(2, "little")
            for j in range(0, 16, 2)
        )
        for k, pos in enumerate(index):
            value = (0 if pos == -1 else word[pos]) & mask[k]
            assert not output[k] & value
            output[k] |= value
    return bytes(output)


def test_all_header_bit_paths_and_interference_between_adjacent_bytes():
    assert [s for s, _, _ in p.recipe()] == [0, 2, 4]
    for v in [
        *(1 << j for j in range(128)),
        0,
        2**128 - 1,
        *(int(h.d.digest(bytes([j])), 16) % 2**128 for j in range(64)),
    ]:
        raw = v.to_bytes(16, "little")
        assert p.unpack(raw) == _simulate(raw)
    with pytest.raises(ValueError):
        p.unpack(bytes(15))
    assert h.d.digest(p.source()) == h.SOURCE


def test_each_control_position_survives_the_public_order_reconstruction():
    for i in range(16):
        for part in (None, 0, 1):
            order = h.schedule(i, part)
            fields = review.fixed(i, part, "1" * 64)
            assert fields["order"] == h.d.digest(order)
            assert len(order) == {None: 5, 0: 125, 1: 149}[part]
    assert set(h.PANELS) == set(range(16))
