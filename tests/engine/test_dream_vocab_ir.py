"""Bounded generation, integer safety and independent layout reconstructions."""

from dataclasses import replace
from itertools import product

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_vocab_cpu as build
from lab.portable_gpu import dream_vocab_ir as ir
from lab.portable_gpu import dream_vocab_plan as proposal


def test_reference_signed_extrema_fit_both_accumulation_contracts():
    limits = ir.bounds()
    assert limits["pair"] == 2 * 63 * 128 < 2**15
    assert (
        (limits["weighted_lane"] + limits["bias_lane"]) * 8
        == (63 + 32) * 128 * 128 * 256
        < 2**31
    )
    for q, b, s in product((-32, 31), (-128, 127), (-128, 127)):
        assert abs(256 * ((q + 32) * b * s - 32 * b * s)) <= 8 * (
            limits["weighted_lane"] + limits["bias_lane"]
        )


def test_lanes_preserve_all_nibble_positions_and_both_dot_product_orders():
    # Build packed bytes from the scalar 6-bit format without using the
    # generator's offsets. Exercise every code at every one of 256 locations.
    for phase in range(64):
        scalar = [(i * 31 + phase * 13) % 64 for i in range(256)]
        low = bytearray(128)
        high = bytearray(64)
        q = [(i * 29 + phase) % 256 - 128 for i in range(256)]
        scales = [(j * 79 + phase) % 256 - 128 for j in range(16)]
        for t, code in enumerate(scalar):
            low[t // 128 * 64 + t % 64] |= (code & 15) << (4 * ((t // 64) % 2))
            high[t // 128 * 32 + t % 32] |= (code >> 4) << (2 * ((t // 32) % 4))
        for plan in ir.universe():
            got = [None] * 256
            channels = [0] * 8
            for slab in plan.schedule():
                for h, root in enumerate(slab["activations"]):
                    for j in range(32):
                        value = (low[slab["low"][h] + j] >> slab["low_right"][h]) & 15
                        value |= (
                            (high[slab["high"] + j] >> slab["high_right"][h]) & 3
                        ) << 4
                        i = root + j
                        assert got[i] is None
                        got[i] = value
                        weight = slab["scale_indices"][2 * h + j // 16]
                        channels[j // 4] += value * scales[weight] * q[i]
            assert got == scalar
            for j in range(8):
                channels[j] -= 32 * sum(
                    q[t] * scales[t // 16] for t in range(32 * j, 32 * j + 32)
                )
            reference = [
                sum(
                    scalar[t] * scales[t // 16] * q[t]
                    for t in range(256)
                    if t % 32 // 4 == lane
                )
                - 32
                * sum(q[t] * scales[t // 16] for t in range(lane * 32, lane * 32 + 32))
                for lane in range(8)
            ]
            assert channels == reference
            assert sum(channels) == sum(
                (scalar[t] - 32) * q[t] * scales[t // 16] for t in range(256)
            )


def test_kernel_sources_and_witnesses_are_frozen_by_the_discovered_program():
    v = ir.universe()
    out = ir.build(v)
    assert sha(out) == build.CPP and len({p.symbol for p in v}) == 8
    for p, w in product(v, (False, True)):
        tag = ir.signature(p, w)
        assert out.count(f"return {tag}U;".encode()) == 1
    assert out.count(b"return full_") == 16
    assert out.count(b"narrow<") == 6
    assert b"wide(" not in out
    assert build.CPP in build.compiler() and build.C in build.compiler()
    for changed in (v[::-1], v[1:], (v[1], *v[1:]), (*v[:-1], False)):
        with pytest.raises(ValueError):
            ir.build(changed)
    for field in ("pairing", "scales", "contract"):
        with pytest.raises(ValueError):
            replace(v[0], **{field: "; abort()"})
    with pytest.raises(ValueError):
        build.inject(b"invalid predecessor")
    with pytest.raises(ValueError):
        proposal.select({}, {})
