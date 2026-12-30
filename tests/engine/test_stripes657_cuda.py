"""Prove a complete address transform before a generated panel can execute."""

from dataclasses import replace

import pytest

from ironmule import expert_stripe_device as device
from lab.portable_gpu import dream_stripes657_cuda as design


def test_all_layouts_preserve_every_signed_position_and_inverse():
    views = set()
    for arm in design.arms():
        proof = design.proof(arm)
        assert proof["logical_addresses"] == 18874368
        assert proof["program"]["layout"] == arm.shape.identity()
        views.add(proof["equations"])
        assert [x[2] for x in design.edits(arm)][:12] == [
            2,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            2,
            2,
        ]
        for head in (False, True):
            for pair in (False, True):
                path = device.Path(arm.shape, head, pair)
                # Independent check at both possible CTA offsets in the final expert.
                for first in (0, 512 - path.height):
                    offset = (255 * 512 + first) * 8
                    for row in (0, path.height - 1):
                        for k in (0, 1, 6, 7):
                            for j in (0,) if head else (0, 7):
                                slots = {
                                    "offset_x": offset,
                                    "k": k,
                                    "row": row,
                                    "chunk": j,
                                }
                                value, terms = path.terms()
                                for key, mask, shift, scale in terms:
                                    arg = slots[key]
                                    value += (
                                        (arg & mask if mask else arg) >> shift
                                    ) * scale
                                expected = arm.shape.packet(
                                    first + row, k, j + int(not head)
                                )
                                assert value - 255 * 589824 == 16 * expected
    assert len(views) == 8


def test_stripe_generator_cannot_override_the_kernel_contract():
    arm = design.arms()[0]
    for bad in (-1, True, 8, 2.0):
        with pytest.raises(ValueError):
            design.Variant(bad)
    path = device.Path(arm.shape, True, False)
    with pytest.raises(ValueError):
        replace(path, stripe=device.layout.Stripe(16, 1, True))
    for row, k in (("x", "kb0"), ("(tid>>2)", "kb0+1")):
        with pytest.raises(ValueError):
            path.cuda(row, k)
    for wrong in ("", design._old(5), "partial source"):
        with pytest.raises(ValueError):
            design.changes(arm, wrong)
    with pytest.raises(ValueError):
        design.restore(arm, design._new(arm, 1))
