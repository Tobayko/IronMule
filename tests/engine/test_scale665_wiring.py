"""Prove complete bit coverage without invoking a compiler or running a device kernel."""

from itertools import product

import pytest

from ironmule import expert_scale_wiring as bits
from lab.portable_gpu import dream_scale665_cuda as cuda
from lab.portable_gpu import dream_scale665_flow as flow


def test_minimum_wiring_retains_ties_and_all_zero_selectors():
    assert [bits.search(i)[1] for i in range(4)] == [65, 64, 64, 65]
    assert [bits.search(i)[0][0].name for i in range(4)] == [
        "mask",
        "permute",
        "permute",
        "shift",
    ]
    for i in range(4):
        op = bits.search(i)[0]
        assert bits.prove(i, op)
        for b in range(256):
            sample = (0x510082FF & ~(255 << (8 * i))) | b << (8 * i)
            assert op[0].run(sample) == b
    for i, x, y, z in product((1, 2), range(4, 8), range(4, 8), range(4, 8)):
        s = i + (x << 4) + (y << 8) + (z << 12)
        for a, b, v in (("R0", "RZ", s), ("RZ", "R0", s ^ 0x4444)):
            assert flow.selector(["R1", a, hex(v), b]) == (i, "R0")
    for selector in (0x5410, 0x4440, 0x4443, 0x4449, 0x4841, 0x0441, 0x4411, 0xFFFF):
        with pytest.raises(ValueError):
            flow.selector(["R1", "R0", hex(selector), "RZ"])
    with pytest.raises(ValueError):
        flow.selector(["R1", "R0", "0x4441", "R5"])
    for value in (True, -1, 8, 2.0):
        with pytest.raises(ValueError):
            bits.panel(value)
    with pytest.raises(ValueError):
        bits.extract("untrusted", 2)


def test_header_faces_and_one_bit_changes_are_conserved_before_multiplication():
    trials = [cuda.proof(a) for a in cuda.arms()]
    assert len({r["oracle"] for r in trials}) == 1 and all(
        r["cases"] == 130 for r in trials
    )
    assert len({r["equations"] for r in trials}) == 8
    for a in cuda.arms():
        assert a.wire()["forecast"] == 4 * a.index.bit_count()
        for word in (0, 1, 0x7E00, 0x8000, 0xFFFC, 0xFFFF):
            raw = (
                word.to_bytes(2, "little")
                + (word ^ 0xFFFF).to_bytes(2, "little")
                + b"\xc1" * 4
                + b"\x82" * 4
                + b"\xba" * 4
            )
            output = cuda.independent(a, raw)
            assert output == bytes([1] * 4 + [2] * 4 + [58] * 4 + [43] * 4) + raw[:4]
        with pytest.raises(ValueError):
            cuda.independent(a, bytes(15))
