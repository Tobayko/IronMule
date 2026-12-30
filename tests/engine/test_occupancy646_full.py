"""The registered switch permits exactly one changed byte at every boundary."""

import pytest

from lab.portable_gpu import dream_occupancy646_full as full


def test_the_only_allowed_byte_is_the_checked_immediate():
    # This fixture is bytes only. No target is compiled or executed here.
    expected = b"\x02\x00\x02\x00\x02"
    for i in (0, 2, 4):
        actual = expected[:i] + b"\x04" + expected[i + 1 :]
        assert full.literal(expected, actual, i, 2, 4) == i
        for bit in range(40):
            other = bytearray(actual)
            other[bit // 8] ^= 1 << (bit % 8)
            with pytest.raises(ValueError):
                full.literal(expected, bytes(other), i, 2, 4)
        for other in (actual[:-1], actual + b"\0", bytearray(actual), expected):
            with pytest.raises(ValueError):
                full.literal(expected, other, i, 2, 4)
        for bad in (-1, 5, True, False, 2.0):
            with pytest.raises(ValueError):
                full.literal(expected, actual, bad, 2, 4)


def test_an_unrelated_identical_predicate_is_not_a_legal_parent():
    source = b"template <int n>\n" + full.CUDA_LINE + b"\nreturn;\n}\n"
    forged = b"\0" * (full.SITE * 16) + full.GE
    choice = full.capacity.Bound(4, 4)
    for data in (source, source + source):
        with pytest.raises(ValueError):
            full.header(choice, data)
    with pytest.raises(ValueError):
        full.check_text(forged, forged, choice)
    with pytest.raises(ValueError):
        full.verify(b"", b"", forged, full.PTX_LINE, {}, choice)
    with pytest.raises(ValueError):
        full.select({"decision": {"bound": 4}}, {}, {})
