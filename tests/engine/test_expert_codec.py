"""A signed, colliding or broken hint may never address the wrong expert."""

import pytest

from ironmule.expert_codec import Expr, Format, derive


def test_expression_language_only_accepts_typed_bounded_arithmetic():
    x = Expr("word")
    for value in (True, -1, 1 << 32, "word()", "decision;", "return", "0"):
        with pytest.raises(ValueError):
            Expr(value)
    with pytest.raises(ValueError):
        Expr("+", x, Expr(1))
    with pytest.raises(ValueError):
        Expr(">>", x, Expr(32))
    with pytest.raises(ValueError):
        Expr("<<", Expr(1), Expr("decision"))
    with pytest.raises(ValueError):
        Expr("&", Expr("==", x, x), Expr(1))


def test_integer_programs_are_closed_and_there_are_no_signed_overflows():
    programs = derive()
    assert len(programs) == 56
    assert len({fmt.key for fmt in programs}) == 56
    assert len({v.reader() for v in programs.values()}) == 28
    assert len({v.packed.cxx() for v in programs.values()}) == 28
    assert all(v.packed.maximum < 2**31 for v in programs.values())
    for item in (
        (16, False, True, False, False),
        (12, True, False, False, False),
        (15, True, False, 0, False),
        (16.0, True, False, False, False),
    ):
        with pytest.raises(ValueError):
            Format(*item)


def test_same_representation_is_independent_of_producer_and_validator():
    for fmt, program in derive().items():
        assert program.decode(0) is None
        for e, c in ((0, 0), (255, 0), (255, 16), (0, 16), (17, 1), (181, 8), (19, 9)):
            code = (e * 32 + c) if fmt.code_first else (c * 256 + e)
            mirror = (1 << fmt.bits) - 1 - code
            upper, lower = (mirror, code) if fmt.low else (code, mirror)
            expect = upper * (1 << fmt.bits) + lower
            assert program.encode(e, c) == expect
            assert program.decode(expect) == (e, c)
            assert all(program.decode(expect ^ (1 << bit)) is None for bit in range(32))
        for expert, code in ((256, 0), (True, 0), (0, 17), (-1, 16)):
            with pytest.raises(ValueError):
                program.encode(expert, code)
        for word in (-1, 1 << 32, None, True):
            with pytest.raises(ValueError):
                program.decode(word)


def test_consistent_inverse_does_not_make_an_out_of_range_decision_valid():
    for fmt, program in derive().items():
        payload = 17 if fmt.code_first else 17 * 256
        mirror = (1 << fmt.bits) - 1 - payload
        high, low = (mirror, payload) if fmt.low else (payload, mirror)
        assert program.decode((high << fmt.bits) | low) is None
