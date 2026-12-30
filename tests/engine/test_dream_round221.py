"""Protect exact reference rounding, positional coverage and all three outputs."""

from fractions import Fraction as F

import pytest

from lab.portable_gpu import dream_round221 as m


@pytest.mark.parametrize("sign", (-1, 1))
def test_round_to_even_and_exponent_carry(sign):
    unit = F(1, 2**23)
    assert m.f32(sign * (1 + unit / 2)) == sign
    assert m.f32(sign * (1 + 3 * unit / 2)) == sign * (1 + 2 * unit)
    assert m.f32(sign * (2 - unit / 2)) == sign * 2
    assert m.f32(sign * (F(1, 2) + unit / 4)) == sign * F(1, 2)
    assert m.f32(sign * F(1, 10)) == sign * F(13421773, 134217728)
    with pytest.raises(ValueError):
        m.f32(sign * F(1, 2**127))
    with pytest.raises(ValueError):
        m.f32(sign * 0.1)


def expected():
    # Fixed independent regression words. Do not construct them with the oracle.
    data = []
    for w in [0, 1]:
        for order, slots in enumerate(((0, 1, 2, 3), (2, 3, 1, 0))):
            for slot, case in enumerate(slots):
                a = "3ec00000" if case == 1 else "3e99999a"
                b = "3e999993" if case == 0 else a
                data.append(f"R {w} {order} {slot} {case}" + f" {a} {b} {a}" * 256)
    return ("\n".join(data) + "\n").encode()


def test_only_split_inexact_groups_disagree():
    x = m.audit(expected())
    assert x["outputs"] == 4096 and x["mismatches"] == 1024
    assert x["control_disagreement"] == 0 and not x["bit_identical"]
    assert not x["performance_label"] and x["answer_effect"] is None
    assert all(r["distance"] == (7 if r["case"] == 0 else 0) for r in x["rows"])
    assert m.source().count(b"void gather(") == 1


@pytest.mark.parametrize("index", [5, 6, 7, 5 + 255 * 3, 6 + 255 * 3, 7 + 255 * 3])
def test_one_bad_bit_any_path_or_channel_fails(index):
    rows = expected().splitlines(keepends=True)
    words = rows[0].split(b" ")
    words[index] = (
        b"3e999992"
        if index % 3 == 0
        else b"3e99999b" + (b"\n" if index == 772 else b"")
    )
    rows[0] = b" ".join(words)
    with pytest.raises(ValueError, match="bits"):
        m.audit(b"".join(rows))


def test_no_filtering_or_reordering_of_disagreements():
    data = expected()
    lines = data.splitlines(keepends=True)
    for wrong in (
        data[:-1],
        b"".join(lines[1:]),
        data + lines[-1],
        data.replace(lines[0], lines[1]),
        data.replace(b"3e999993", b"3e99999a"),
    ):
        with pytest.raises(ValueError):
            m.audit(wrong)
