"""Prevent attributing a branch or table read to the wrong CTA."""

import pytest

from lab.portable_gpu import dream_pairs485_prefix as p


def test_reader_rejects_a_jump_back_instead_of_spinning():
    code = (("", "BRA", (0,)),)
    with pytest.raises(ValueError):
        p.execute(code, 0, [(0, 0, 0, 0)], 16, 0, None)


def test_descriptor_must_be_aligned_and_in_the_bound_table():
    start = (
        ("", "S2R", ("R2", "SR_CTAID.X")),
        ("", "IMAD.WIDE.U32", ("R4", "R2", "0x10", p.TABLE)),
    )
    table = [(1, 0, 8, 0), (2, 8, 13, 0x480D)]
    for offset in (-4, 2, 16):
        bad = start + (("", "LDG.E.CONSTANT", ("R3", "R4", "R5", offset)),)
        with pytest.raises(ValueError):
            p.execute(bad, 0 if offset < 0 else 1, table, 16, 0, None)
    good = start + (("", "LDG.E.CONSTANT", ("R3", "R4", "R5", 12)),)
    assert p.execute(good, 1, table, 16, 0, None)[-1] == ((2, 28),)


def test_tags_follow_the_rightmost_full_and_partial_pair():
    # The interval starts between seams with 19 items. Its first row group
    # stays separate. Only the next full descriptor and its tail are paired.
    counts = tuple([1, 19] + [19] * 6 + [18] + [0] * 247)
    table, codes = p.canonical(counts)
    expert = sorted(
        (r[1], r[2], r[3], codes[i])
        for i, r in enumerate(table)
        if r[0] == 1 and r[2] > r[1]
    )
    assert expert == [(1, 9, 0, 0), (9, 17, 0x4803, 3), (17, 20, 0x480B, 11)]
    assert {v for v in codes if v > 0} <= set(range(1, 17))
