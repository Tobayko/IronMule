"""Independent byte addresses, depth planes and failure domains for J8."""

import pytest

from ironmule import expert_activation as a


def test_column_major_packets_match_independent_byte_layout():
    options = a.catalogue()
    assert len({form.expression() for form in options}) == 7
    for form in options:
        shift = form.unit.bit_length() - 1
        assert form.expression().count(f"im480_from(panel,col)>>{shift}") == 1
        for p in (0, 1):
            for col in range(72):
                assert ((288 * p + 4 * col) >> shift) * form.unit == 288 * p + 4 * col
    proof = a.proof()
    assert proof["upper_byte_exclusive"] == 2048 * 16 * 144
    assert proof["masked"] == 2 * sum(9 * i for i in range(8))
    # A column holds 144 bytes in 9 consecutive copies. Includes
    # every other tail, both ranks and the last usable base offset.
    for n in (16, 24, 104, 880, 2040, 2048):
        for other in range(1, 9):
            low = n - 8 - other
            for k in range(8):
                for t in range(144):
                    plane = 2 * k + int(t >= 72)
                    for group in range(2):
                        position = t % 72 + 72 * group
                        column, piece = divmod(position, 9)
                        valid = column + low < n
                        if not valid:
                            column = piece = 0
                        address = 144 * (plane * n + low + column) + 16 * piece
                        assert 0 <= address <= 144 * n * 16 - 16
                        for form in options:
                            assert (
                                low * 144 + 4 * form.offset(n, k, t, group, valid)
                                == address
                            )


def test_compiler_domain_rejects_bad_units_and_lane_aliases():
    for args in (
        (True, False),
        (1, 1),
        (3, True),
        (8, False),
        (0, True),
        (-1, True),
        (4, False, True),
        (2, True, True),
        (1, False, "x"),
    ):
        with pytest.raises(ValueError):
            a.Index(*args)
    form = a.catalogue()[-1]
    good = (16, 7, 143, 1, False)
    for position, bad in (
        (0, 8),
        (0, 17),
        (0, 2056),
        (0, 16.0),
        (1, True),
        (1, 8),
        (2, -1),
        (2, 144),
        (3, 2),
        (3, 0),
        (4, 0),
    ):
        args = list(good)
        args[position] = bad
        with pytest.raises(ValueError):
            form.offset(*args)
