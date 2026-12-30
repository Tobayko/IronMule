"""Fault controls must keep exactly the intended operand after relocation."""

import struct

import pytest

from lab.portable_gpu import dream_occupancy648_faults as faults


def sample(value):
    return struct.pack("<8H2I", 14, 327, 4, 0, 321, 2, value, 327, 0, 0)


def test_an_old_fault_remains_a_fault_even_if_it_changes_two_bytes():
    old, updated = sample(522), sample(521)
    for k in (328, 517):
        attacked = sample(k)
        assert faults.relocate(old, updated, attacked, True) == attacked
        with pytest.raises(ValueError):
            faults.relocate(old, updated, attacked, False)
        with pytest.raises(ValueError):
            faults.relocate(old, updated, attacked[:-1] + b"\x01", True)
    for k in (522, 521, 0, 1, 584, 65535):
        with pytest.raises(ValueError):
            faults.relocate(old, updated, sample(k), True)


def test_no_bit_loss_outside_the_operand_or_second_implicit_repair():
    old, updated = sample(522), sample(521)
    for i in range(len(old) * 8):
        mask = 1 << i

        def flip(data, n=mask):
            return (int.from_bytes(data, "little") ^ n).to_bytes(len(data), "little")

        assert faults.relocate(old, old, flip(old), False) == flip(old)
        if i // 8 in (12, 13):
            with pytest.raises(ValueError):
                faults.relocate(old, updated, flip(old), False)
        else:
            assert faults.relocate(old, updated, flip(old), False) == flip(updated)
            with pytest.raises(ValueError):
                faults.relocate(old, flip(updated), flip(old), False)
    with pytest.raises(ValueError):
        faults.relocate(old, updated[:-1], sample(328), True)


def test_added_literal_changes_the_location_but_not_the_width_fault_proof():
    old, updated = sample(522), sample(521)
    for k, prefix, trim, suffix in (
        ("uppermask04", b"12345678", 0, b""),
        ("inverse00", b"abcdefgh", 0, b""),
        ("truncated", b"", 1, b""),
        ("long", b"", 0, b"!"),
        ("mask", b"", 0, b""),
    ):
        variants = [
            prefix + b"X" + v[1 : len(v) - trim] + suffix for v in (old, updated)
        ]
        assert faults.reissued(k, old, updated, *variants, 12) == variants[1]
        assert (
            faults.reissued(k, old, old, variants[0], variants[0], None) == variants[0]
        )
        with pytest.raises(ValueError):
            faults.reissued(k, old, updated, variants[0], variants[0], 12)
        with pytest.raises(ValueError):
            faults.reissued(k, old, updated, *variants, 11)
        with pytest.raises(ValueError):
            faults.reissued(k, old, updated, variants[0], b"Y" + variants[1][1:], 12)
        with pytest.raises(ValueError):
            faults.reissued(
                "truncated" if k != "truncated" else "long", old, updated, *variants, 12
            )
