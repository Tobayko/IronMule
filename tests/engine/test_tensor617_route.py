"""Prevent permissive width dispatch and ambiguous physical extension branches."""

from itertools import product

import numpy as np
import pytest

from lab.portable_gpu import dream_tensor617_ir as ir


def test_width_truth_table_and_unsigned_underflow():
    pairs = list(
        product(
            [0, 1, 2, 3, 7, 8, 9, 16, 2**32 - 1], [0, 1, 0x10000, 0x3FFE000, 0xFFFFFFFF]
        )
    )
    n, q = np.array(pairs, dtype="<u4").T
    assert list(ir.route.project(n, q)) == [
        length in (1, 2) and bool(tag) for length, tag in pairs
    ]


def test_extension_is_limited_to_the_known_guard_and_two_views():
    instructions = ir.si.INST
    checked = refused = 0
    for n, pc, r, q in product(
        (803, 1034, 1046),
        (52, 53, 54),
        ("P0", "P1", "P2", "!P2"),
        (54, 55, 56, 1044, 1045, 1046),
    ):
        decoder = ir.Decoder(n, 118)
        for _ in range(pc):
            decoder.decode(ir.old.prefix.TRAP)
        op = ("@!P1", "BRA", [r, hex(q * 16)])
        if pc == 53 and r == "P2" and (n, q) in ((803, 55), (1046, 1045)):
            decoder.decode(op)
            row = instructions.unpack(decoder.data[-1])
            assert (
                decoder.names[-1] == "JumpWhen"
                and row[1] == 4417
                and row[4] == 322
                and row[-2] == q
            )
            checked += 1
        else:
            with pytest.raises(ValueError):
                decoder.decode(op)
            refused += 1
    assert (checked, refused) == (2, 214)
