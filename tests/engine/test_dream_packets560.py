"""A carry may be attributed only through a live 64-bit copy source."""

import pytest

from lab.portable_gpu import dream_packets560_cuda as code
from lab.portable_gpu import dream_packets560_cut as scan


def fragment():
    rows = [
        ("", "IADD3.X", ["R7", "R29", "R9", "R15", "P5", "P6"]),
        ("", "IMAD.WIDE", ["R12", "R0", "0x90", "R8"]),
        ("", "IADD3", ["R18", "P3", "R81", "R6", "RZ"]),
        ("", "IMAD.X", ["R19", "R80", "0x1", "R7", "P3"]),
        ("", "LDG.E.128", ["R24", "[R48.64]"]),
    ]
    for i, src in enumerate(
        (
            "R18.64",
            "R40.64",
            "R44.64",
            "R42.64",
            "R92.64",
            "R40.64+0x90",
            "R44.64+0x90",
            "R42.64+0x90",
        )
    ):
        rows.append(("", scan.COPY, [f"[R{82 + i % 4}]", f"[{src}]"]))
    rows.append(("", "BRA", ["0x20"]))
    return rows, {"start": 2, "end": 13, "sites": 12}


def test_the_high_carry_reaches_only_the_requested_copy():
    rows, loop = fragment()
    seen = scan.follow(rows, loop, 1)
    assert seen["address"] == 18 and seen["reg"] == 7 and seen["copy"] == 5
    with pytest.raises(ValueError):
        scan.follow(rows, loop, 2)
    for i, change in ((1, "R6"), (3, "R20"), (4, "R16"), (5, "[R88]"), (7, "[R82]")):
        rows, _ = fragment()
        rows[i][2][0] = change
        with pytest.raises(ValueError):
            scan.follow(rows, loop, 1)
    rows, _ = fragment()
    rows[2][2][1] = "P4"
    with pytest.raises(ValueError):
        scan.follow(rows, loop, 1)
    rows, _ = fragment()
    rows[1] = ("", "unknown", [])
    with pytest.raises(ValueError):
        scan.follow(rows, loop, 1)


def test_k_and_the_pointer_are_outside_static_bit_insertion():
    expr = code.expression("|")
    for op in ("+", "|"):
        assert code.expression(op).endswith(
            "((offset_x" + op + "((r&7)<<3)" + op + "((r&112)<<2))+kb0);"
        )
    assert expr.startswith("reinterpret_cast<const block_q4_K *>((r&8)?x_gate:x)+")
    with pytest.raises(ValueError):
        code.expression("^")
    with pytest.raises(ValueError):
        code.proposal({}, {}, {}, {}, b"invalid")
