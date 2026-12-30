"""Prove dispatch equivalence without substituting instructions in a replay."""

from ironmule._experience_store import encode, sha

from . import dream_tensor617_route as parent
from . import dream_tensor632_full as full
from .dream_match import need

ALT = 1033
FIRST = 1044
FOLD = 2018
WORDS = 2760
SPLIT = "0f5aa1a48faaeac1f4a3f0819c13e079aa3327c9bb6c0be7e53f300af5b58234"


def width(rows):
    need(sha(encode(rows[ALT : FIRST + 1])) == SPLIT, "unknown joint decision")
    need(
        rows[FIRST] == ("@!P1", "BRA", ["P2", hex(FOLD * 16)])
        and rows[FOLD - 1] == ("", "EXIT", [""])
        and rows[FIRST + 1] == ("@P0", "LDG.E.CONSTANT", ["R16", "[R14.64]"])
        and rows[FOLD] == ("@P0", "LDG.E.CONSTANT", ["R14", "[R14.64]"]),
        "wrong split",
    )
    return FOLD


def affine(rows):
    expected = {
        1049: ("", "S2R", ["R12", "SR_CTAID.Y"]),
        1055: ("", "IMAD.SHL.U32", ["R7", "R7", "0x1000", "RZ"]),
        1073: ("", "IMAD", ["R8", "R12", "0x200", "R7"]),
        1077: ("", "IMAD.WIDE", ["R8", "R8", "0x90", "RZ"]),
        2021: ("", "IMAD.SHL.U32", ["R13", "R7", "0x1000", "RZ"]),
        2022: ("", "S2R", ["R8", "SR_CTAID.Y"]),
        2044: ("", "IMAD", ["R21", "R8", "0x200", "R13"]),
        2048: ("", "IMAD", ["R17", "R8", "0x200", "R15"]),
        2070: ("", "IMAD", ["R9", "R8", "0x8", "R21"]),
        2123: ("", "IMAD.WIDE", ["R16", "R21", "0x90", "RZ"]),
    }
    need(all(rows[k] == v for k, v in expected.items()), "changed single address")
    for start, stop, reg in (
        (1033, 1045, 7),
        (1036, 1043, 5),
        (1045, 1055, 7),
        (1050, 1073, 12),
        (1056, 1073, 7),
        (1074, 1077, 8),
        (2018, 2021, 7),
        (2022, 2044, 13),
        (2023, 2048, 8),
        (2045, 2123, 21),
    ):
        parent.parent.preserve(rows, start, stop, reg)
    return 256 * 8


def compare(rows, original):
    need(
        type(rows) is list
        and len(rows) == WORDS
        and sha(encode(rows)) == full.WORDS
        and sha(encode(original)) == parent.full.WORDS,
        "unknown stream",
    )
    need(rows[:ALT] == original[:ALT], "different paired or legacy decision")
    # The only change before the width branch is a temporary used to
    # scale the ID address by four. Both live outcomes use that address.
    expected = original[ALT:FIRST]
    updated = rows[ALT:FIRST]
    need(
        [
            i + ALT
            for i, (l, r) in enumerate(zip(expected, updated, strict=True))
            if l != r
        ]
        == [1035, 1043],
        "different predicate chain",
    )
    for i in (1035, 1043):
        q, op, args = original[i]
        need(
            args.count("R17") == 1
            and rows[i] == (q, op, ["R5" if v == "R17" else v for v in args]),
            "unknown ID scaling",
        )
    need(width(rows) == FOLD and affine(rows) == 2048, "unknown owner")
    # All operations executed by the descriptor observer are byte-identical.
    # Re-evaluate the entire descriptor and width domain on that common prefix.
    checked = parent.observe(original)
    need(
        checked["at"] == 40
        and checked["next"] == FIRST
        and checked["branch_to"] == 2036
        and checked["expert"] == 7
        and checked["decision"] == 78,
        "incompatible observer",
    )
    return checked | {
        "branch_to": FOLD,
        "source": full.WORDS,
        "control": parent.full.WORDS,
        "id_scale": 5,
        "common": ALT,
        "unchanged_control": sha(encode(rows[:ALT])),
        "service": False,
        "grant": False,
    }
