"""Prove the two decompositions of a row after the column displacement move.

The paired packet and header each form an expert term. The ordinary
tile instead uses the expert multiplied by the number of Q4_K blocks.
No other instruction stream is admitted by this descriptor reader.
"""

from ironmule._experience_store import encode, sha

from . import dream_pairs490_machine as previous
from .dream_match import need

OPERATIONS = "ed330930b4761ae64e05e2d09c0deedb4368c458b353d2945e3dc71bba0cb5d3"


def preserve(rows, first, stop, reg):
    for _, op, args in rows[first:stop]:
        if op.startswith(("STS", "ISETP.")):
            continue
        need(bool(args), "unknown destination")
        dst = args[1] if args[0].startswith("P") and len(args) > 1 else args[0]
        if not previous.REG.fullmatch(dst):
            continue
        pos = int(dst[1:])
        words = (
            4
            if op.endswith(".128")
            else 2
            if op.startswith(("IMAD.WIDE", "CS2R", "LDG.E.64"))
            else 1
        )
        need(not pos <= reg < pos + words, "overwritten row input")


def affine(rows):
    # Both starts are pinned before use, not inferred from a plausible output.
    expected = {
        42: ("", "ISETP.GT.U32.AND", ["P1", "PT", "R78", "0x8", "PT"]),
        45: ("", "SEL", ["R28", "RZ", "0x8", "!P1"]),
        46: ("", "IMAD.IADD", ["R12", "R4", "0x1", "-R28"]),
        47: ("@P1", "IADD3", ["R78", "R78", "-0x8", "RZ"]),
        55: ("", "SEL", ["R2", "RZ", "0x20", "!P1"]),
        57: ("", "S2R", ["R13", "SR_CTAID.Y"]),
        69: ("", "IMAD", ["R3", "R9", "0x200", "R2"]),
        77: ("", "IMAD", ["R0", "R13", "0x40", "R2"]),
        81: ("", "IMAD", ["R13", "R13", "0x40", "R3"]),
        85: ("", "IMAD.SHL.U32", ["R13", "R13", "0x8", "RZ"]),
        87: ("", "IMAD", ["R2", "R9", "0x200", "R0"]),
        118: ("", "IMAD", ["R2", "R2", "0x8", "R5"]),
        1043: ("", "IMAD.SHL.U32", ["R10", "R9", "0x1000", "RZ"]),
        1044: ("", "S2R", ["R11", "SR_CTAID.Y"]),
        1068: ("", "IMAD", ["R8", "R11", "0x200", "R10"]),
        1071: ("", "IMAD.WIDE", ["R6", "R8", "0x90", "RZ"]),
    }
    need(all(rows[k] == v for k, v in expected.items()), "changed expert equation")
    for start, stop, reg in (
        (41, 87, 9),
        (41, 42, 78),
        (41, 46, 4),
        (56, 77, 2),
        (58, 81, 13),
        (70, 81, 3),
        (78, 87, 0),
        (82, 85, 13),
        (88, 118, 2),
        (1033, 1043, 9),
        (1044, 1068, 10),
        (1045, 1068, 11),
        (1069, 1071, 8),
    ):
        preserve(rows, start, stop, reg)
    need(all(args[0] != "P1" for _, _, args in rows[43:55]), "changed owner")
    for expert in range(256):
        for tile in range(8):
            row = expert * 512 + tile * 64
            single = (expert * 4096 + tile * 512) * 144
            need(
                single == row * 8 * 144 and single + 512 * 144 <= 256 * 512 * 8 * 144,
                "escaped plain slot",
            )
            for half in (0, 32):
                a = (tile * 64 + (expert * 512 + half)) * 8
                b = (expert * 512 + (tile * 64 + half)) * 8
                need(
                    a == b == (row + half) * 8 and b + 32 * 8 <= (row + 64) * 8,
                    "escaped paired slot",
                )
    return "R9"


def decode(rows):
    need(
        type(rows) is list and len(rows) == 2040 and sha(encode(rows)) == OPERATIONS,
        "unbound dispatch",
    )
    need(
        type(rows) is list
        and rows[:5] == previous.HEAD
        and rows[8] == ("@!P0", "EXIT", [""]),
        "changed address",
    )
    matches = [
        i
        for i, (_, _, args) in enumerate(rows[:64])
        if any(x.startswith("SR_TID") for x in args)
    ]
    need(matches and min(matches) == 41, "unknown scope")
    stop = min(matches)
    cond, op, args = rows[stop - 2]
    need(
        not cond
        and op == "ISETP.NE.AND"
        and args[:2] == ["P0", "PT"]
        and args[3:] == ["RZ", "PT"]
        and previous.REG.fullmatch(args[2]),
        "different selection",
    )
    tail = rows[stop - 1]
    need(tail[:2] == ("@!P0", "BRA") and len(tail[2]) == 1, "lost dispatch")
    fall = int(tail[2][0], 0)
    need(fall % 16 == 0 and 16 * stop < fall < 16 * len(rows), "wrong branch")
    need(fall // 16 == 1033 and args[2] == "R78", "wrong branch owner")
    expert = affine(rows)
    ops = []
    offsets = []
    legacy = -1
    for i, (pred, kind, operands) in enumerate(rows[:stop]):
        changed = list(operands)
        need(pred in ("", "@P0", "@!P0"), "unknown predicate")
        if kind in previous.LOAD:
            m = previous.root.MEMORY.fullmatch(operands[1])
            need(
                m and m[1] == "2" and len(operands) == 2 and not pred,
                "wrong table load",
            )
            offset = int(m[2] or "0", 0)
            need(
                offset in (0, 4, 8, 12) and (kind == "LDG.E.CONSTANT" or offset == 0),
                "invalid address",
            )
            if offset == 0:
                legacy = i
            offsets.append(offset)
            changed[1] = offset // 4
        if kind == "BRA":
            offset = int(operands[-1], 0)
            need(
                len(operands) in (1, 2)
                and offset % 16 == 0
                and i < offset // 16 < len(rows),
                "loop or unbound branch",
            )
            to = offset // 16
            if to >= stop:
                need(
                    (i == stop - 1 and to == fall // 16) or rows[to] == previous.TRAP,
                    "unknown side exit",
                )
                to = -1 if i == stop - 1 else -2
            changed[-1] = to
        if kind == "BPT.TRAP":
            need(rows[i] == previous.TRAP, "unknown trap")
        need(i < 5 or all("SR_" not in t for t in operands), "lane-dependent path")
        ops.append((pred[1:], kind, tuple(changed)))
    need(offsets == [8, 4, 12, 0] and legacy >= 10, "different descriptor fields")
    return previous.Program(tuple(ops), expert, args[2], legacy)
