"""Verify the alternate factorization of the expert's row base.

The prefix executes unchanged in the original descriptor interpreter.
Only this exact physical program also has an expert-times-4096 address
on its single path. Require a live def-use chain and the exact row delta.
"""

from ironmule._experience_store import encode, sha

from . import dream_pairs490_machine as previous
from .dream_match import need

OPERATIONS = "03a10ef36c3695c663b5ad06fe95c07832226fa4534a8c66668caa1644823caa"


def affine(rows, start, expert):
    need(
        start == 1036
        and expert == "R7"
        and rows[start + 10] == ("", "IMAD.SHL.U32", ["R10", expert, "0x1000", "RZ"])
        and rows[start + 11] == ("", "S2R", ["R11", "SR_CTAID.Y"])
        and rows[start + 36] == ("", "IMAD", ["R6", "R11", "0x200", "R10"])
        and rows[start + 40] == ("", "IMAD.WIDE", ["R6", "R6", "0x90", "RZ"]),
        "changed expert extent",
    )
    for first, last, reg in ((0, 10, 7), (11, 36, 10), (12, 36, 11), (37, 40, 6)):
        for _, op, args in rows[start + first : start + last]:
            if op.startswith(("STS", "ISETP.")):
                continue
            if not args:
                continue
            dst = args[1] if args[0].startswith("P") and len(args) > 1 else args[0]
            if not previous.REG.fullmatch(dst):
                continue
            pos = int(dst[1:])
            words = 4 if op.endswith(".128") else 2 if op.startswith("IMAD.WIDE") else 1
            need(not pos <= reg < pos + words, "overwritten route")
    for e in range(256):
        for tile in range(8):
            origin = (e * 0x1000 + tile * 0x200) * 0x90
            need(
                origin == (512 * e + tile * 64) * 8 * 144
                and origin + 512 * 144 <= 256 * 512 * 8 * 144,
                "escaped single tile",
            )
    return expert


def decode(rows):
    need(
        type(rows) is list and len(rows) == 2048 and sha(encode(rows)) == OPERATIONS,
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
    expert = previous._expert(rows, stop, "0x200")
    need(expert == affine(rows, fall // 16, expert), "different expert")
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
        if kind == "BPT.previous.TRAP":
            need(rows[i] == previous.TRAP, "unknown trap")
        need(i < 5 or all("SR_" not in t for t in operands), "lane-dependent path")
        ops.append((pred[1:], kind, tuple(changed)))
    need(offsets == [8, 4, 12, 0] and legacy >= 10, "different descriptor fields")
    return previous.Program(tuple(ops), expert, args[2], legacy)
