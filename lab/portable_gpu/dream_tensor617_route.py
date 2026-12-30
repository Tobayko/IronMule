"""Prove the two SM86 branches independently of the selected CPU view.

Replay the physical prefix on all descriptor payloads. Recover R0, R4,
R6 and R7 at the second decision via separate observations of that same
program. No control transfer can write the expert or branch condition
between these instructions and the first row computations.
"""

from dataclasses import replace

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_dispatch546_binding as legacy
from . import dream_frontier584_route as parent
from . import dream_tensor616_full as full
from .dream_match import need

previous = parent.previous
SECOND = "518651e059cbab09ca3d08d0335f718a193c07d0f857485de8b4392dead3ac8a"


def affine(rows):
    # Both starts are pinned before use, not inferred from a plausible output.
    expected = {
        42: ("", "ISETP.GT.U32.AND", ["P1", "PT", "R78", "0x8", "PT"]),
        45: ("", "SEL", ["R28", "RZ", "0x8", "!P1"]),
        46: ("", "IMAD.IADD", ["R12", "R6", "0x1", "-R28"]),
        47: ("@P1", "IADD3", ["R78", "R78", "-0x8", "RZ"]),
        55: ("", "SEL", ["R2", "RZ", "0x20", "!P1"]),
        57: ("", "S2R", ["R13", "SR_CTAID.Y"]),
        69: ("", "IMAD", ["R3", "R7", "0x200", "R2"]),
        77: ("", "IMAD", ["R0", "R13", "0x40", "R2"]),
        81: ("", "IMAD", ["R13", "R13", "0x40", "R3"]),
        85: ("", "IMAD.SHL.U32", ["R13", "R13", "0x8", "RZ"]),
        87: ("", "IMAD", ["R2", "R7", "0x200", "R0"]),
        118: ("", "IMAD", ["R2", "R2", "0x8", "R5"]),
        1048: ("", "IMAD.SHL.U32", ["R7", "R7", "0x1000", "RZ"]),
        1049: ("", "S2R", ["R16", "SR_CTAID.Y"]),
        1073: ("", "IMAD", ["R8", "R16", "0x200", "R7"]),
        1076: ("", "IMAD.WIDE", ["R8", "R8", "0x90", "RZ"]),
        2040: ("", "S2R", ["R8", "SR_CTAID.Y"]),
        2046: ("", "IMAD.SHL.U32", ["R11", "R7", "0x1000", "RZ"]),
        2064: ("", "IMAD", ["R32", "R8", "0x200", "R11"]),
        2066: ("", "IMAD", ["R20", "R8", "0x200", "R13"]),
        2068: ("", "IMAD", ["R7", "R7", "0x8", "R32"]),
        2145: ("", "IMAD.WIDE", ["R8", "R32", "0x90", "RZ"]),
    }
    need(all(rows[k] == v for k, v in expected.items()), "changed expert equation")
    for start, stop, reg in (
        (41, 87, 7),
        (41, 42, 78),
        (41, 46, 6),
        (56, 77, 2),
        (58, 81, 13),
        (70, 81, 3),
        (78, 87, 0),
        (82, 85, 13),
        (88, 118, 2),
        (1033, 1045, 7),
        (1045, 1048, 7),
        (1049, 1073, 7),
        (1050, 1073, 16),
        (1074, 1076, 8),
        (2036, 2046, 7),
        (2047, 2064, 11),
        (2041, 2066, 8),
        (2065, 2145, 32),
    ):
        parent.preserve(rows, start, stop, reg)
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
    return "R7"


def decode(rows):
    need(
        type(rows) is list and len(rows) == 2784 and sha(encode(rows)) == full.WORDS,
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


def second(rows):
    need(sha(encode(rows[1033:1045])) == SECOND, "unknown width decision")
    expected = {
        1034: ("", "IADD3", ["R2", "R0", "-0x1", "RZ"]),
        1036: ("", "ISETP.NE.AND", ["P2", "PT", "R4", "RZ", "PT"]),
        1038: ("", "ISETP.GE.U32.AND", ["P1", "PT", "R2", "0x2", "PT"]),
        1044: ("@!P1", "BRA", ["P2", "0x7f40"]),
    }
    need(all(rows[i] == v for i, v in expected.items()), "changed conjunction")
    for start, end, reg in (
        (1033, 1034, 0),
        (1033, 1036, 4),
        (1035, 1038, 2),
        (1033, 1040, 6),
    ):
        parent.preserve(rows, start, end, reg)
    need(
        all("P1" not in words and "P2" not in words for _, _, words in rows[1039:1044])
        and rows[1037] == ("", "S2R", ["R10", "SR_TID.Y"]),
        "changed width predicate",
    )
    need(
        rows[2035] == ("", "EXIT", [""]) and rows[1045][0] == rows[2036][0] == "@P0",
        "bad control boundary",
    )
    return int(rows[1044][2][1], 0) // 16


def alternate(program, fields, reg, ref):
    observed = previous.execute(replace(program, expert=reg), fields)
    need(
        all(np.array_equal(ref[k], observed[k]) for k in ref if k != "expert"),
        "unstable route",
    )
    return observed["expert"]


def project(live, tags):
    # IADD3 (-1) and the unsigned compare are performed by the same
    # machine sites on every lane. The predicate is disjoint from P0.
    p1 = (live - np.uint32(1)) >= np.uint32(2)
    p2 = tags != 0
    return (~p1) & p2


def observe(rows):
    stage = decode(rows)
    need(
        second(rows) == 2036 and stage.decision == "R78" and stage.expert == "R7",
        "unbound branches",
    )
    first = legacy.observe(stage)
    # Check every column count against both ends and a nonaligned interior.
    t = np.arange(256 * 8 * 3 * 2, dtype=previous.UINT)
    expert = t % 256
    length = (t // 256) % 8 + 1
    form = (t // 2048) % 3
    total = np.where(form == 0, 16, 2048).astype(previous.UINT)
    low = np.select(
        [form == 0, form == 1],
        [np.uint32(0), np.uint32(205) - length],
        default=total - length,
    ).astype(previous.UINT)
    word = np.where(t < 256 * 8 * 3, (8191 - expert) * 8192 + expert, 0).astype(
        previous.UINT
    )
    shadow = np.where(word == 0, expert, (expert + 37) % 256)
    x = np.column_stack((shadow, low, low + length, word, total)).astype(previous.UINT)
    base = previous.execute(stage, x)
    need(
        np.all(base["pc"] == -1)
        and not base["decision"].any()
        and np.array_equal(base["expert"], expert)
        and np.array_equal(base["legacy"], word == 0),
        "rejected unpaired descriptor",
    )
    r0 = alternate(stage, x, "R0", base)
    r4 = alternate(stage, x, "R4", base)
    r6 = alternate(stage, x, "R6", base)
    need(
        np.array_equal(length, r0)
        and np.array_equal(word, r4)
        and np.array_equal(low, r6),
        "lost descriptor field",
    )
    active = project(r0, r4)
    reference = (word != 0) & ((length == 1) | (length == 2))
    need(np.array_equal(active, reference), "width escaped")
    # Exhaustively perturb a live descriptor for both narrow lengths.
    small = x[reference]
    corrupt = np.repeat(small, 32, axis=0)
    corrupt[:, 3] ^= np.tile(
        np.left_shift(np.uint32(1), np.arange(32, dtype=previous.UINT)), len(small)
    )
    veto = previous.execute(stage, corrupt)
    need(np.all(veto["pc"] == -2) and not veto["legacy"].any(), "fault escaped")
    return first | {
        "singles_checked": len(x),
        "narrow": int(active.sum()),
        "ordinary": int((~active).sum()),
        "extra_traps": len(corrupt),
        "range": ["1", "2"],
        "expert": 7,
        "decision": 78,
        "at": 40,
        "next": 1044,
        "branch_to": 2036,
        "trace": sha(x.tobytes() + active.tobytes()),
        "first": sha(encode(stage.operations)),
    }
