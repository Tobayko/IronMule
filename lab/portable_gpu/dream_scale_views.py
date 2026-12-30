"""Translate the entire selected SM86 listing into isolated CPU views.

The two descriptor decisions are identical to the validated reference up to
relocation. The rest of each page is decoded from the new instruction stream.
Dead edges terminate in a sentinel. No input can authorize a device launch.
"""

from __future__ import annotations

import struct
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_period703_panel as baseline
from . import dream_scale665_flow as extract
from . import dream_scale_full as full
from . import dream_tensor633_ir as ir
from . import dream_tensor634_boundary as timing
from .dream_match import need

si = ir.si
RECEIPT = "611b532be0a1a5378a5f5a36ef59e87d02c031c1f233bbb6c5fa0872534bcc23"
STREAM = full.STREAM
OTHER, FORK, FOLD, SIZE = 1029, 1040, 2010, 2752
VIEW = {"single": 1024, "pair": 1030, "fold": 797}
MAGIC = b"IS97"
LAYOUT = {
    "single": (193, 212, 218, 222, 244, 249, 267, 281, 494, 844),
    "pair": (195, 213, 219, 222, 240, 241, 264, 279, 497, 844),
    "fold": (208, 230, 236, 242, 262, 270, 303, 316, 403, 703),
}
WAIT = {"single": (25, 32), "pair": (24, 38), "fold": (28, 46)}
# Logical site, destination, input, unsigned byte index. These are the only
# changes to the earlier interpreter's accepted PRMT instruction set.
SITES = {
    "pair": ((589, 99, 56, 1), (590, 96, 47, 1)),
    "single": (
        (295, 107, 100, 2),
        (303, 107, 63, 2),
        (577, 68, 53, 2),
        (595, 55, 64, 2),
    ),
    "fold": ((315, 25, 89, 1), (318, 69, 43, 1), (529, 23, 69, 1), (531, 84, 35, 1)),
}


def _special(decoder, ins, expected):
    pred, op, args = ins
    slot, dest, word, byte = expected
    need(
        len(decoder.data) == slot
        and not pred
        and op == "PRMT"
        and args == [f"R{dest}", f"R{word}", hex(0x4440 + byte), "RZ"]
        and extract.selector(args) == (byte, f"R{word}"),
        "unverified byte selector",
    )
    decoder.guard = si.TRUE
    decoder.put(
        "Permute",
        decoder.register(args[0]),
        decoder.register(args[1]),
        si.ZERO,
        imm=byte,
    )


def routes(old, rows):
    need(
        type(old) is type(rows) is list
        and len(old) == ir.WORDS
        and len(rows) == SIZE
        and sha(encode(old)) == baseline.STREAM
        and sha(encode(rows)) == STREAM,
        "foreign or incomplete image",
    )
    need(
        old[:40] == rows[:40]
        and rows[40] == ("@!P0", "BRA", [hex(16 * OTHER)])
        and rows[OTHER:FORK] == old[ir.ALTERNATE : 1044]
        and rows[FORK] == ("@!P1", "BRA", ["P2", hex(16 * FOLD)])
        and rows[1034] == ("", "ISETP.GE.U32.AND", ["P1", "PT", "R2", "0x4", "PT"])
        and rows[OTHER - 1] == rows[FOLD - 1] == rows[2737] == ("", "EXIT", [""])
        and rows[FORK + 1] == old[1045]
        and rows[FOLD] == old[2018]
        and rows[1037] == ("", "IMAD.SHL.U32", ["R2", "R3", "0x4", "RZ"])
        and rows[2162] == ("", "SHF.R.U32.HI", ["R29", "RZ", "0x3", "R3"])
        and rows[2188] == ("", "LOP3.LUT", ["R20", "R2", "0x4", "R29", "0x2e", "!PT"]),
        "changed descriptor or width condition",
    )
    first = tuple(range(41))
    shared = (*first, -1, *range(OTHER, FORK + 1))
    paths = {
        "single": (*shared, *range(FORK + 1, FOLD), -2),
        "pair": (*range(OTHER), -1),
        "fold": (*shared, -2, *range(FOLD, SIZE)),
    }
    visits = Counter(i for page in paths.values() for i in page if i >= 0)
    need(
        len(visits) == SIZE
        and all(
            visits[i] == 1 + 2 * (i < 41) + (OTHER <= i <= FORK) for i in range(SIZE)
        ),
        "missing or duplicated site",
    )
    return paths


def _relocate(rows, kind, index, at):
    if at < 0:
        need(at in (-1, -2), "bad hole")
        return ir.old.prefix.TRAP
    pred, op, args = rows[at]
    if op in ("BRA", "BSSY", "CALL.REL.NOINC"):
        address = si._hex(args[-1])
        target = address // 16
        need(address % 16 == 0 and 0 <= target < SIZE, "bad encoded jump")
        if (at, kind, target) == (40, "pair", OTHER):
            target = -1
        if (at, kind, target) == (FORK, "single", FOLD):
            target = -2
        need(target in index, "edge into a different page")
        args = [*args[:-1], hex(16 * index[target])]
    return pred, op, args


def _bounds(kind, program):
    entries = program.entries
    at = tuple(i for i, op in enumerate(entries) if op in timing.LABELS)
    need(
        at == LAYOUT[kind]
        and tuple(entries[i] for i in at) == timing.LABELS
        and all(program.row(i)[1] == si.TRUE for i in at)
        and tuple(at[i + 2] - at[i] for i in (0, 5)) == WAIT[kind]
        and min(WAIT[kind]) == min(ir.TIMING[kind]),
        "changed header delivery or synchronization",
    )
    partnered = kind == "pair"
    for op, n in (
        ("Dot", 16),
        ("Matrix", 16),
        ("Shuffle", ir.EXCHANGE[kind][0]),
        ("Extract", ir.EXCHANGE[kind][1]),
        ("Fence", 4),
        ("Wait", 2),
        ("Header", 2),
        ("Commit", 2),
        ("Fill", 2),
        ("Panel", 2 if partnered else 0),
        ("Copy", 4 if partnered else 8),
    ):
        need(
            entries.count(op) == entries[program.begin : program.leave].count(op) == n,
            "unverified issue: " + op,
        )

    def offsets(op, field):
        return [program.row(i)[field] for i, item in enumerate(entries) if item == op]

    expected = {
        "pair": [0, 0, 0, 0],
        "single": [0, 0, 0, 0, 0, 144, 144, 144],
        "fold": [0, 0, 0, 0, 144, 144, 144, 0],
    }
    need(
        offsets("Header", -2) == [0, 144]
        and offsets("Copy", -1) == expected[kind]
        and not any(offsets("Panel", -1) + offsets("Fill", -1)),
        "wrong packet immediate",
    )
    need(
        entries[40] == "Jump"
        and program.row(40)[1] == si._pred("!P0")
        and program.row(40)[-2] == (OTHER if partnered else 42),
        "lost paired decision",
    )
    if not partnered:
        row = program.row(53)
        need(
            entries[53] == "JumpWhen"
            and row[1] == si._pred("!P1")
            and row[4] == si._pred("P2")
            and row[-2] == (1023 if kind == "single" else 55),
            "lost compact decision",
        )


def _decode(rows, kind, mapping):
    index = {x: i for i, x in enumerate(mapping)}
    need(len(index) == len(mapping) == VIEW[kind], "incomplete map")
    decoder = ir.core.Decoder(len(mapping), 118)
    fixed = {v[0]: v for v in SITES[kind]}
    for logical, origin in enumerate(mapping):
        op = _relocate(rows, kind, index, origin)
        if logical in fixed:
            _special(decoder, op, fixed[logical])
        elif logical == 53 and kind != "pair":
            target = 1023 if kind == "single" else 55
            need(
                origin == FORK and op == ("@!P1", "BRA", ["P2", hex(16 * target)]),
                "unknown folded dispatch",
            )
            decoder.guard = si._pred("!P1")
            decoder.extended("JumpWhen", si._pred("P2"), imm=target)
        else:
            decoder.decode(op)
        need(len(decoder.names) == logical + 1, "not one decoded instruction")
    ops = tuple(decoder.names)
    need(ops.count("Escape") == 1, "wrong reduction count")
    last = ops.index("Escape")
    jump = si.INST.unpack(decoder.data[last + 1])
    first = jump[-2]
    need(
        ops[last + 1] == "Jump"
        and jump[1] == si.TRUE
        and 0 < first < last
        and last + 2 - first == ir.LENGTH[kind] - 4
        and si.INST.unpack(decoder.data[last])[-2] == last + 2,
        "different reduction",
    )
    literals = tuple(decoder.constants)
    need(
        ir.core.INVERSE in literals
        and ir.core.BAD not in literals
        and 0 < len(literals) < 255,
        "literal table",
    )
    header = si.ir.HEADER.pack(
        MAGIC,
        2,
        16 if kind == "pair" else 8,
        32,
        7,
        1,
        4680,
        ir.KINDS.index(kind),
        len(mapping),
        si.REGISTERS,
        len(literals),
    )
    body = (
        header + struct.pack(f"<{len(literals)}Q", *literals) + b"".join(decoder.data)
    )
    program = si.Program(body, ops, literals, first, last)
    _bounds(kind, program)
    if kind == "fold":
        need(
            program.row(233) == (17, 327, 4, 0, 20, 2, 521, 29, *([0] * 8), 46, 0)
            and program.constants[9] == 4,
            "wrong folded packet",
        )
        timing.previous.lut.proof(program.row(233)[16])
    for j in (-1, -2):
        if j in index:
            pos = index[j]
            need(
                ops[pos] == "Halt"
                and program.row(pos)[1] == si.TRUE
                and not any(program.row(pos)[2:]),
                "missing sentinel",
            )
    return ir.old.Page(kind, program, mapping, index[-1])


def inspect(before, after, control, candidate):
    need(sha(encode(after)) == RECEIPT, "unbound build receipt")
    old, rows = full.instructions(before, after, control, candidate)
    return {k: _decode(rows, k, m) for k, m in routes(old, rows).items()}
