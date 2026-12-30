"""Translate the entire selected SM86 listing into isolated CPU views.

The two descriptor decisions are identical to the validated reference up to
relocation. The rest of each page is decoded from the new instruction stream.
Dead edges terminate in a sentinel. No input can authorize a device launch.
"""

from __future__ import annotations

import struct
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_period718_full as full
from . import dream_tensor633_ir as ir
from . import dream_tensor634_boundary as timing
from .dream_match import need

si = ir.si
RECEIPT = "6f005d404b24e376de1cd891f4093cb556b6892dd18d420191c6b2e74ce6cfa3"
STREAM = "538983daf3df8b4ce8494c306c149df2404401882811221a93a6936fd1d289ae"
OTHER, FORK, FOLD = 1032, 1043, 2016
VIEW = {"single": 1027, "pair": 1033, "fold": 799}
MAGIC = b"IP19"


def routes(old, rows):
    need(
        type(old) is type(rows) is list
        and len(old) == len(rows) == ir.WORDS
        and sha(encode(old)) == full.panel.STREAM
        and sha(encode(rows)) == STREAM,
        "foreign or incomplete image",
    )
    need(
        old[:40] == rows[:40]
        and rows[40] == ("@!P0", "BRA", [hex(16 * OTHER)])
        and rows[OTHER:FORK] == old[ir.ALTERNATE : 1044]
        and rows[FORK] == ("@!P1", "BRA", ["P2", hex(16 * FOLD)])
        and rows[1037] == ("", "ISETP.GE.U32.AND", ["P1", "PT", "R2", "0x4", "PT"])
        and rows[OTHER - 1] == rows[FOLD - 1] == rows[2746] == ("", "EXIT", [""])
        and rows[FORK + 1] == old[1045]
        and rows[FOLD] == old[2018],
        "changed descriptor or width condition",
    )
    first = tuple(range(41))
    shared = (*first, -1, *range(OTHER, FORK + 1))
    paths = {
        "single": (*shared, *range(FORK + 1, FOLD), -2),
        "pair": (*range(OTHER), -1),
        "fold": (*shared, -2, *range(FOLD, ir.WORDS)),
    }
    visits = Counter(i for page in paths.values() for i in page if i >= 0)
    need(
        len(visits) == ir.WORDS
        and all(
            visits[i] == 1 + 2 * (i < 41) + (OTHER <= i <= FORK)
            for i in range(ir.WORDS)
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
        need(address % 16 == 0 and 0 <= target < ir.WORDS, "bad encoded jump")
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
        at == tuple(i - 1 for i in timing.LAYOUT[kind])
        and tuple(entries[i] for i in at) == timing.LABELS
        and all(program.row(i)[1] == si.TRUE for i in at)
        and tuple(at[i + 2] - at[i] for i in (0, 5)) == ir.TIMING[kind],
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
        "pair": [0, 0, 16, 16],
        "single": [0, 0, 0, 0, 16, 160, 160, 160],
        "fold": [0, 0, 0, 0, 160, 160, 160, 16],
    }
    need(
        offsets("Header", -2) == [128, 144]
        and offsets("Copy", -1) == expected[kind]
        and not any(offsets("Panel", -1) + offsets("Fill", -1)),
        "wrong packet immediate",
    )
    need(
        entries[40] == "Jump"
        and program.row(40)[1] == si._pred("!P0")
        and program.row(40)[-2] == (1032 if partnered else 42),
        "lost paired decision",
    )
    if not partnered:
        row = program.row(53)
        need(
            entries[53] == "JumpWhen"
            and row[1] == si._pred("!P1")
            and row[4] == si._pred("P2")
            and row[-2] == (1026 if kind == "single" else 55),
            "lost compact decision",
        )


def _decode(rows, kind, mapping):
    index = {x: i for i, x in enumerate(mapping)}
    need(len(index) == len(mapping) == VIEW[kind], "incomplete map")
    decoder = ir.core.Decoder(len(mapping), 118)
    for logical, origin in enumerate(mapping):
        op = _relocate(rows, kind, index, origin)
        if logical == 53 and kind != "pair":
            target = 1026 if kind == "single" else 55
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
        and last + 2 - first == ir.LENGTH[kind]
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


def inspect(before, after, control, candidate, inspection):
    need(sha(encode(after)) == RECEIPT, "unbound build receipt")
    old, rows = full.instructions(before, after, control, candidate, inspection)
    return {k: _decode(rows, k, m) for k, m in routes(old, rows).items()}
