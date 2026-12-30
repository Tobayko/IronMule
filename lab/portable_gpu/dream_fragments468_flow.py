"""Reconstruct conservative live words from already authenticated SM86 code.

Decode every scalar operand twice. Compare compact typed IR with the
original instruction spelling, including both halves of global addresses.
Only 32-bit R registers are charged to the per-thread register file.
"""

from __future__ import annotations

import re

from ironmule import register_flow as flow

from . import dream_pipeline446_ir as ir
from .dream_match import need

SCALAR = frozenset(
    [
        "Read",
        "Clear",
        "Select",
        "NeAnd",
        "NeOr",
        "Ge",
        "Uge",
        "Gt",
        "Ugt",
        "Lop",
        "LopPred",
        "Add",
        "AddC",
        "AddCC",
        "AddX",
        "Lea",
        "LeaC",
        "Hi",
        "HiX",
        "HiS",
        "HiSX",
        "ShiftR",
        "ShiftRS",
        "ShiftL",
        "Product",
        "ProductHi",
        "ProductX",
        "Permute",
        "Half",
        "HalfPair",
        "HalfSigns",
        "Extract",
        "IntFloat",
        "Scale",
        "Fused",
        "Exp",
        "Denominator",
        "Reciprocal",
        "Scalar",
        "Shuffle",
    ]
)
CONTROL = frozenset(
    ["Exit", "Jump", "Escape", "Mark", "Join", "Null", "Commit", "Wait", "Fence"]
)
# Widths of operands in typed IR, including outputs. P and UR are excluded.
WIDTHS = {
    "Set": (2,),
    "Wide": (2, 1, 1, 2),
    "WideU": (2, 1, 1, 2),
    "Global": (1, 2),
    "Header": (4, 2),
    "Shared4": (4, 1),
    "Matrix": (4, 1),
    "Dot": (4, 4, 2),
    "Map": (1, 1),
    "Store": (2, 1),
    "Copy": (1, 2),
    "Fill": (1, 2, 1),
}
NO_RESULT = {"Map", "Store", "Copy", "Fill"}
REG = re.compile(r"(?<![A-Z0-9])R([0-9]{1,3})(?![0-9A-Za-z_])")
IMMUTABLE = tuple(ir.OPS)


def _span(reg, width, limit):
    word = reg % ir.NEGATE
    if word >= 256:
        return 0
    return flow.mask(word, width, limit)


def _typed(kind, args, limit):
    if kind in CONTROL:
        need(not args, "unexpected control operand")
        return 0, 0
    if kind in SCALAR:
        need(args, "empty instruction")
        widths = (1,) * len(args)
    else:
        need(kind in WIDTHS and len(args) == len(WIDTHS[kind]), "unbound IR widths")
        widths = WIDTHS[kind]
    read = write = 0
    for i, (arg, width) in enumerate(zip(args, widths, strict=True)):
        if not i and kind not in NO_RESULT:
            write = _span(arg, width, limit)
        else:
            read |= _span(arg, width, limit)
    return read, write


def _lexical(ins, limit):
    _, op, words = ins
    output = 1 if op == "SHFL.IDX" else 0
    if op in ("STG.E", "STS", "LDGSTS.E.BYPASS.128"):
        output = -1
    read = write = 0
    for index, token in enumerate(words):
        found = REG.findall(token)
        need(len(found) <= 1, "unknown combined address")
        if not found:
            continue
        width = 1
        if ".64" in token:
            width = 2
        if op == "CS2R" and index == 0:
            width = 2
        if op.startswith("IMAD.WIDE") and index in (0, 3):
            width = 2
        if op in ("LDS.128", "LDG.E.128", "LDSM.16.M88.4") and index == 0:
            width = 4
        if op == "IMMA.16832.S8.S8":
            need(index < 3, "unexpected accumulator")
            width = (4, 4, 2)[index]
        bits = flow.mask(int(found[0]), width, limit)
        if index == output:
            write = bits
        else:
            read |= bits
    return read, write


def effects(code, program, limit):
    need(
        len(code) == len(program.entries)
        and all(isinstance(t, tuple) and len(t) == 3 for t in code),
        "wrong sequence",
    )
    rows = []
    for i, (guard, opcode, operands) in enumerate(code):
        item = program.row(i)
        kind = program.entries[i]
        need(
            item[0] < len(IMMUTABLE)
            and IMMUTABLE[item[0]] == kind
            and item[1] == (ir._pred(guard[1:]) if guard else ir.TRUE),
            "different IR",
        )
        need(
            item[2] <= 12 and item[3] == 0 and not any(item[4 + item[2] : 16]),
            "invalid operands",
        )
        reads, writes = _lexical(code[i], limit)
        if kind == "Halt":
            # Other GLU branches are not executed by the bounded interpreter.
            # They still consume registers in the emitted control flow.
            need(
                opcode in ("FMNMX.FTZ", "MUFU.TANH")
                and writes
                and reads
                and not item[2],
                "unknown arithmetic",
            )
        else:
            need(
                _typed(kind, item[4 : 4 + item[2]], limit) == (reads, writes),
                f"register width disagreement at {i}",
            )
        edges = (i + 1,) if i + 1 < len(code) else ()
        conditional = guard not in ("", "@PT")
        if guard == "@!PT":
            need(kind == "Null" and not reads and not writes, "inactive form")
            conditional = False
        elif kind in ("Escape", "Jump"):
            target = item[-2]
            need(
                0 <= target < len(code) and operands == [hex(target * 16)],
                "unbound branch",
            )
            edges = (target,) + (edges if conditional else ())
        elif kind == "Exit":
            if not conditional:
                edges = ()
        elif i == len(code) - 1:
            need(kind == "Null", "unterminated instruction")
        rows.append(flow.Effect(kind, reads, writes, conditional, edges))
    return tuple(rows)


# Liveness deliberately treats each guard independently. At machine entry
# this leaves apparent reads that share a predicate with their only writer.
# Prove them unreachable by following all 128 assignments of P0..P6.
ALL = (1 << 128) - 1
HIGH = tuple(
    sum(1 << state for state in range(128) if state & 1 << p) for p in range(7)
)


def _enabled(guard):
    if guard in ("", "@PT"):
        return ALL
    if guard == "@!PT":
        return 0
    bit = ir._pred(guard[1:])
    word = HIGH[bit % ir.INVERT - 320]
    return (ALL ^ word) if bit >= ir.INVERT else word


def _predicate_writes(row, item):
    if row.kind in ("NeAnd", "NeOr", "Ge", "Uge", "Gt", "Ugt", "LopPred"):
        return (item[4] - 320,)
    if row.kind in ("AddC", "LeaC"):
        return (item[3 + item[2]] - 320,)
    if row.kind == "AddCC":
        return (item[8] - 320, item[9] - 320)
    return ()


def _unknown(states, predicates):
    for k in predicates:
        need(0 <= k < 7, "predicate destination")
        shift = 1 << k
        states |= ((states & HIGH[k]) >> shift) | ((states & (ALL ^ HIGH[k])) << shift)
    return states


def prove_entry(code, program, rows, limit):
    """No lane may read an uninitialized general register from entry.

    Only bits with a backwards may-use witness can be read before a
    definite write. A predicate definition nondeterministically admits
    both values, including at a loop join. Never infer predicate equality
    from two distinct instructions that happen to name the same flag.
    """
    live = flow.live_in(rows, limit)[0]
    masks = [_enabled(ins[0]) for ins in code]
    flags = [_predicate_writes(row, program.row(i)) for i, row in enumerate(rows)]
    for bit in range(limit):
        word = 1 << bit
        if not live & word:
            continue
        queue = [(0, ALL)]
        seen = [0] * len(rows)
        while queue:
            i, paths = queue.pop()
            fresh = paths & ~seen[i]
            if not fresh:
                continue
            seen[i] |= fresh
            row = rows[i]
            active = fresh & masks[i]
            skipped = fresh & ~masks[i]
            need(
                not active or not row.reads & word,
                f"uninitialized register R{bit} at {i}",
            )
            if row.writes & word:
                active = 0
            active = _unknown(active, flags[i])
            if row.kind in ("Jump", "Escape"):
                queue.append((row.edges[0], active))
                if skipped:
                    need(len(row.edges) == 2, "missing conditional path")
                    queue.append((row.edges[1], skipped))
            elif row.kind == "Exit":
                if skipped:
                    need(len(row.edges) == 1, "missing exit path")
                    queue.append((row.edges[0], skipped))
            elif row.edges:
                need(len(row.edges) == 1, "implicit branch")
                queue.append((row.edges[0], active | skipped))
    return live.bit_count()


def analyze(code, program, limit):
    rows = effects(code, program, limit)
    begin, stop = program.begin, program.leave + 2
    need(
        rows[stop - 1].edges == (begin,)
        and rows[stop - 2].kind == "Escape"
        and rows[stop - 2].edges == (stop, stop - 1),
        "unbound reduction",
    )
    data = flow.profile(rows, limit, begin=begin, end=stop)
    need(
        data["region_sites"] == stop - begin
        and data["entry_words"] == prove_entry(code, program, rows, limit)
        and sum(data["first_peak_producers"].values()) == data["region_peak"],
        "entry or attribution mismatch",
    )
    data["unresolved_entry_reads"] = 0
    return data


def original(text, image, arm):
    need(arm in ("j16p0", "j16x0", "j16p4", "j16x4"), "unknown parent")
    program = ir.decode(text, image, arm)
    return analyze(ir.listing.parse(text, image, arm), program, image["registers"])
