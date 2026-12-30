"""Audit both paths of the selected split displacement image in the CPU decoder."""

import struct

from ironmule._experience_store import sha

from . import dream_frontier582_effect as audit
from . import dream_frontier583_full as full
from . import dream_frontier584_route as route
from . import dream_nibble527_ir as core
from .dream_match import need

si = core.si
old = core.old
KEY = full.WINNER[1:]
SASS = "41e9025b6db3789952252028130cf878aabaff298321a8df146cfa51a5773926"
STOP = 41
ALTERNATE = 1033
WORDS = 2040
EXCHANGE = {"single": (48, 104), "pair": (48, 104)}
LENGTH = {"single": 673, "pair": 673}
VIEW = {"single": 1049, "pair": 1034}


def instructions(a, raw, record, receipt, ptx):
    need(
        a.key == KEY
        and sha(raw) == SASS
        and receipt["unit"] == KEY
        and receipt["executed"] is False
        and receipt["service"] is False
        and receipt["specializations"] == 128
        and (receipt["code"], receipt["registers"]) == full.TARGETS[KEY]
        and receipt["frame"] == receipt["stack"] == 0
        and receipt["bytes"] == WORDS * 16,
        "unrecognized full kernel",
    )
    body = record["image"]
    need(
        all(
            body[k] == receipt[k]
            for k in (
                "name",
                "section",
                "code",
                "registers",
                "stack",
                "frame",
                "bytes",
                "extent",
                "parameters",
            )
        ),
        "unbound disassembly",
    )
    return audit.bind(a, body, "581" + full.WINNER, record, raw, ptx)


def view(all_rows, kind):
    need(type(kind) is str and kind in VIEW, "unknown view")
    scope = route.decode(all_rows)
    need(
        len(all_rows) == WORDS
        and len(scope.operations) == STOP
        and all_rows[STOP - 1] == ("@!P0", "BRA", [hex(16 * ALTERNATE)])
        and all_rows[ALTERNATE - 1] == ("", "EXIT", [""]),
        "changed dispatch boundary",
    )
    front = list(range(STOP))
    return tuple(
        front
        + (
            [-1] + list(range(ALTERNATE, WORDS))
            if kind == "single"
            else list(range(STOP, ALTERNATE)) + [-1]
        )
    )


def translate(all_rows, kind, registers):
    index = view(all_rows, kind)
    positions = {v: i for i, v in enumerate(index)}
    need(len(positions) == len(index), "duplicate physical index")
    decoder = core.Decoder(len(index), registers)
    for logical, physical in enumerate(index):
        if physical < 0:
            ins = old.prefix.TRAP
        else:
            pred, op, a = all_rows[physical]
            if op in ("BRA", "BSSY", "CALL.REL.NOINC"):
                target = si._hex(a[-1])
                need(
                    target % 16 == 0 and target // 16 < len(all_rows),
                    "bad original edge",
                )
                destination = target // 16
                if kind == "pair" and physical == STOP - 1 and destination == ALTERNATE:
                    destination = -1
                need(destination in positions, "cross-view reference")
                a = [*a[:-1], hex(16 * positions[destination])]
            ins = pred, op, a
        try:
            decoder.decode(ins)
        except (ValueError, TypeError, IndexError) as error:
            raise ValueError(
                f"unverified {kind} instruction {physical} {ins[1]}"
            ) from error
        need(len(decoder.names) == logical + 1, "missing physical instruction")
    ops = tuple(decoder.names)
    need(ops.count("Escape") == 1, "wrong reduction count")
    last = ops.index("Escape")
    jump = si.INST.unpack(decoder.data[last + 1])
    first = jump[-2]
    need(
        ops[last + 1] == "Jump"
        and jump[1] == si.TRUE
        and 0 < first < last
        and last + 2 - first == LENGTH[kind]
        and len(ops) == VIEW[kind]
        and si.INST.unpack(decoder.data[last])[-2] == last + 2,
        "wrong loop shape",
    )
    paired = kind == "pair"
    for op, n in (
        ("Dot", 16),
        ("Matrix", 16),
        ("Shuffle", EXCHANGE[kind][0]),
        ("Extract", EXCHANGE[kind][1]),
        ("Fence", 4),
        ("Wait", 2),
        ("Header", 2),
        ("Commit", 2),
        ("Fill", 2),
        ("Panel", 2 if paired else 0),
        ("Copy", 4 if paired else 8),
    ):
        need(ops.count(op) == ops[first:last].count(op) == n, "unverified issue: " + op)
    literals = tuple(decoder.constants)
    need(
        core.INVERSE in literals
        and core.BAD not in literals
        and 0 < len(literals) < 255,
        "literal capacity",
    )
    header = si.ir.HEADER.pack(
        b"IP64",
        2,
        16 if paired else 8,
        32,
        7,
        1,
        4680,
        old.KINDS.index(kind),
        len(index),
        si.REGISTERS,
        len(literals),
    )
    body = (
        header + struct.pack(f"<{len(literals)}Q", *literals) + b"".join(decoder.data)
    )
    return old.Page(
        kind, si.Program(body, ops, literals, first, last), index, positions.get(-1, -1)
    )


PINS = {
    "single": "b13b31eff048949c9d24ad689f427aea08a5dd0cc9bfa3cca5835a5f01863900",
    "pair": "1473bf8b5bd223304aa2d2017b5f43868f912b512097159a7338bb0612aeb646",
}


def pages(a, raw, record, receipt, ptx):
    rows = instructions(a, raw, record, receipt, ptx)
    result = {}
    for path in VIEW:
        page = translate(rows, path, receipt["registers"])
        need(sha(page.program.code) == PINS[path], "unverified program")
        sites = core.changes(page)
        need(
            {k: len(v) for k, v in sites.items()}
            == {"low": 8, "high": 8, "inverse": 10, "exchange": 48, "upper_mask": 32},
            "lost intervention",
        )
        ops = page.program.entries
        heads = [i for i, v in enumerate(ops) if v == "Header"]
        waits = [i for i, v in enumerate(ops) if v == "Wait"]
        floor = 20 if path == "pair" else 25
        need(
            min(y - x for x, y in zip(heads, waits, strict=True)) >= floor,
            "late header",
        )
        result[path] = page
    first, second = (set(page.physical) for page in result.values())
    need(
        first | second == set(range(WORDS)) | {-1}
        and first & second == set(range(STOP)) | {-1},
        "incomplete physical paths",
    )
    return result
